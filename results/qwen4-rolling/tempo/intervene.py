"""Controlled offline interventions on recorded language signals. No live time or teacher control is claimed."""

import argparse
import json
from pathlib import Path

import numpy as np
from act import Infer, form
from demos import store
from joint import Readout
from scene import NEUTRAL, Table, frozen


def read(file):
    return json.loads(file.with_suffix(".json").read_text())


def signal(stem, force=False):
    r = read(stem)
    with np.load(stem.with_suffix(".npz")) as f:
        h = f["activations"]
    return {
        e["stage"]: (int(e["tick"]), x, e["value"])
        for e, x in zip(r["signals"], h, strict=True)
        if e["active"] or (force and e["stage"] == "pick" and e["tick"] < r["steps"])
    }


def run(t, net, head, stem, mode):
    inp = read(stem)
    partner = stem.with_name(str(1 - inp["pair"]))
    other = read(partner)
    assert inp["init"] == other["init"] and inp["goal"] != other["goal"]
    assert inp["image"] == other["image"] and inp["seed"] == other["seed"]
    fam = signal(stem, mode == "force")
    donor = signal(partner)
    recipient = fam.get("dest")
    alternative = donor.get("dest")
    change = recipient[0] if recipient is not None else inp["limit"]
    if mode in ("flip", "mute") and recipient is None:
        return None, None
    if mode == "flip" and alternative is None:
        return None, None
    if mode == "wait" and recipient is None:
        return None, None
    if mode in ("wait", "defer"):
        fam.pop("pick", None)
    stream = []
    for key, (tick, h, expected) in fam.items():
        v, _ = head(key, h)
        np.testing.assert_array_equal(v, expected)
        if key == "dest":
            if mode == "mute":
                continue
            if mode == "flip":
                v, _ = head(key, alternative[1])
                np.testing.assert_array_equal(v, alternative[2])
        if net.condition_width != 7:
            assert (inp["raw"] or mode == "replace") and net.condition_width == len(h)
            assert net.cut == head.pickup and head.style == net.style
            v = alternative[1] if mode == "flip" and key == "dest" else h
        stream.append((tick, v))
    with np.load(stem.with_suffix(".npz")) as f:
        case = f["initial"]
        original = f["actions"]
        states = f["states"]
        calls = f["calls"]
        trace = f["trace"]
        frames = f.get("motor_rgb")
    differences = []
    assert np.all(calls[:, 1] - calls[:, 0] >= 1)
    delay = {i: int(j - i) for i, j in calls[:, :2]}
    if "palette" in inp:
        t.schedule(inp["when"], inp["pair"], inp["palette"])
    obs = t.reset(case)
    steps = inp["steps"] if mode == "identical" else inp["limit"]
    g = inp["goal"]
    y = other["goal"]
    u = []
    z = [t.snapshot()]
    checks = []
    values = []
    queries = []
    prev = NEUTRAL.copy()
    past = None
    q = []
    pending = None
    vec = None
    stamp = -1
    for i in range(steps):
        for j, what in stream:
            if i == j:
                q = []
                vec = what
                stamp += 1
        if pending and pending[0] <= i:
            _, which, items = pending
            if which == stamp:
                q.extend(items)
            pending = None
        code = np.zeros(net.condition_width, "f") if vec is None else vec
        values.append(code)
        data, past = form(obs, past, prev, code)
        if vec is not None and pending is None and len(q) <= 1:
            if frames is not None and (
                mode == "identical" or (mode in ("flip", "mute") and i <= change)
            ):
                ix = len(queries)
                if ix < len(calls) and calls[ix, 0] == i:
                    if not np.array_equal(data[0], frames[ix]):
                        differences.append(i)
                    # Use the actual received frame only while the physical state is identical.
                    # A swapped run must never use original images after its first changed action.
                    np.testing.assert_array_equal(z[-1], states[i])
                    data = (frames[ix], data[1], data[2])
            plan = net.predict(data)
            idx = len(queries)
            skip = int(len(q) if inp["skip"] else 0)
            queries.append((i, stamp, skip))
            pending = (
                i + delay.get(i, 1),
                stamp,
                [(idx, j, plan[j]) for j in range(skip, skip + inp["chunk"])],
            )
        if q:
            call, k, act = q.pop(0)
        else:
            call = k = -1
            act = NEUTRAL.copy()
            act[-1] = prev[-1]
        if mode == "identical" or (mode in ("flip", "mute") and i < change):
            assert call == trace[i, 0] and k == trace[i, 1], (
                str(stem),
                i,
                call,
                k,
                trace[i, :2],
            )
            np.testing.assert_array_equal(act, original[i], err_msg=f"{stem} at {i}")
        prev = act.copy()
        u.append(prev)
        obs, bits = t.step(prev)
        z.append(t.snapshot())
        checks.append(bits)
        if mode == "identical" or (mode in ("flip", "mute") and i < change):
            np.testing.assert_array_equal(z[-1], states[i + 1])
        if mode in ("replace", "force", "defer") and t.end[g] > 0:
            break
        if (
            mode not in ("identical", "replace", "force", "defer")
            and (t.end >= 0).any()
        ):
            break
    if mode == "identical":
        assert t.end.tolist() == inp["stable"]
    other_choice = int(np.argmax(alternative[2][2:])) if alternative is not None else -1
    choice = int(np.argmax(recipient[2][2:])) if recipient is not None else -1
    n = min(len(u), len(original))
    different = np.flatnonzero(np.any(original[:n] != np.array(u[:n]), axis=1))
    prefix = min(change, len(u))
    result = dict(
        **t.outcome(),
        family=inp["family"],
        case=inp["case"],
        pair=inp["pair"],
        method=mode,
        choice=choice,
        donor=other_choice,
        arrival=change,
        image_differences=differences,
        request=g,
        assigned=y,
        success=bool(t.end[g] > 0),
        other=bool(t.end[y] > 0),
        same_steps=prefix,
        pre=frozen(np.array(z[: prefix + 1]))[:16],
        changed=int(different[0]) if len(different) else -1,
        hit=next((j for j, v in enumerate(t.end) if v > 0), -1),
    )
    if "palette" in inp:
        result.update(palette=inp["palette"], when=inp["when"])
    return result, {
        "initial": case,
        "states": z,
        "actions": u,
        "checks": checks,
        "conditions": values,
        "calls": queries,
    }


def main(a):
    net = Infer(a.weights)
    if a.hidden:
        from motor_map import Latent

        first = read(next(iter(sorted(a.source.glob("*/*/*.json")))))
        assert first["project"] == "hidden"
        readout = Latent(a.readout, first["scale"], first["factor"])
    else:
        readout = Readout(a.readout)
    if a.signal:
        from beacon import Signal

        t = Signal()
    else:
        t = Table()
    try:
        for j, path in enumerate(sorted(a.source.glob("*/*/*.json"))):
            if j % a.workers != a.rank:
                continue
            stem = path.with_suffix("")
            for mode in a.modes.split(","):
                assert mode in (
                    "identical",
                    "flip",
                    "wait",
                    "mute",
                    "replace",
                    "force",
                    "defer",
                )
                out = a.dest / mode / stem.relative_to(a.source)
                if out.with_suffix(".json").exists():
                    continue
                result, data = run(t, net, readout, stem, mode)
                if result is None:
                    print(stem, "unavailable", mode, flush=True)
                    continue
                print(
                    stem,
                    mode,
                    result["arrival"],
                    result["choice"],
                    result["donor"],
                    result["changed"],
                    result["hit"],
                    flush=True,
                )
                store(out, result, data)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("readout", type=Path)
    p.add_argument("--modes", default="identical,flip,wait,mute")
    p.add_argument("--signal", action="store_true")
    p.add_argument("--hidden", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    main(p.parse_args())
