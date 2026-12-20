"""Intervene on the use of recorded language states while preserving the original physical prefix.

The simulator is never rewound at the update. Control begins at tick 0. The
model never receives a task index. Oracle conditions are for offline diagnosis.
"""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
from act import Infer, form
from demos import store
from intervene import read
from motor_map import Latent
from scene import NEUTRAL, Table, frozen

MODES = (
    "identical",
    "flip",
    "coast",
    "defer",
    "instant",
    "correct",
    "ignore",
    "wait",
    "mean",
)


def states(src, head):
    r = read(src)
    with np.load(src.with_suffix(".npz")) as z:
        h = z["activations"]
    out = {}
    for s, x in zip(r["signals"], h, strict=True):
        key = s["stage"]
        assert key not in out
        y, _ = head("pick" if key in ("start", "pick") else "dest", x)
        np.testing.assert_array_equal(y, s["value"])
        if s["active"]:
            assert s["tick"] < r["steps"]
            out[key] = (s["tick"], x, y)
    return r, out


def known(goal):
    code = np.zeros(7, "f")
    code[int(goal >= 3)] = 1
    code[goal + 2] = 1
    return code


def program(head, r, ev, offer, mode):
    assert mode in MODES and r["policy"] == "hold"
    update = r["when"]
    last = ev["dest"][0] if "dest" in ev else r["limit"]
    if mode == "flip" and ("dest" not in ev or "dest" not in offer):
        return None, None
    changes = []
    for k in ("start", "old"):
        if k in ev:
            at, _, x = ev[k]
            assert at < update
            if mode != "wait":
                changes.append((at, x))
    if mode not in ("coast", "ignore", "instant"):
        changes.append((update, None))
    if mode == "instant":
        changes.append((update, known(r["goal"])))
    elif mode != "ignore":
        for k in ("pick", "dest"):
            if k not in ev or (k == "pick" and mode in ("defer", "wait")):
                continue
            at, _, x = ev[k]
            if k == "dest":
                if mode == "flip":
                    x, _ = head("dest", offer[k][1])
                    np.testing.assert_array_equal(x, offer[k][2])
                elif mode == "correct":
                    x = known(r["goal"])
            changes.append((at, x))
    assert all(a[0] <= b[0] for a, b in pairwise(changes))
    return changes, last


def play(t, net, head, f, mode, alternate=None, *, clock_source=None, extend=0):
    r, ev = states(f, head)
    other, offer = states(f.with_name(str(1 - r["pair"])), head)
    assert r["goal"] != other["goal"] and r["change"] != other["change"]
    assert all(
        r[k] == other[k]
        for k in ("init", "start", "when", "image", "case", "family", "was", "old")
    )
    score = None
    if mode == "mean" and "dest" in ev:
        assert alternate.temporal_site and not head.temporal_site
        at, x, _ = ev["dest"]
        v, _ = alternate("dest", x)
        ev["dest"] = (at, x, v)
        score = v.tolist()
    timed = mode in ("exchange", "delay")
    original_cut = ev["dest"][0] if "dest" in ev else r["limit"]
    special = None
    if timed:
        assert r["mode"] == "brief"
        if mode == "exchange":
            peer = read(clock_source)
            assert peer["mode"] == "brief"
            assert all(
                peer[k] == r[k]
                for k in (
                    "family",
                    "case",
                    "layout",
                    "pair",
                    "goal",
                    "init",
                    "when",
                    "start",
                    "was",
                    "change",
                )
            )
            moments = [
                v["tick"]
                for v in peer["signals"]
                if v["active"] and v["stage"] == "dest"
            ]
            if not moments or "dest" not in ev:
                return None, None
            (special,) = moments
        elif "dest" in ev:
            special = min(r["limit"], original_cut + 20)
        if special is not None:
            assert special > ev.get("pick", (r["when"],))[0]
            ev["dest"] = (special, *ev["dest"][1:])
    stream, last = program(head, r, ev, offer, "identical" if timed else mode)
    if stream is None:
        return None, None
    with np.load(f.with_suffix(".npz")) as z:
        initial, poses, orig, trace, calls, rgb = (
            z[k]
            for k in ("initial", "states", "actions", "trace", "calls", "motor_rgb")
        )
    n = len(orig)
    assert frozen(initial) == r["init"] and n == r["steps"]
    schedule = {int(i): int(v - i) for i, v in calls[:, :2]}
    assert all(v >= 1 for v in schedule.values())
    at = r["when"]
    through = {
        "identical": n,
        "flip": min(n, last),
        "correct": min(n, last),
        "mean": min(n, last),
        "wait": 0,
    }.get(mode, at)
    if timed:
        through = min(n, last, original_cut)
    obs = t.reset(initial)
    history = [t.snapshot()]
    assert np.array_equal(history[0], poses[0])
    prev = NEUTRAL.copy()
    rows = []
    flags = []
    generation = -1
    x = None
    past = None
    pending = None
    queue = []
    j = 0
    changed = None
    differences = []
    g, y = r["goal"], other["goal"]
    if extend:
        assert mode in ("identical", "exchange") and "dest" in ev
    for i in range((n if mode == "identical" else r["limit"]) + extend):
        for k, (tick, v) in enumerate(stream):
            if tick == i:
                generation = k
                queue.clear()
                x = v
        if pending and pending[0] <= i:
            if pending[1] == generation:
                queue.extend(pending[2])
            pending = None
        packet, past = form(obs, past, prev, x if x is not None else np.zeros(7, "f"))
        if x is not None and len(queue) <= 1 and pending is None:
            if i < through:
                assert j < len(calls) and calls[j, 0] == i
            if i <= through and i < n and j < len(calls) and calls[j, 0] == i:
                np.testing.assert_array_equal(history[-1], poses[i])
                if not np.array_equal(rgb[j], packet[0]):
                    differences.append(i)
                    packet = (rgb[j], packet[1], packet[2])
            a = net.predict(packet)
            skip = len(queue)
            pending = (
                i + schedule.get(i, 1),
                generation,
                [(j, h, a[h]) for h in range(skip, skip + r["chunk"])],
            )
            j += 1
        if queue:
            ref, offset, u = queue.pop(0)
        else:
            ref = offset = -1
            u = NEUTRAL.copy()
            u[-1] = prev[-1]
        if i < through:
            assert (ref, offset) == tuple(trace[i, :2])
            np.testing.assert_array_equal(u, orig[i])
        if changed is None and (i >= n or not np.array_equal(u, orig[i])):
            changed = i
        prev = u.copy()
        rows.append(prev)
        obs, check = t.step(u)
        flags.append(check)
        history.append(t.snapshot())
        if i < through:
            np.testing.assert_array_equal(history[-1], poses[i + 1])
        if (mode != "identical" or extend) and (
            t.end[g] > 0 or (mode == "flip" and t.end[y] > 0)
        ):
            break
    if mode == "identical" and not extend:
        assert changed is None and j == len(calls) and t.end.tolist() == r["stable"]
    if mode not in ("wait", "identical"):
        assert len(rows) >= through
    assert t.n == len(rows)
    meta = dict(
        **t.outcome(),
        case=r["case"],
        layout=r["layout"],
        pair=r["pair"],
        when=at,
        family=r["family"],
        change=r["change"],
        method=mode,
        goal=g,
        other=y,
        success=bool(t.end[g] > 0),
        opposite=bool(t.end[y] > 0),
        was=r["was"],
        cut=last,
        changed=changed,
        common=through,
        view_changes=differences,
        prefix=frozen(history[: through + 1])[:16],
        init=r["init"],
    )
    if mode == "mean":
        meta["mean_value"] = score
    if timed:
        meta.update(original_cut=original_cut, assigned_cut=last)
    return meta, {
        "initial": initial,
        "actions": rows,
        "states": history,
        "checks": flags,
    }


def run(a):
    table = Table()
    net = Infer(a.weights)
    head = Latent(a.readout, factor=True)
    alternate = (
        Latent(a.alternate, factor=True) if "mean" in a.modes.split(",") else None
    )
    try:
        cases = sorted(a.source.glob("*/*/*/*.json"))
        assert cases
        for j, f in enumerate(cases):
            if j % a.workers != a.rank:
                continue
            for m in a.modes.split(","):
                out = a.dest / m / f.relative_to(a.source).with_suffix("")
                if out.with_suffix(".json").exists():
                    continue
                r, z = play(table, net, head, f, m, alternate)
                if r is not None:
                    store(out, r, z)
                    print(
                        j,
                        m,
                        r["change"],
                        r["success"],
                        r["opposite"],
                        r["changed"],
                        len(r["view_changes"]),
                        flush=True,
                    )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--readout", type=Path, default=Path("depth/smooth.npz"))
    p.add_argument("--alternate", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--modes", default="identical,flip,coast,defer,instant")
    run(p.parse_args())
