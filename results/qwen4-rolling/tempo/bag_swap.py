"""Counterfactual branch on a single LM vector. No item name is decoded here.

Re-run the measured pre-change policy from the reset. Keep the timestamp
of the recipient's second signal. At that tick, replace only its second
hidden vector by the paired trial's or remove the second slot. Fixed-time
interventions, never counted as real-time trials.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from act import Infer
from bag_eval import outcome
from bag_model import Arm
from bag_signal import Slots
from bag_world import Basket
from demos import pixels, store
from scene import NEUTRAL, frozen


def read(p):
    return json.loads(p.with_suffix(".json").read_bytes())


def language(f):
    r = read(f)
    with np.load(f.with_suffix(".npz")) as z:
        samples = z["activations"]
    assert len(samples) == len(r["signals"])
    signals = []
    for s, h in zip(r["signals"], samples, strict=True):
        if s["active"]:
            assert s["tick"] < r["steps"]
            signals.append((s, h))
    last = signals[-1] if signals and signals[-1][0]["stage"] == "both" else None
    return r, signals, last


def execute(t, net, head, f, mode):
    rec, events, final = language(f)
    other, _, give = language(f.with_name(str(1 - rec["pair"])))
    assert rec["initial"] == other["initial"] and rec["start"] == other["start"]
    assert rec["label"][0] == other["label"][0] and rec["label"][1] != other["label"][1]
    assert rec["mode"] == other["mode"] == "run"
    if mode != "identical" and (not final or (mode == "flip" and not give)):
        return None, None
    cut = final[0]["tick"] if final else rec["steps"]
    sequence = []
    for s, h in events:
        complete = s["stage"] == "both"
        v, _ = head(h[0], h[1] if complete else None, s["short"])
        np.testing.assert_allclose(v, s["value"], atol=0.0001, rtol=0.0001)
        if complete and mode != "identical":
            v, _ = head(h[0], give[1][1] if mode == "flip" else None, s["short"])
            np.testing.assert_array_equal(v[:6], np.asarray(s["value"][:6], dtype="f"))
        sequence.append((s["tick"], v))
    with np.load(f.with_suffix(".npz")) as z:
        init, orig, poses, trace, calls = (
            z[k] for k in ("init", "actions", "states", "trace", "calls")
        )
        rgb = z.get("motor_rgb")
    assert frozen(init) == rec["initial"]
    gap = {int(i): int(j - i) for i, j in calls[:, :2]}
    assert len(gap) == len(calls) and all(v > 0 for v in gap.values())
    obs = t.reset(init)
    arm = Arm()
    prev = NEUTRAL.copy()
    states = [t.snapshot()]
    checks, cmds = [], []
    u = waiting = None
    active = -1
    queue = []
    late = []
    matched = None
    idx = 0
    own, alt = (list(map(int, z["label"])) for z in (rec, other))
    ticks = rec["steps"] if mode == "identical" else rec["limit"]
    diverge = None
    for i in range(ticks):
        same = mode == "identical" or i < cut
        for j, (b, value) in enumerate(sequence):
            if i == b:
                active, u = j, value
                queue.clear()
        h = arm.observe(obs, prev)
        if waiting and waiting[0] <= i:
            if waiting[1] == active:
                queue.extend(waiting[2])
            waiting = None
        if u is not None and waiting is None and len(queue) <= 1:
            img = pixels(obs)
            if same or i == cut:
                if idx < len(calls):
                    assert i == calls[idx, 0]
                if i < len(orig) and rgb is not None:
                    np.testing.assert_array_equal(states[i], poses[i])
                    if not np.array_equal(img, rgb[idx]):
                        late.append(i)
                        img = rgb[idx]
            y = net.predict((img, h, u))
            skip = len(queue)
            waiting = (
                i + gap.get(i, 1),
                active,
                [(idx, k, y[k, :7]) for k in range(skip, skip + rec["chunk"])],
            )
            idx += 1
        if queue:
            ref, offset, a = queue.pop(0)
        else:
            ref = offset = -1
            a = NEUTRAL.copy()
            a[6] = prev[6]
        if same:
            assert (ref, offset) == tuple(trace[i, :2])
            np.testing.assert_array_equal(a, orig[i])
        if diverge is None and (i >= len(orig) or not np.array_equal(a, orig[i])):
            diverge = i
        prev = a.copy()
        obs, bits = t.step(a)
        cmds.append(prev)
        checks.append(bits)
        states.append(t.snapshot())
        if same:
            np.testing.assert_array_equal(states[-1], poses[i + 1])
        if mode != "identical" and (t.done(own) or t.done(alt)):
            break
    if mode == "identical":
        assert diverge is None and idx == len(calls) and t.done(own) == rec["success"]
    if mode != "identical" and len(cmds) <= cut:
        # The paired task could have been stable at an earlier tick. Do
        # not call such a completion an effect of the second signal.
        matched = False
    else:
        matched = True
    targets = alt if t.done(alt) else own
    row = outcome(t, targets)
    assert not (t.done(own) and t.done(alt))
    row.update(
        mode=mode,
        initial=rec["initial"],
        start=rec["start"],
        layout=rec["layout"],
        case=rec["case"],
        pair=rec["pair"],
        own=own,
        alternative=alt,
        previously=rec["on_time"],
        cut=cut,
        own_ok=t.done(own),
        flip_ok=t.done(alt),
        own_order=outcome(t, own)["ordered"],
        flip_order=outcome(t, alt)["ordered"],
        own_terminal=bool(final),
        donor_terminal=bool(give),
        compared=matched,
        changed_at=diverge,
        changed_pixels=late,
        alpha=[],
        begin=0,
        prefix=frozen(np.asarray(states[: min(len(states), cut + 1)]))[:16],
    )
    return row, {"states": states, "actions": cmds, "checks": checks, "init": init}


def run(a):
    trials = sorted(a.source.glob("*/*.json"))
    net = Infer(a.weights)
    d = Slots(a.head)
    t = Basket()
    try:
        for j, f in enumerate(trials):
            if j % a.workers != a.rank:
                continue
            if not a.lo <= int(f.parent.name) < a.hi:
                continue
            for key in a.modes.split(","):
                assert key in ("identical", "flip", "mute")
                dst = a.dest / key / f.parent.name / f.stem
                if dst.with_suffix(".json").exists():
                    continue
                r, z = execute(t, net, d, f, key)
                if r is not None:
                    store(dst, r, z)
                    print(
                        key,
                        r["layout"],
                        r["pair"],
                        r["own_ok"],
                        r["flip_ok"],
                        r["changed_at"],
                        len(r["changed_pixels"]),
                        flush=True,
                    )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("head", type=Path)
    p.add_argument("--modes", default="identical,flip,mute")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--lo", type=int, default=24000)
    p.add_argument("--hi", type=int, default=24048)
    run(p.parse_args())
