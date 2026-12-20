"""Offline controls. Replay the complete unchanged-world commands in each changed world.

Also replay the policy's original commands and extract finger and object positions.
Only the evaluator reads positions. The control has no sensor feedback after the split.
"""

import argparse
from pathlib import Path

import numpy as np
from bag_audit import read
from bag_eval import outcome
from demos import store
from scene import NEUTRAL, frozen
from slip_world import Slip


def rollout(t, source, record):
    station = source.with_name("-1")
    r, s = read(source), read(station)
    assert r["event"]["tick"] == s["event"]["tick"]
    assert r["initial"] == s["initial"] and r["targets"] == s["targets"]
    e = r["event"]
    t.choose(e["item"], e["tick"], e["direction"], e["mm"])
    with np.load(source.with_suffix(".npz")) as z:
        init, hist, actual = z["init"], z["states"], z["actions"]
    with np.load(station.with_suffix(".npz")) as z:
        blind = z["actions"]
        np.testing.assert_array_equal(z["init"], init)
        np.testing.assert_array_equal(
            z["states"][: e["tick"] + 1], hist[: e["tick"] + 1]
        )
    planned = blind if record == "blind" else actual
    limit = r["limit"] if record == "blind" else r["steps"]
    obs = t.reset(init)
    states = [t.snapshot()]
    actions, bits, hand = [], [], []
    for j in range(limit):
        if j < len(planned):
            u = planned[j]
        else:
            u = NEUTRAL.copy()
            u[-1] = planned[-1, -1]
        hand.append(obs["robot0_eef_pos"].copy())
        obs, v = t.step(u)
        states.append(t.snapshot())
        bits.append(v)
        actions.append(u)
        if t.done(r["targets"]):
            break
    assert t.entry == e
    if record == "policy":
        np.testing.assert_array_equal(actual, np.array(actions))
        np.testing.assert_array_equal(hist, np.asarray(states))
        assert r["steps"] == t.n
    out = outcome(t, r["targets"])
    out.update(
        start=frozen(states[0]),
        initial=frozen(init),
        begin=0,
        event=e,
        layout=r["layout"],
        record=record,
        alpha=[],
        command_source=frozen(planned)[:16],
    )
    return out, {
        "init": init,
        "actions": actions,
        "checks": bits,
        "states": states,
        "position": hand,
    }


def run(a):
    files = sorted(
        f
        for d in a.sources
        for f in d.glob("*/*/*.json")
        if f.with_suffix(".npz").exists()
    )
    t = Slip(False)
    try:
        for j, f in enumerate(files):
            if j % a.workers != a.rank:
                continue
            for label in (
                ("policy",) if f.stem == "-1" or a.no_blind else ("blind", "policy")
            ):
                dst = a.dest / label / f
                if dst.exists():
                    continue
                r, z = rollout(t, f, label)
                store(dst.with_suffix(""), r, z)
                print(f, label, r["success"], r["steps"], flush=True)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--no-blind", action="store_true")
    run(p.parse_args())
