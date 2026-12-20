"""Repeat the two-by-two motor test. Cache the measured blind prefix, never a target-dependent suffix."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from act import Infer, form
from demos import store
from scene import NEUTRAL, Table
from student import known, prep


def rollout(t, case, policy, target, prefix, delay, limit=240):
    obs = t.reset(case)
    cmd = NEUTRAL.copy()
    hand = None
    xs = []
    acts = []
    words = []
    phys = [t.snapshot()]
    bits = []
    queue = []
    for tick in range(limit):
        condition = prep(1) if tick < delay else known(target)
        v, hand = form(obs, hand, cmd, condition)
        if tick < delay:
            cmd = prefix[tick].copy()
        else:
            if not queue:
                queue = list(policy.predict(v)[:4])
            cmd = queue.pop(0)
        obs, flags = t.step(cmd)
        phys.append(t.snapshot())
        acts.append(cmd)
        bits.append(flags)
        words.append(condition)
        xs.append(hand)
        if t.end[target] > 0:
            break
    assert len(acts) > delay
    return {
        "initial": case,
        "states": phys,
        "actions": acts,
        "language": words,
        "hand": xs,
        "checks": bits,
    }


def blank(t, case, policy, n):
    obs = t.reset(case)
    cmd = NEUTRAL.copy()
    hand = None
    seq = []
    states = [t.snapshot()]
    queue = []
    for _ in range(n):
        v, hand = form(obs, hand, cmd, prep(1))
        if not queue:
            queue = list(policy.predict(v)[:4])
        cmd = queue.pop(0)
        obs, _ = t.step(cmd)
        assert not (t.end > 0).any()
        states.append(t.snapshot())
        seq.append(cmd)
    return np.array(seq), np.array(states)


def run(a):
    stages = ("match", "pair")
    heads = []
    for stem in stages:
        path = a.root / (stem + str(a.version))
        params = json.loads((path / "fit.json").read_bytes())
        assert params["seed"] == a.version + 63194 and params["steps"] == 12000
        assert (
            params["labels"] == [271, 272, 269, 182, 182]
            and params["params"] == 8074660
        )
        heads.append(Infer(path / "12000.pt"))
    t = Table()
    try:
        jobs = [
            (i, p)
            for i in list(range(1200, 1224)) + list(range(1300, 1316))
            for p in (0, 1)
        ]
        random.Random(a.version + 11495).shuffle(jobs)
        for j, (i, p) in enumerate(jobs):
            if j % a.workers != a.rank or (a.extra and i < 1300):
                continue
            case = t.train_start(i + 4000, 0.0 if i < 1300 else 0.024)
            folder = "cross" if i < 1300 else "shiftcross"
            dest = a.out / f"run{a.version}"
            saved = dest / "blind" / str(p) / f"{i}.npz"
            if a.extra:
                assert a.version == 1
                with np.load(
                    a.root / (folder + str(p) + str(p)) / "t65" / str(i) / "3.npz"
                ) as f:
                    u, states = f["actions"][:65], f["states"][:66]
                    np.testing.assert_array_equal(case, f["initial"])
            elif saved.exists():
                with np.load(saved) as f:
                    u, states = f["actions"], f["states"]
                    np.testing.assert_array_equal(case, f["initial"])
            else:
                u, states = blank(t, case, heads[p], 65)
                saved.parent.mkdir(parents=True, exist_ok=True)
                tmp = saved.with_suffix(".partial.npz")
                np.savez(tmp, actions=u, states=states, initial=case)
                tmp.replace(saved)
            for k in [4] if a.extra else (0, 4, 65):
                for s in (0, 1):
                    if p != s and k == 0:
                        continue
                    for y in (3, 4):
                        path = (
                            dest
                            / (folder + str(p) + str(s))
                            / f"t{k}"
                            / str(i)
                            / str(y)
                        )
                        if path.with_suffix(".json").exists():
                            continue
                        data = rollout(t, case, heads[s], y, u, k)
                        np.testing.assert_array_equal(
                            states[: k + 1], data["states"][: k + 1]
                        )
                        info = dict(
                            **t.outcome(),
                            success=bool(t.end[y] > 0),
                            case=i,
                            y=y,
                            at=k,
                            seed=63194 + a.version,
                        )
                        store(path, info, data)
                        print(
                            i,
                            p,
                            s,
                            k,
                            y,
                            info["steps"],
                            int(info["success"]),
                            flush=True,
                        )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--extra", action="store_true")
    run(p.parse_args())
