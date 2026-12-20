"""Explain why the 2.5 second, no-motion post-check sometimes loses a pass.

A success is required to keep its original score. This script changes no actions
until the score has been recorded. It then issues zero motion and holds the last
finger command for 50 more ticks. Cases are checked against replay.py separately.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scene import NEUTRAL, WINDOW, Table


def extra(t, p):
    row = json.loads(p.read_bytes())
    assert row["success"]
    y = row.get("goal", row.get("y"))
    obj = int(y >= 3)
    with np.load(p.with_suffix(".npz")) as z:
        t.reset(z["initial"])
        cmds, states, checks = z["actions"], z["states"], z["checks"]
    for n, cmd in enumerate(cmds, 1):
        _, bits = t.step(cmd)
        assert np.array_equal(bits, checks[n - 1])
        assert np.array_equal(t.snapshot(), states[n])
    assert t.end[y] == len(cmds)
    baseline = t.xyz()[obj]
    finger = cmds[-1, 6]
    u = NEUTRAL.copy()
    u[-1] = finger
    passes = []
    touch = []
    site = []
    pos = []
    for _ in range(50):
        _, bits = t.step(u)
        pos.append(t.xyz()[obj])
        passes.append(int(bits[9 + y]))
        touch.append(int(bits[obj]))
        site.append(int(bits[4 + y]))
    tail = np.asarray(pos[-WINDOW:])
    shift = np.linalg.norm(tail - tail[-1], axis=1).max()
    reasons = [
        k
        for k, flag in (
            ("touch", any(touch[-WINDOW:])),
            ("site", not site[-1] or sum(site[-WINDOW:]) < 9),
            ("shift", shift > 0.010),
        )
        if flag
    ]
    assert bool(passes[-1]) == (not reasons)

    def first(x):
        return x.index(1) + 1 if 1 in x else 0

    return {
        "goal": y,
        "first_loss": first([1 - k for k in passes]),
        "released_command": bool(finger < 0),
        "passing": sum(passes),
        "final": passes[-1],
        "first_touch": first(touch),
        "touch": sum(touch),
        "site": sum(site),
        "last_site": site[-1],
        "late_touch": sum(touch[-WINDOW:]),
        "late_site": sum(site[-WINDOW:]),
        "late_mm": round(float(1000 * shift), 4),
        "peak_mm": round(
            float(1000 * np.linalg.norm(np.asarray(pos) - baseline, axis=1).max()), 3
        ),
        "reasons": reasons,
    }


def run(a):
    t = Table(False)
    try:
        count = 0
        for folder in a.inputs:
            for p in sorted(folder.rglob("*.json")):
                if a.goal is not None and p.stem != str(a.goal):
                    continue
                if (
                    not p.with_suffix(".npz").exists()
                    or not json.loads(p.read_bytes())["success"]
                ):
                    continue
                if a.at is not None and json.loads(p.read_bytes())["at"] != a.at:
                    continue
                if a.goal is not None:
                    r = json.loads(p.read_bytes())
                    assert r.get("goal", r.get("y")) == a.goal
                count += 1
                if count % a.workers != a.rank:
                    continue
                assert not p.is_absolute() and ".." not in p.parts
                out = a.out / p
                if out.exists():
                    continue
                result = extra(t, p)
                out.parent.mkdir(exist_ok=True, parents=True)
                out.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
                print(count, p, result["reasons"], flush=True)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--at", type=int)
    p.add_argument(
        "--goal-file",
        dest="goal",
        type=int,
        choices=range(5),
        help="Only paths named after their target. Use with motor-only branch logs.",
    )
    run(p.parse_args())
