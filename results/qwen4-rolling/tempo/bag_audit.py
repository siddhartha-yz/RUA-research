"""Reconstruct complete training or evaluation episodes from actions, without images."""

import argparse
import json
from pathlib import Path

import numpy as np
from bag_world import Basket
from demos import store
from scene import NEUTRAL, frozen


def read(path):
    return json.loads(path.with_suffix(".json").read_bytes())


def traverse(t, path, rendered=False):
    r = read(path)
    if "alpha" in r:
        assert r.get("begin", 0) == 0
        r["begin"] = 0
    names = r["targets"]
    with np.load(path.with_suffix(".npz")) as z:
        p, u, checks = z["states"], z["actions"], z["checks"]
        assert (
            r["steps"] == len(u) == len(p) - 1 == len(checks)
            and len(u) > 0
            and np.isfinite(u).all()
        )
        if not r["begin"]:
            v = z["init"]
            assert frozen(v) == r["initial"]
            t.reset(v)
        assert t.n == r["begin"] and r["start"] == frozen(t.snapshot())
        if "hand" in z:
            hand = z["hand"]
            assert len(hand) == len(u)
        else:
            hand = None
        if rendered and r["success"]:
            assert hand is not None and "rgb" in z
        np.testing.assert_array_equal(p[0], t.snapshot())
        for i, a in enumerate(u):
            _, bits = t.step(a)
            np.testing.assert_array_equal(bits, checks[i])
            np.testing.assert_array_equal(p[i + 1], t.snapshot())
        assert r["first"] == t.first.tolist() and r["end"] == t.end.tolist()
        assert r["success"] == t.done(names)
        return r, u[-1]


def validate(t, path):
    if path.parent.parent.name == "two":
        left = path.parents[2] / "one" / path.parent.name / path.stem[0]
        first, _ = traverse(t, left)
        assert first["success"] and t.done(first["targets"])
        z = read(path)
        assert z["begin"] == first["steps"] and z["initial"] == first["initial"]
    r, prev = traverse(t, path, "alpha" not in read(path))
    u = NEUTRAL.copy()
    u[-1] = prev[-1]
    stable = []
    if r["success"]:
        for _ in range(50):
            t.step(u)
            stable.append(t.done(r["targets"]))
    return {
        "verified": True,
        "steps": r["steps"],
        "begin": r["begin"],
        "targets": r["targets"],
        "success": r["success"],
        "still": sum(stable),
        "last": stable[-1] if stable else None,
    }


def run(a):
    t = Basket(False)
    try:
        cases = sorted(
            f
            for p in a.src
            for f in p.glob("*/*/*.json")
            if f.with_suffix(".npz").is_file() and a.begin <= int(f.parent.name) < a.end
        )
        for i, f in enumerate(cases):
            if i % a.workers != a.rank:
                continue
            dest = a.out / f
            if dest.exists():
                continue
            check = validate(t, f)
            store(dest, check, None)
            print(i, f, check["success"], check["still"], flush=True)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("src", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--end", type=int, default=10**6)
    run(p.parse_args())
