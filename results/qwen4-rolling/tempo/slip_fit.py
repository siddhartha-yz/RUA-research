"""Continue one frozen-initialization pair on either feedback or original examples.

Oversampling ordinary grasps of the same item is the control. Each side draws
the same (demonstration, command offset) pairs and the same background examples.
Both forecast entire eight-step windows with future *targets* only.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from bag_data import load, verified
from bag_fit import train
from student import LENGTH


def intervals(a, item=6, limit=None):
    assert a.source.is_dir() and a.root.is_dir()
    assert item in (0, 1, 2, 4, 5, 6)
    count = a.count if limit is None else limit
    result, index = [], []
    counts = Counter()
    seen = set()
    holds = 0
    expected = set()
    for i in range(a.start, a.start + count):
        f = a.root / "one" / str(i) / str(item)
        if not f.with_suffix(".json").is_file() or not verified(f)["success"]:
            continue
        with np.load(f.with_suffix(".npz")) as z:
            pressed = z["actions"][:, 6] > 0
        g = int(np.flatnonzero(pressed)[0])
        if pressed[g : g + 15].sum() >= 15:
            expected.update((i, k, s) for k in (8, 14) for s in (1, 3, 5, 7))
    for f in sorted(a.source.glob(f"*/*/{item}.json")):
        if limit is not None and int(f.parent.name) >= a.start + limit:
            continue
        q = load(f)
        y = load(Path("baudit") / f)
        assert (
            q["render"] and q["targets"] == [item] and q["layout"] == int(f.parent.name)
        )
        assert (
            y["verified"] and y["steps"] == q["steps"] and y["success"] == q["success"]
        )
        assert y["event"] == q["event"] and q["event"]["item"] == item
        if "rgb_first" in q:
            assert q["rgb_first"] == q["cut"] and a.span == 32
        t, d = q["when"], q["side"]
        layout = q["layout"]
        event = q["event"]
        assert event["mm"] == q["mm"] and q["mm"] in (25, 36)
        assert event["direction"] == d and q["cut"] == event["tick"] + q["wait"]
        assert q["cut"] == q["original"] - t + q["wait"] and 0 < q["wait"] <= 5
        key = (layout, t, d)
        assert key not in seen and key in expected
        seen.add(key)
        counts["attempt"] += 1
        if event["contact"] or event["lift"] or event["overlap"]:
            counts["blocked"] += 1
            continue
        if not q["success"] or q["extra_lift"]:
            counts["failed_or_extra"] += 1
            continue
        base = a.root / "one" / str(layout) / str(item)
        r = verified(base)
        assert (
            r["success"] and r["initial"] == q["initial"] and r["start"] == q["start"]
        )
        b = q["cut"]
        assert b > event["tick"] and b + a.span + LENGTH - 1 <= min(
            r["steps"], q["steps"]
        )
        with (
            np.load(base.with_suffix(".npz")) as orig,
            np.load(f.with_suffix(".npz")) as moved,
        ):
            np.testing.assert_array_equal(orig["actions"][:b], moved["actions"][:b])
            h = event["tick"] + 1
            np.testing.assert_array_equal(orig["states"][:h], moved["states"][:h])
            assert not np.array_equal(orig["states"][b], moved["states"][b])
            assert int(np.flatnonzero(orig["actions"][:, 6] > 0)[0]) == q["original"]
        if a.mode == "shift":
            result.append((f, "one", [item], q["steps"], b, a.span))
        else:
            result.append((base, "one", [item], r["steps"], b, a.span))
        counts["kept"] += 1
        holds += y["still"] == 50
        index.append([*key, q["mm"], q["wait"], q["scheme"], b])
    assert seen == expected and len(result) > 0
    info = {
        "mode_extra": a.mode,
        "counts_extra": dict(counts),
        "slice_length": a.span,
        "sets": len({x[0] for x in index}),
        "source_held": holds,
        "schedule": hashlib.sha256(json.dumps(index).encode()).hexdigest()[:16],
    }
    print(json.dumps(info), flush=True)
    return result, info


def run(a):
    assert a.start == 21500 and 1 <= a.count <= 144 and 8 <= a.span <= 40
    assert a.mode in ("shift", "control")
    intervals_, info = intervals(a)
    if not a.check:
        train(a, intervals_, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("mode", choices=("shift", "control"))
    p.add_argument("--root", type=Path, default=Path("room-flat"))
    p.add_argument("--earlier", type=Path, default=Path("bag-singles"))
    p.add_argument("--initial", type=Path, default=Path("bagfit3"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--seed", type=int, default=771382)
    p.add_argument("--span", type=int, default=32)
    p.add_argument("--count", type=int, default=144)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--extra-per-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.000065)
    p.set_defaults(
        start=21500,
        modes="read",
        init_step=18000,
        width=512,
        blocks=5,
        max_frames=410000,
        batch=128,
        xyz=1.0,
    )
    run(p.parse_args())
