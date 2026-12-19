"""Assemble initial observations. Record exactly what differed at inference."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from coverage_cases import read, save
from coverage_run import assignment


def retained(g, i, b):
    marker = f"{i:03d}"
    if not b:
        return g / "step/grid" / marker / "keep", g / "step/capture", "keep"
    return (
        g / "extended/results" / marker / "baseline",
        g / "extended" / ("1" if i <= 22 else "2") / "capture",
        "baseline",
    )


def captured(d, worker, i, b, tag="s2"):
    name = tag + ("go" if b else "stay")
    return d / "tracks" / f"{i:03d}" / name, d / f"worker{worker}/capture", name


def equal(d1, d2, i, n):
    left, lc, ln = d1
    right, rc, rn = d2
    for f, keys in [
        ("policy", ["actions", "states", "predictions", "digests", "last"]),
        ("sim", ["motion", "poses"]),
    ]:
        with (
            np.load(left / (f + ".npz"), allow_pickle=False) as x,
            np.load(right / (f + ".npz"), allow_pickle=False) as y,
        ):
            for k in keys:
                assert np.array_equal(x[k], y[k]), (f, k)
    for j in range(n):
        assert np.array_equal(
            np.load(lc / f"grid{i:03d}_{ln}_{j:03d}.npy", allow_pickle=False),
            np.load(rc / f"grid{i:03d}_{rn}_{j:03d}.npy", allow_pickle=False),
        )
    for j in range(10):
        f = f"grid{i:03d}_past{j}.npy"
        assert np.array_equal(
            np.load(lc / f, allow_pickle=False), np.load(rc / f, allow_pickle=False)
        )


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def main(a):
    d = a.root
    rows = read(d / "input/pairs.json")
    w = assignment(rows)
    a.out.mkdir(exist_ok=False, parents=True)
    data = []
    for row in rows:
        i = row["i"]
        stem = f"{i:03d}"
        source = (
            a.session
            / "prepared"
            / row["base"]
            / "observations"
            / (row["id"] + "_current.png")
        )
        with Image.open(source) as im:
            assert im.size == (400, 200)
            digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        with np.load(
            a.session / "embeddings" / (row["id"] + ".npz"), allow_pickle=False
        ) as z:
            saved = z["features"]
        with np.load(d / "input/pairs" / (stem + ".npz"), allow_pickle=False) as z:
            state = z["hist"][-1]
        current = []
        comparisons = []
        for b in (0, 1):
            old = i < 100 and a.grip is not None
            original = retained(a.grip, i, b) if old else captured(d, w[i], i, b)
            if i == 23 and old:
                equal(original, captured(d, w[i], i, b), i, 140 if b else 60)
            folder, capture, name = original
            start = np.load(capture / f"grid{stem}_{name}_000.npy", allow_pickle=False)
            with np.load(folder / "policy.npz", allow_pickle=False) as q:
                assert np.array_equal(start[0], q["last"][0])
                with np.load(
                    d
                    / ("archive" if old else "tracks")
                    / stem
                    / ("s2go" if b else "s2stay")
                    / "policy.npz",
                    allow_pickle=False,
                ) as archive:
                    assert np.array_equal(archive["actions"], q["actions"])
                history = np.stack(
                    [
                        np.load(capture / f"grid{stem}_past{j}.npy", allow_pickle=False)
                        for j in range(10)
                    ]
                )
                if b == 0:
                    seen = q["digests"][0]
                    measured = q["states"][0]
                    previous = history
                else:
                    assert q["digests"][0] == seen and np.array_equal(
                        q["states"][0], measured
                    )
                    assert np.array_equal(previous, history)
                comparisons.append(
                    {
                        "pixels": bool(seen == digest),
                        "exact": bool(np.array_equal(start, saved[b + 1])),
                        "roundtrip": bool(
                            np.array_equal(start.astype("float16"), saved[b + 1])
                        ),
                        "last": cosine(start[0], saved[b + 1, 0]),
                        "visual": cosine(start[1:], saved[b + 1, 1:]),
                        "action": q["actions"][0].tolist(),
                    }
                )
            current.append(start)
        data.append(
            {
                "i": i,
                "arms": comparisons,
                "xyz_mm": float(np.linalg.norm(measured[:3] - state[:3]) * 1000),
                "max_state": float(abs(measured - state).max()),
            }
        )
        np.savez_compressed(
            a.out / (stem + ".npz"),
            now=np.stack(current),
            previous=previous,
            measured=measured,
        )
    save(a.out / "compare.json", data)
    for k in ("pixels", "exact", "roundtrip", "last", "visual"):
        z = [v[k] for row in data for v in row["arms"]]
        print(k, sum(z) if type(z[0]) is bool else np.quantile(z, [0, 0.5, 1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "grip", "session", "out"):
        p.add_argument("--" + k, type=Path, required=k != "grip")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
