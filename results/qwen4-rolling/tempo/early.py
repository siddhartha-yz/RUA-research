"""Train an observation of one partial language property on simple directions only.
Keep the native vocabulary rows for destination decisions.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def read(file):
    return json.loads(file.read_text())


def collect(src, t):
    probes = []
    for file in sorted(src.glob("*.json")):
        r = read(file)
        if r["effort"] != "low":
            continue
        with np.load(file.with_suffix(".npz")) as f:
            when = f["when"].tolist()
            if t not in when:
                continue
            z = f["partial"][when.index(t)].astype("f")
            probes.append((z, r["object"], r["family"]))
    return (
        np.stack([x[0] for x in probes]).astype(float),
        np.array([x[1] for x in probes]),
        np.array([x[2] for x in probes]),
    )


def fit(x, goal, reg):
    y = goal * 2.0 - 1
    center = x.mean(axis=0)
    d = x - center
    kernel = d @ d.T
    penalty = np.trace(kernel) / len(kernel) * reg
    weight = d.T @ np.linalg.solve(kernel + penalty * np.eye(len(x)), y - y.mean())
    return weight.astype("f"), np.float32(y.mean() - center @ weight)


def learn(a):
    summary = []
    for t in [a.cut] if a.fixed else [1, 4, 8, 16, 24, 32, 48, 64]:
        train, y, tr = collect(a.root / "train", t)
        assert set(tr) == {"lookup"}
        X, c, _fa = collect(a.root / "dev", t)
        for reg in [0.01, 0.1, 1.0]:
            w, b = fit(train, y, reg)
            p = X @ w + b
            row = {
                "rows": len(y),
                "time": t,
                "penalty": reg,
                "dev": int(((p > 0) == c).sum()),
                "n": len(c),
                "margins": np.quantile((2 * c - 1) * p, [0.05, 0.5, 0.95])
                .round(3)
                .tolist(),
            }
            summary.append(row)
            if t == a.cut and reg == a.reg:
                np.savez(
                    a.dest,
                    weight=w,
                    bias=b,
                    cut=t,
                    head=np.load(a.root / "readout.npy"),
                    reg=reg,
                )
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--cut", type=int, default=16)
    p.add_argument("--reg", type=float, default=0.1)
    p.add_argument("--fixed", action="store_true")
    learn(p.parse_args())
