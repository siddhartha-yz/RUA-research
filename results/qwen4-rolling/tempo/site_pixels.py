"""Auxiliary pose regression for the three objects and three surfaces."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from reach_pixels import fit


def prepare(folder):
    tags = hashlib.sha256()
    rows = []
    starts = []
    err = []
    rgb = []
    locations = []
    orders = []
    for i in range(108):
        with np.load(folder / f"{i:04d}.npz") as d:
            a, b = d["rgb"], d["xyz"]
            assert a.shape == (128, 128, 128, 3) and b.shape == (128, 6, 3)
            rows.append(b)
            rgb.append(a)
            starts.append(str(d["reset"]))
            locations.append(d["canonical"])
            err.append(float(d["error"]))
            orders += ["".join(map(str, row)) for row in d["order"]]
            tags.update(a.tobytes())
            tags.update(b.tobytes())
    n = 96 * 128
    assert len(set(starts)) == 108
    labels = np.concatenate(rows)
    assert np.allclose(locations[0], locations, atol=1e-6)
    assert len(set(orders[:n])) == 6 and set(orders[n:]) <= set(orders[:n])
    assert len(set(orders[n:])) >= 5
    meta = {
        "train": n,
        "reserve": len(labels) - n,
        "canonical": locations[0].tolist(),
        "count": 6,
        "sha": tags.hexdigest()[:16],
        "height": np.median(labels[:n, :, 2], axis=0).tolist(),
        "train_orders": dict(Counter(orders[:n])),
        "val_orders": dict(Counter(orders[n:])),
        "worst": max(err),
    }
    return (
        torch.as_tensor(np.concatenate(rgb), device="cuda"),
        torch.as_tensor(labels[:, :, :2].copy(), device="cuda"),
        meta,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=Path("siteImgs"))
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--batch", type=int, default=112)
    p.add_argument("--seed", type=int, default=64022)
    fit(p.parse_args(), prepare)
