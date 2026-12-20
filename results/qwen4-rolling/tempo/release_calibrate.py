"""An additional early-start baseline. Training scores are all out of fold.
The development set was inspected before choosing this comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from release_read import ITEMS, MARGIN, Forecast, examples, readout
from report import get

from extract import save


def rows(head, folder, dataset):
    tr = examples(folder, dataset / "release-train.json", head.style, head.effort)
    dev = examples(folder, dataset / "release-dev.json", head.style, head.effort)
    assert len(tr) == 432 and len(dev) == 48
    x = np.stack([h["open"] for _, h in tr])
    y = np.array([ITEMS.index(r["code"][0]) for r, _ in tr])
    fold = np.array([r["case"] % 6 for r, _ in tr])
    pred = np.zeros((len(x), 6), "f")
    for i in range(6):
        fit = fold != i
        w, b = readout(x[fit], y[fit], 0.1)
        pred[~fit] = x[~fit] @ w.T + b
    margins = np.diff(np.sort(pred, axis=1)[:, -2:])[:, 0]
    out = {
        "train": [
            {"gap": float(g), "error": bool(e)}
            for g, e in zip(margins, pred.argmax(1) != y, strict=True)
        ],
        "dev": [],
    }
    for q, h in dev:
        v, p = head.early(h["open"])
        out["dev"].append(
            {
                "gap": head.margin(h["open"]),
                "risk": p,
                "error": bool(v[:6].argmax() != ITEMS.index(q["code"][0])),
                "compute": q["pair"] >= 2,
                "answer": q["monitor"] == q["code"],
                "valid": "second" in h,
                "correct": "second" in h
                and "".join(
                    ITEMS[i]
                    for i in head.late(h["first"], h["second"]).reshape(2, -1).argmax(1)
                )
                == q["code"],
            }
        )
    return out


def run(data):
    result = {}
    cut = None
    for split, samples in data.items():
        curve = {}
        for k in range(21):
            group = [r for r in samples if r["gap"] >= k / 20]
            errors = sum(r["error"] for r in group)
            curve[f"{k / 20:.2f}"] = [len(group), errors]
            if split == "train" and cut is None and group and 10 * errors <= len(group):
                cut = k / 20
        result[split] = {
            "n": len(samples),
            "initial_errors": sum(r["error"] for r in samples),
            "curve": curve,
        }
        if split == "dev":
            for name, idx in (("given", False), ("calculate", True)):
                g = [r for r in samples if r["compute"] == idx]
                result[name] = {
                    "n": len(g),
                    "error": sum(r["error"] for r in g),
                    "risk_starts": sum(r["risk"] <= 0.10 for r in g),
                    "risk_errors": sum(r["risk"] <= 0.10 and r["error"] for r in g),
                    "gap_starts": sum(r["gap"] >= MARGIN for r in g),
                    "gap_errors": sum(r["gap"] >= MARGIN and r["error"] for r in g),
                    "late": sum(r["valid"] for r in g),
                    "correct": sum(r["correct"] for r in g),
                    "text": sum(r["answer"] for r in g),
                }
    assert cut == MARGIN
    result["choice"] = cut
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--folder", type=Path, default=Path("offer"))
    a = p.parse_args()
    if a.root:
        path = a.root / a.folder
        save(a.data, rows(Forecast(path / "read.npz"), path, a.root))
    else:
        print(json.dumps(run(get(a.data)), sort_keys=True, indent=2, allow_nan=False))
