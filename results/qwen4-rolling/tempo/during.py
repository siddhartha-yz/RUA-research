"""Rolling pickup evidence. A terminal label can be observed while no demonstration-token alignment exists.

A training rollout contributes a single unit of weight, irrespective of thought length.
No test-time feature uses time to a future boundary. "Lead" is measured only for scoring.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from readiness import validate
from state_fit import read


def windows(r, width=16, stride=8):
    stop = r["think_end"]
    n = min(len(r["h"]), stop - 1 if stop > 0 else len(r["h"]))
    ticks = np.arange(width, n + 1, stride, dtype="i8")
    if not len(ticks):
        return None
    # No alignment to a word or teacher step. Each interval ends at the
    # present token; the end of the thought is only a training cutoff.
    a = r["h"].astype("f")
    h = np.lib.stride_tricks.sliding_window_view(a[:n], width, axis=0)[::stride].mean(
        -1
    )
    assert len(h) == len(ticks) and np.allclose(h[0], a[:width].mean(0))
    return ticks, h


def records(rows, width, stride):
    for row in rows:
        out = windows(row, width, stride)
        if out is None:
            continue
        ticks, x = out
        truth = np.full(len(x), 2 * row["object"] - 1, dtype="f")
        yield row, x, ticks, truth


def fit(rows, width=16, stride=8, kind="expected", reg=0.1):
    import torch

    mats = []
    labels = []
    weights = []
    for r, x, _t, y in records(rows, width, stride):
        if kind == "stable" and not r.get("shared", True):
            continue
        if kind == "defer" and not r.get("shared", True):
            y = np.zeros_like(y)
        mats.append(x)
        labels.append(y)
        weights.append(np.full(len(y), 1 / len(y), dtype="f"))
    x, y, w = (
        torch.as_tensor(np.concatenate(col), device="cuda").float()
        for col in (mats, labels, weights)
    )
    w = w / w.sum()
    mu = x.T @ w
    bias = y @ w
    centered = x - mu
    k = centered.T @ (centered * w[:, None])
    k.diagonal().add_(k.trace() * (reg / len(mats)))
    beta = torch.linalg.solve(k, centered.T @ ((y - bias) * w))
    return beta.cpu().numpy(), float((bias - mu @ beta).item()), len(x)


def accepted(scores, ticks, conf, span):
    n = 0
    last = 0
    for val, t in zip(scores, ticks, strict=True):
        bit = (1 if val > 0 else -1) if abs(val) >= conf else 0
        n = n + 1 if bit and bit == last else int(bool(bit))
        if n >= span:
            return int(t), int(bit > 0)
        last = bit
    return 0, -1


def evaluate(data, coef, shift, shape, points):
    out = {}
    for fam in sorted({z[0]["family"] for z in data}):
        values = [
            (r, np.round(x @ coef + shift, 6), t)
            for r, x, t, _ in data
            if r["family"] == fam
        ]
        for conf, span in points:
            choose = []
            for r, v, t in values:
                tick, y = accepted(v, t, conf, span)
                if tick > 0:
                    choose.append(
                        (
                            tick,
                            y == r["object"],
                            r["stop"] - tick + 1 if r["ready"] else -1,
                        )
                    )
            sub = out.setdefault(fam, {})
            sub[str(conf) + "/" + str(span)] = {
                "n": len(values),
                "emits": len(choose),
                "wrong": sum(not v[1] for v in choose),
                "median_emit": float(np.median([v[0] for v in choose]))
                if choose
                else None,
                "mean_earlier_if_correct": round(
                    sum(max(0, v[2]) for v in choose if v[1]) / len(values), 3
                ),
                "correct_earlier_64": sum(v[1] and v[2] >= 64 for v in choose),
            }
    return out


def run(a):
    import torch

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tr = read(a.root / "train") + read(a.root / "cards")
    validate(tr)
    dev = [r for r in read(a.root / "points") if r["effort"] != "off"]
    assert len(dev) == 80 and len(tr) == 720
    assert len({r["effort"] for r in dev + tr}) == 1
    stats = {}
    a.dest.mkdir(exist_ok=True, parents=True)
    for width in [8, 16, 32]:
        data = list(records(dev, width, 8))
        for kind in ("expected", "stable", "defer"):
            for reg in (0.1, 1, 5):
                coef, shift, n = fit(tr, width, 8, kind, reg)
                ident = f"{width}_{kind}_{reg}"
                np.savez(
                    a.dest / (ident + ".npz"),
                    coef=coef,
                    shift=shift,
                    width=width,
                    stride=8,
                    reg=reg,
                    kind=kind,
                    n=n,
                )
                points = [
                    (x, y)
                    for x in (0.35, 0.45, 0.55, 0.65, 0.75, 0.9)
                    for y in (1, 2, 3, 4)
                ]
                stats[ident] = evaluate(data, coef, shift, width, points)
                print(ident, n, flush=True)
    (a.dest / "summary.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    run(p.parse_args())
