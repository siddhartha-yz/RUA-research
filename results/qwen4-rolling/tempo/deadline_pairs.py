"""Paired intervals for unpaused eight-question trials. Each resampled
unit is a complete layout. Use the reference minus (or over) the comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from pulse_stats import paid
from report import get


def order(r):
    return (r["layout"], r["pair"])


def estimate(x, y):
    """Every eight observations share the exact physical start."""
    assert len(x) == len(y) and len(x) in (48, 192, 256)
    layouts = sorted({r["layout"] for r in x})
    assert list(map(order, x)) == [(k, j) for k in layouts for j in range(8)]
    for a, b in zip(x, y, strict=True):
        for k in (
            "question",
            "layout",
            "family",
            "pair",
            "goal",
            "init",
            "reset",
            "image",
            "windows",
            "tint",
        ):
            assert a[k] == b[k], (k, order(a), a[k], b[k])
    n = len(x) // 8
    sample = np.random.default_rng(710389).integers(n, size=(10000, n))

    def aggregate(z):
        return np.asarray(z, dtype=np.float64).reshape(n, 8).mean(1)

    def summary(a, b, ratio=False):
        def effect(u, v):
            return u / v if ratio else u - v

        means = effect(a[sample].mean(1), b[sample].mean(1))
        return np.round(
            [effect(a.mean(), b.mean()), *np.quantile(means, [0.025, 0.975])], 6
        ).tolist()

    c, d = [aggregate([paid(r) for r in g]) for g in (x, y)]
    out = {"cost_ratio": summary(c, d, True), "cost_difference": summary(c, d)}
    for when in (6, 8, 10, 12):
        a, b = [
            aggregate([r["ok"] and r["elapsed"] <= 1000 * when for r in g])
            for g in (x, y)
        ]
        out[f"by{when}"] = summary(100 * a, 100 * b)
    for key in ("wrong_lift", "held"):

        def flag(r, key=key):
            return (
                r["wrong_lift"] if key == "wrong_lift" else r["ok"] and r["held"] == 50
            )

        a, b = [aggregate([flag(r) for r in g]) for g in (x, y)]
        out[key] = summary(100 * a, 100 * b)
    return out


def combined(group, ref):
    result = {}
    for label, rows in group.items():
        rows.sort(key=order)
        assert all(
            r["elapsed"] > 0 and (not r["ok"] or r["elapsed"] <= 12000) for r in rows
        )
        cost = np.array([paid(r) for r in rows])
        finish = np.array([r.get("finished", 0) for r in rows]) * 0.001
        result[label] = {
            "n": len(rows),
            "charged": float(cost.mean().round(6)),
            "charged_with_lm": float(np.maximum(cost, finish).mean().round(6)),
            "period_overrun": sum(r["late"] for r in rows),
            "ticks": sum(r["steps"] for r in rows),
            "lm_after_deadline": int(sum(finish > 12)),
            "by_second": {
                str(t): sum(r["ok"] and r["elapsed"] <= t * 1000 for r in rows)
                for t in range(1, 13)
            },
        }
    deltas = {k: estimate(group[ref], v) for k, v in group.items() if k != ref}
    return {"overall": result, "reference": ref, "contrasts": deltas}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args()
    group = {}
    for path in a.files:
        obj = get(path)
        assert not set(group) & set(obj)
        group.update(obj)
    print(
        json.dumps(
            combined(group, a.reference), indent=1, sort_keys=True, allow_nan=False
        )
    )
