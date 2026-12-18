"""Paired two-tick physics outcomes using only published derived quantities.

Summarize the absolute difference for each fork. Estimate signed mean differences
by averaging forks per branch, both branches per start, then starts equally.
Use the start, not a control tick, as the unit of the exploratory resampling.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from order_metrics import dist


def paired(y, ix):
    assert y.shape == (24,)
    return {
        "mean": round(float(y.mean()), 7),
        "ci": np.percentile(y[ix].mean(axis=1), [2.5, 97.5]).round(7).tolist(),
        "negative": int((y < 0).sum()),
        "positive": int((y > 0).sum()),
        "ties": int((y == 0).sum()),
    }


def metrics(rows, k, ix, branches):
    assert k in (0, 1)
    subs = [r for r in rows if r["branch"] in branches]
    ids = sorted({(r["index"], r["branch"]) for r in subs})
    assert len(ids) == len(branches) * 24

    def errors(arm):
        cell = [
            np.mean(
                [
                    r["error_mm"][arm][k]
                    for r in subs
                    if (r["index"], r["branch"]) == key
                ]
            )
            for key in ids
        ]
        return np.array(cell).reshape(24, -1).mean(axis=-1)

    ref = errors("forward")
    result = {
        "updates": len(subs),
        "forward_mean_error_mm": round(float(ref.mean()), 7),
        "prior_to_current_mm": dist([r["static_mm"][k] for r in subs]),
        "alternatives": {},
    }
    for arm in ("reverse", "prior", "current", "mean_rgb"):
        alt = errors(arm)
        d = [r["separation_mm"][arm][k] for r in subs]
        result["alternatives"][arm] = {
            "distance_to_forward_mm": dist(d),
            "mean_error_mm": round(float(alt.mean()), 7),
            "error_forward_minus_alternative_mm": paired(ref - alt, ix),
            "closer_on_forks": int(
                sum(r["error_mm"]["forward"][k] < r["error_mm"][arm][k] for r in subs)
            ),
            "farther_on_forks": int(
                sum(r["error_mm"]["forward"][k] > r["error_mm"][arm][k] for r in subs)
            ),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--source", type=Path)
    p.add_argument("--table", type=Path, default=Path("order_physics.jsonl.gz"))
    p.add_argument("--distances", type=Path, default=Path("order_distances.jsonl.gz"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.source:
        assert not a.table.exists()
        a.table.write_bytes(gzip.compress(a.source.read_bytes(), mtime=0))
    with gzip.open(a.table, "rt") as fp:
        rows = list(map(json.loads, fp))
    with gzip.open(a.distances, "rt") as fp:
        meta = json.loads(next(fp))
        match = list(map(json.loads, fp))
    assert 0 < len(rows) == len(match) <= 144 and len(meta["replay"]) == 48
    assert all(
        (r["index"], r["branch"], r["command"])
        == (m["index"], m["branch"], m["command"])
        for r, m in zip(rows, match, strict=True)
    )
    max_error = max(r["max_state_error"] for r in rows)
    assert max_error <= 1e-8
    cells = {}
    for i, item in enumerate(json.loads(a.plan.read_text())):
        cells.setdefault((item["suite"], item["split"]), []).append(i)
    assert len(cells) == 8 and all(len(group) == 3 for group in cells.values())
    rng = np.random.default_rng(81121)
    ix = np.concatenate(
        [rng.choice(g, (10000, len(g))) for g in cells.values()], axis=1
    )
    result = {"updates": len(rows), "max_reference_state_error": max_error}
    for k, name in enumerate(("after_100_ms", "after_200_ms")):
        result[name] = {
            s: metrics(rows, k, ix, br)
            for s, br in (("both", (0, 1)), ("keep", (0,)), ("switch", (1,)))
        }
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Verified", len(rows), "matched two-tick forks per visual condition.")


if __name__ == "__main__":
    main()
