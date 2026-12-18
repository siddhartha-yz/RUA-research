"""Recompute the paired readout statistics using only the published distances."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def dist(values):
    if not values:
        return None
    return dict(
        zip(
            ("p05", "p25", "p50", "p75", "p95", "max"),
            np.percentile(values, [5, 25, 50, 75, 95, 100]).round(10).tolist(),
            strict=True,
        )
    )


STAGES = (
    "state",
    "pooled_visual",
    "last",
    "projected",
    "next_buffer",
    "position",
    "pose",
    "grip",
)
COMPARISONS = ("swap", "old_new", "repeat", "to_current", "to_prior", "to_mean")


def layer(values):
    assert all(set(v) == set(COMPARISONS) for v in values)
    assert all(0 <= v[k] < 1e12 for v in values for k in COMPARISONS)
    ratios = [v["swap"] / v["old_new"] for v in values if v["old_new"] > 0]
    return {
        "raw": {k: dist([v[k] for v in values]) for k in COMPARISONS},
        "per_pair_swap_over_static": dist(ratios),
        "ratios_defined": len(ratios),
        "swaps_nonzero": sum(v["swap"] > 0 for v in values),
        "repeat_nonzero": sum(v["repeat"] > 0 for v in values),
        "swap_larger_than_static": sum(v["swap"] > v["old_new"] for v in values),
        "closer_to_current": sum(v["to_current"] < v["to_prior"] for v in values),
    }


def result(z):
    rs = z["rows"]
    assert len(z["replay"]) == 48 and all(v["steps"] == 10 for v in z["replay"])
    assert [(v["index"], v["branch"]) for v in z["replay"]] == [
        divmod(i, 2) for i in range(48)
    ]
    assert 0 < len(rs) <= 144 and all(r["new_tick"] + 2 == r["command"] for r in rs)
    ids = {(r["index"], r["branch"], r["new_tick"]) for r in rs}
    full = {(i, b, t) for i in range(24) for b in (0, 1) for t in (2, 4, 6)}
    assert len(ids) == len(rs) and ids <= full
    pose_ratios = [r["pose"]["swap"] / r["pose_size"] for r in rs if r["pose_size"] > 0]
    summary = {
        "paired_updates": len(rs),
        "not_used": sorted(full - ids),
        "recorded_replay_max_abs_error": max(v["max_abs"] for v in z["replay"]),
        "gripper_sign_changes": sum(r["grip_inverted"] for r in rs),
        "pose_size": dist([r["pose_size"] for r in rs]),
        "pose_swap_over_command": dist(pose_ratios),
        "pose_command_nonzero": len(pose_ratios),
        "steps": {k: layer([r[k] for r in rs]) for k in STAGES},
    }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--table", type=Path, default=Path("order_distances.jsonl.gz"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.raw:
        z = json.loads(a.raw.read_text())
        assert not a.table.exists()
        records = [{k: z[k] for k in ("conditions", "replay")}, *z["rows"]]
        data = "".join(
            json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
            for r in records
        ).encode()
        a.table.write_bytes(gzip.compress(data, mtime=0))
    with gzip.open(a.table, "rt") as f:
        z = json.loads(next(f))
        z["rows"] = list(map(json.loads, f))
    summary = result(z)
    a.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        "Count",
        len(z["rows"]),
        "max action replay error",
        summary["recorded_replay_max_abs_error"],
    )


if __name__ == "__main__":
    main()
