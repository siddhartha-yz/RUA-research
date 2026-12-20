"""Separate delivery failures, wrong commands and missed motor deadlines, keeping the full denominator."""

import argparse
import json
from pathlib import Path

import numpy as np
from pulse_stats import paid, primary, right, verify
from report import get, q


def decompose(rows):
    success = [r for r in rows if r["ok"]]
    out = {
        "n": len(rows),
        "complete": len(success),
        "charged_s": round(float(np.mean([paid(r) for r in rows])), 5),
        "actual_s": round(float(np.mean([r["elapsed"] * 0.001 for r in rows])), 5),
    }
    if "turns" not in rows[0]:
        return out
    out.update(
        missing=sum("choice" not in r for r in rows),
        right=sum(map(right, rows)),
        wrong=sum("choice" in r and not right(r) for r in rows),
        right_failed=sum(right(r) and not r["ok"] for r in rows),
        other_done=sum(not right(r) for r in success),
        text_active_after_12=sum(r["turns"][-1]["done"] > 12000 for r in rows),
        beyond_arm=sum(r["turns"][-1]["done"] > r["elapsed"] for r in rows),
        cost_to_drain_s=round(
            float(
                np.mean(
                    [max(r["elapsed"], r["turns"][-1]["done"]) * 0.001 for r in rows]
                )
            ),
            5,
        ),
        worker_or_arm_median_s=q(
            max(r["elapsed"], r["turns"][-1]["done"]) * 0.001 for r in rows
        ),
        success_with_early=sum(r["ok"] and r["moved_before"] for r in rows),
        missed_by_time=sum(
            r["steps"] == 240 and r["first"] > 0 and not r["ok"] for r in rows
        ),
    )
    assert out["right"] + out["wrong"] + out["missing"] == len(rows)
    times = {}
    for t in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        active = [r for r in rows if "choice" in r and r["received"] <= t * 1000]
        times[t] = {
            "sent": len(active),
            "right": sum(map(right, active)),
            "done": sum(r["ok"] for r in active),
        }
    out["by_s"] = times
    return out


def audit(p, root):
    rows = get(p)["runs"]
    out = {}
    for k, g in rows.items():
        mismatches = []
        for r in g:
            path = Path("pulseA") / k / "till" / f"{r['case']:03d}" / str(r["pair"])
            a = get((root / "paudit" / path).with_suffix(".json"))
            assert a["verified"] and (
                a["success"],
                a["goal"],
                a["steps"],
                a["still"],
            ) == (r["ok"], r["goal"], r["steps"], r["held"])
            errors = a["sample_errors"]
            assert len(errors) == 5 and min(errors) >= 0
            if any(errors):
                mismatches.append([r["layout"], r["pair"], errors])
        out[k] = {"n": len(g), "samples": len(g) * 5, "discrepancies": mismatches}
    # Assess the only cross-run visual differences. Comparisons are made on
    # 128x256 arrays supplied to the LM. Native render hashes are not altered.
    for folder, case, k, diff in (
        ("pulseA/stream", 23, 9, 3),
        ("pulseOra/movie", 11, 3, 0),
    ):
        stem = Path("till") / f"{case:03d}" / f"{k}.npz"
        with (
            np.load(root / folder / stem) as b,
            np.load(root / "pulseA/movie" / stem) as c,
        ):
            delta = abs(np.int16(b["samples"][0]) - np.int16(c["samples"][0]))
            assert np.count_nonzero(delta) == diff and delta.max() <= 1
            out[folder] = {
                "layout": 30800 + case,
                "pair": k,
                "different_channel_values": diff,
                "max": int(delta.max()),
                "different_pixels": int(delta.any(-1).sum()),
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archives", nargs="+", type=Path)
    p.add_argument(
        "--raw", type=Path, help="verify the primary Qwen4 test camera samples"
    )
    a = p.parse_args()
    out = {}
    for path in a.archives:
        blob = get(path)
        assert blob["split"] == "test"
        for name, g in blob["runs"].items():
            assert name not in out
            verify(g, 10)
            out[name] = decompose(primary(g))
    if a.raw:
        out["replay"] = audit(a.archives[0], a.raw)
    print(json.dumps(out, indent=1, sort_keys=True, allow_nan=False))
