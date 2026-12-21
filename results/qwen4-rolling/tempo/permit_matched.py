"""Comparable rows only. Keep the 48 trials with a native pi policy separate
from the full 256 trials per Qwen/Ora variant. No extrapolation or retries.
"""

import argparse
import json
from pathlib import Path

from deadline_pairs import estimate, order
from permit_stats import report
from report import get


def read(path, names, count):
    rows = get(path)
    assert set(rows) == set(names)
    keys = [(i, j) for i in range(37300, 37300 + count) for j in range(8)]
    for label, v in rows.items():
        v.sort(key=order)
        assert list(map(order, v)) == keys
        assert all(
            r["case"] == r["layout"] - 37300
            and r["mode"] == ("movie" if label == "ora" else label)
            and r["family"] == ("route" if r["case"] % 2 == 0 else "inventory")
            and (not r["ok"] or r["elapsed"] <= 12000)
            for r in v
        )
    return rows


def decisions(rows):
    """Separate text generation, in-time signal delivery, and physical success.
    Goals offered after the arm has finished cannot control that trial.
    """
    final = [r for r in rows if "candidate" in r]
    arrived = [r for r in rows if "choice" in r]
    unavailable = [r for r in rows if "choice" not in r]
    assert all(r["candidate"] == r["choice"] for r in arrived)
    assert all(("candidate" in r) == ("decision" in r) for r in rows)
    early = [r for r in rows if "first_goal" in r]
    corrected = [
        r
        for r in early
        if r["first_goal"] != r["goal"] and r.get("choice") == r["goal"]
    ]
    wrong_pick_corrected = [
        r for r in corrected if (r["first_goal"] >= 3) != (r["goal"] >= 3)
    ]
    return {
        "n": len(rows),
        "final_produced": len(final),
        "final_correct_even_if_unused": sum(r["candidate"] == r["goal"] for r in final),
        "never_produced": len(rows) - len(final),
        "produced_but_inactive": len(final) - len(arrived),
        "active": len(arrived),
        "active_correct": sum(r["choice"] == r["goal"] for r in arrived),
        "completed_without_active_final": sum(r["ok"] for r in unavailable),
        "early_complete_goal_offered": len(early),
        "early_offered_and_no_final": sum("choice" not in r for r in early),
        "early_right_final_wrong": sum(
            r["first_goal"] == r["goal"] and r["choice"] != r["goal"]
            for r in early
            if "choice" in r
        ),
        "early_wrong_final_right": len(corrected),
        "completed_after_correction": sum(r["ok"] for r in corrected),
        "wrong_lift_despite_correction": sum(r["wrong_lift"] for r in corrected),
        "wrong_item_then_correct_final": len(wrong_pick_corrected),
        "completed_after_item_correction": sum(r["ok"] for r in wrong_pick_corrected),
        "wrong_lift_despite_item_correction": sum(
            r["wrong_lift"] for r in wrong_pick_corrected
        ),
    }


def build(folder):
    data = read(folder / "pm-main.gz", ["locked", "old", "wait"], 32)
    data.update(read(folder / "pm-ora.gz", ["ora"], 32))
    native = read(folder / "pm-pi.gz", ["direct", "raw"], 6)
    matched = {k: [r for r in v if r["case"] < 6] for k, v in data.items()}
    matched.update(native)
    tags = ["locked:" + k for k in matched if k != "locked"]
    first = report(matched, tags)
    diff = {}
    for name, group in (("full", data), ("first_six", matched)):
        diff[name] = {
            k: estimate(group["locked"], rows)
            for k, rows in group.items()
            if k != "locked"
        }
    return {
        "matched": first,
        "additional_intervals": diff,
        "final_signals": {k: decisions(v) for k, v in data.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=Path.cwd())
    print(
        json.dumps(
            build(p.parse_args().folder), allow_nan=False, sort_keys=True, indent=1
        )
    )
