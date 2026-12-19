"""Check the new object's contacts in the object-change slice against all earlier terminal records."""

import argparse
import json
from pathlib import Path
from statistics import median

from reaction_scores import ALL, PAIRS, dump, get

GROUPS = {
    "new_object": [3, 7, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23],
    "same_object": [0, 1, 2, 4, 5, 8, 9, 10, 15, 20],
    "new_task": [6, 11],
}


def score(rows, base, timing, observer, plate):
    assert sorted(i for g in GROUPS.values() for i in g) == list(range(24))
    outcome = {(r["index"], r["name"]): r for r in timing}
    for r in base:
        if r["arm"] == "full":
            outcome[r["index"], "live_change" if r["branch"] else "live_keep"] = r
        if r["arm"] == "replay" and r["branch"]:
            outcome[r["index"], "replay"] = r
    assert len(outcome) == 264
    for name, t in plate.items():
        for key in ("native", "new"):
            assert t[key] == outcome[11, name][key]
    assert len(plate) == 9
    choices = observer["grid"]["answers_by_index"]
    table = {}
    names = ALL | {"live_keep", "live_change", "replay"}
    for kind, idx in GROUPS.items():
        stable = [i for i in idx if choices[str(i)][2:] == [1, 1]]
        table[kind] = {
            "indices": idx,
            "language_stable_new": stable,
            "stable_new_ended_old_live": [
                i for i in stable if outcome[i, "live_change"]["native"]
            ],
            "terminal": {
                m: {
                    "new": [i for i in idx if outcome[i, m]["new"]],
                    "old": [i for i in idx if outcome[i, m]["native"]],
                }
                for m in names
            },
        }
    idx = GROUPS["new_object"]
    records = {(r["index"], r["name"]): r for r in rows}
    assert len(records) == len(rows) == 132 and set(records) == {
        (i, k) for i in idx for k in names
    }
    for key, row in records.items():
        ref = outcome[key]
        assert ref["new"] == row["new"] and ref["native"] == row["old"]
        assert row["n"] == 5 * outcome[key[0], "now"]["n"] + 1
        count = row["hand_count"]
        assert 0 <= count <= row["n"]
        if count:
            assert 0 <= row["first_hand_ms"] <= row["last_hand_ms"] < 20 * row["n"]
        else:
            assert row["first_hand_ms"] is row["last_hand_ms"] is None
    audit = {}
    seen = table["new_object"]["stable_new_ended_old_live"]
    for m in sorted(names):
        sample = [records[i, m] for i in idx]
        hit = [r["index"] for r in sample if r["hand_count"] > 0]
        audit[m] = {
            "hit": hit,
            "hits_with_stable_answer_and_old_end": sorted(set(hit) & set(seen)),
            "touching_previous_at_start": [
                r["index"] for r in sample if r["old_first_hand_ms"] == 0
            ],
            "touched_previous": [
                r["index"] for r in sample if r["old_first_hand_ms"] is not None
            ],
            "previous_after_start_no_initial": [
                r["index"]
                for r in sample
                if r["old_first_hand_ms"] is not None and r["old_first_hand_ms"] > 0
            ],
            "still_touching_previous": [
                r["index"] for r in sample if r["old_last_hand_ms"] == 20 * (r["n"] - 1)
            ],
            "already_touching": [r["index"] for r in sample if r["first_hand_ms"] == 0],
            "median_peak_lift_mm": round(median(r["peak_lift_mm"] for r in sample), 3),
            "median_max_displacement_mm": round(
                median(r["max_motion_mm"] for r in sample), 3
            ),
            "max_peak_lift_mm": max(r["peak_lift_mm"] for r in sample),
        }
    gap = {}
    for i in idx:
        starts = [records[i, m]["hand_start_mm"] for m in sorted(names)]
        assert max(starts) - min(starts) < 0.1
        for m in names:
            r = records[i, m]
            assert 0 <= r["hand_min_tick"] <= outcome[i, "now"]["n"]
            assert 0 <= r["hand_min_mm"] <= min(r["hand_start_mm"], r["hand_end_mm"])
    for m, k in {"live_change": "live_keep", **PAIRS}.items():
        d = {
            i: round(records[i, k]["hand_min_mm"] - records[i, m]["hand_min_mm"], 3)
            for i in idx
        }
        gap[m] = {
            "reference": k,
            "closer": [i for i in idx if d[i] > 0],
            "further": [i for i in idx if d[i] < 0],
            "tie": [i for i in idx if d[i] == 0],
            "median_keep_mm": round(
                median(records[i, k]["hand_min_mm"] for i in idx), 3
            ),
            "median_switch_mm": round(
                median(records[i, m]["hand_min_mm"] for i in idx), 3
            ),
            "median_gain_mm": round(median(d.values()), 3),
            "paired_gain_mm": d,
        }
    return {"contacts": audit, "groups": table, "min_hand_distance": gap}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "events": "object_events.json",
        "plate": "plate_checks.json",
        "baseline": "tail_outcomes.jsonl.gz",
        "trials": "reaction_trials.jsonl.gz",
        "observer": "observer_results.json",
        "out": "object_results.json",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    a = p.parse_args()
    result = score(
        json.loads(a.events.read_text()),
        get(a.baseline),
        get(a.trials),
        json.loads(a.observer.read_text()),
        json.loads(a.plate.read_text()),
    )
    dump(a.out, result)
    print("Verified 132 contact records and the 9 plate comparisons")
