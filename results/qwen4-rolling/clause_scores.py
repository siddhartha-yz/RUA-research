"""Recompute the answers, action outcomes and paired checks on the elliptical table request."""

import argparse
import gzip
import json
import math
from pathlib import Path

from clause import BOTH, CASES, EDITS


def overlap(plan, data):
    from butter_overlap import load
    from clause import subset, variants
    from selection import split

    rows = subset(plan, data)
    changes = []
    for f in sorted(data.glob("train-*/observations/inputs.json")):
        for r in json.loads(f.read_text()):
            if split(*load(data, f.parents[1].name, r)[0]) == "train":
                changes.append(r["new"])
    assert len(changes) == 453
    out = {"pairs": len(changes)}
    for k in ("now", *EDITS):
        values = {
            changes.count(b or a)
            for row in rows.values()
            for a, b in [variants(row)[k]]
        }
        assert len(values) == 1
        out[k] = values.pop()
    return out


def score(answers, events, observer, base):
    rows = {(r["index"], r["name"]): r for r in answers}
    actions = {(r["index"], r["name"]): r for r in events}
    expected = {(i, k) for i in CASES for k in BOTH}
    assert set(rows) == expected | {(i, "other_initial") for i in (8, 9)}
    assert len(rows) == len(answers) == 20 and len(actions) == len(events) == 18
    assert set(actions) == expected
    old = {(r["index"], r["name"]): r for r in base}
    grid = observer["grid"]["answers_by_index"]
    for (i, k), rec in rows.items():
        for col in ("grid", "latest"):
            assert len(rec[col]) == 2 and set(rec[col]) <= {-1, 0, 1}
        assert math.isfinite(rec["table_minus_old_noun"])
        if k == "other_initial":
            continue
        trial = actions[i, k]
        assert trial["positions"] == rec["positions"]
        assert trial["new"] == all(trial["criteria"].values())
        assert trial["n"] == old[i, "keep"]["n"]
        if k not in EDITS:
            assert rec["grid"] == (
                grid[str(i)][:2] if k == "keep" else grid[str(i)][2:]
            )
            for x in (
                "native",
                "new",
                "n",
                "first_open",
                "criteria",
                "drift_mm",
                "elapsed_ms",
            ):
                assert trial[x] == old[i, k][x]
        else:
            assert trial["comparison"]["release"] == 0
        if k != "keep":
            assert trial["second_sentence"] == (None if k == "alone" else 0)
    table = {}
    for k in BOTH:
        q = [rows[i, k] for i in CASES]
        m = [actions[i, k] for i in CASES]
        table[k] = {
            "grid_table": sum(r["grid"] == [1, 1] for r in q),
            "latest_table": sum(r["latest"] == [1, 1] for r in q),
            "noun_table": sum(r["table_minus_old_noun"] > 0 for r in q),
            "table": [r["index"] for r in m if r["new"]],
            "original": [r["index"] for r in m if r["native"]],
            "fingers_touched": [
                r["index"] for r in m if r["contact"]["last_hand_ms"] is not None
            ],
            "bowl_peak_displacement_mm": [r["peak_displacement_mm"] for r in m],
            "both_correct": [
                i
                for i in CASES
                if actions[i, k]["new"]
                and not actions[i, "keep"]["new"]
                and actions[i, "keep"]["native"]
            ],
        }
    new = [r for r in events if r["name"] in EDITS]
    return {
        "order": list(CASES),
        "trials_reused": 6,
        "trials_added": len(new),
        "first_command_changed": sum(r["comparison"]["first_diff"] == 0 for r in new),
        "steps_added": sum(r["n"] for r in new),
        "seconds_added": round(sum(r["elapsed_ms"] for r in new) / 1000, 3),
        "table": table,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        help="Original observer output with one JSON object per line",
    )
    p.add_argument("--answers", type=Path, default=Path("clause_answers.json"))
    p.add_argument("--events", type=Path, default=Path("clause_events.json"))
    p.add_argument("--baseline", type=Path, default=Path("reaction_trials.jsonl.gz"))
    p.add_argument("--observer", type=Path, default=Path("observer_results.json"))
    p.add_argument("--out", type=Path, default=Path("clause_results.json"))
    p.add_argument(
        "--audit",
        type=Path,
        help="Also regenerate phrase frequencies from the original training pool",
    )
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--data", type=Path, default=Path("prepared"))
    a = p.parse_args()
    if a.audit:
        a.audit.write_text(
            json.dumps(overlap(a.plan, a.data), indent=2, sort_keys=True) + "\n"
        )
    if a.source:
        answers = list(map(json.loads, a.source.read_text().splitlines()))
        assert all(
            set(r)
            == {"index", "name", "positions", "grid", "latest", "table_minus_old_noun"}
            for r in answers
        )
        a.answers.write_text(
            json.dumps(answers, sort_keys=True, allow_nan=False, indent=2) + "\n"
        )
    result = score(
        json.loads(a.answers.read_text()),
        json.loads(a.events.read_text()),
        json.loads(a.observer.read_text()),
        list(map(json.loads, gzip.decompress(a.baseline.read_bytes()).splitlines())),
    )
    a.out.write_text(
        json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
    print("Verified 20 language conditions, 12 new trials and 6 references")
