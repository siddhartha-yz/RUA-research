"""Compare measured, ordered completion and restricted completion times.

Group the four counterfactuals by initial layout. The statistical unit is
one starting layout, never a single word or robot step. A missed deadline,
unordered delivery or timeout always costs 26 seconds.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from bag_stats import contrast, correct, summarize, valid
from release_tasks import tasks
from report import get, q


def describe(rows):
    base = summarize(rows, True, False)
    groups = defaultdict(dict)
    for r in rows:
        groups[r["layout"]][r["pair"]] = r
    both_num = [(v[i], v[i + 1]) for v in groups.values() for i in (0, 2) if i in v]
    both_pos = [
        (v[i], v[i + 2])
        for v in groups.values()
        for i in (0, 1)
        if i in v and i + 2 in v
    ]
    base.pop("pairs")
    base.pop("both")
    for field in ("both_choices", "both_monitor"):
        base.pop(field, None)
    for key, pairs in (("payments", both_num), ("order", both_pos)):
        if not pairs:
            continue
        record = {
            "pairs": len(pairs),
            "both": sum(valid(a, True) and valid(b, True) for a, b in pairs),
        }
        if "monitor" in rows[0]:
            record.update(
                decisions=sum(correct(a) and correct(b) for a, b in pairs),
                answers=sum(
                    a["monitor"] == a["code"] and b["monitor"] == b["code"]
                    for a, b in pairs
                ),
            )
        base[key] = record
    if both_pos:
        base.update(
            layouts=len(groups),
            all_four=sum(
                all(valid(x, True) for x in group.values()) for group in groups.values()
            ),
        )
        if "monitor" in rows[0]:
            base["all_four_decisions"] = sum(
                all(map(correct, group.values())) for group in groups.values()
            )
    base.update(
        extra_with_success=sum(x["extra"] and valid(x, True) for x in rows),
        first_pick_s=q(x["moving"] * 0.001 for x in rows if x["moving"] is not None),
        deadlines={
            str(t): sum(x["ms"] <= 1000 * t and valid(x, True) for x in rows)
            for t in (14, 16, 18, 20, 22, 24, 26)
        },
        total_ticks=sum(x["ticks"] for x in rows),
        missed_ticks=sum(x["overruns"] for x in rows),
        worst_late_ms=max(x["excess"] for x in rows),
        motor_ms=q(x["motor"][0] for x in rows if x["motor"]),
        age_ms=q(x["age"][0] for x in rows if x["age"]),
    )
    if "proposed" in rows[0]:
        ready = [r for r in rows if r["released"]]
        wrong = [r for r in ready if r["proposed"] != r["code"][0]]
        held = [r for r in rows if not r["released"]]
        base.update(
            initial_correct=sum(r["proposed"] == r["code"][0] for r in rows),
            early=len(ready),
            early_errors=len(wrong),
            early_errors_corrected=sum(r.get("front") == r["code"][0] for r in wrong),
            early_error_success=sum(valid(r, True) for r in wrong),
            early_loss_after=sum(
                r["proposed"] == r["code"][0]
                and "front" in r
                and r["front"] != r["proposed"]
                for r in ready
            ),
            unneeded_delay=sum(r["proposed"] == r["code"][0] for r in held),
            rejected_errors=sum(r["proposed"] != r["code"][0] for r in held),
            score=q(r["error_score"] for r in rows),
            would_release=sum(r["error_score"] <= 0.10 for r in rows),
            answer_late_s=q(r["decision"] / 1000 for r in rows if "decision" in r),
            answer_produced_s=q(
                r["produced"] / 1000 for r in rows if r["produced"] is not None
            ),
        )
    return base


def report(files, reference, explore=False):
    results = {}
    split = None
    for path in files:
        data = get(path)
        assert split in (None, data["split"])
        split = data["split"]
        for name, rows in data["runs"].items():
            assert name not in results
            results[name] = sorted(rows, key=lambda r: (r["layout"], r["pair"]))
    initial = {}
    seen = set()
    for rows in results.values():
        keys = {(r["layout"], r["pair"]): r["code"] for r in rows}
        expected = {(q["layout"], q["pair"]): q["code"] for q in tasks(split)}
        if not explore:
            assert keys == expected
        assert len(keys) == len(rows)
        for r in rows:
            start = r["layout"]
            assert keys[(start, r["pair"])] == expected[(start, r["pair"])]
            ids = (r["state"], r["reset"], r["image"])
            assert initial.setdefault(start, ids) == ids
        seen.add(tuple(sorted(keys)))
    assert len(seen) == 1 and len(next(iter(seen))) == 4 * len(initial)
    answer = {"split": split, "reference": reference}
    for title, idx in (("all", None), ("given_first", 0), ("compute_first", 1)):
        groups = {
            name: [r for r in rows if idx is None or r["pair"] // 2 == idx]
            for name, rows in results.items()
        }
        stats = {name: describe(rows) for name, rows in groups.items()}
        effects = {}
        if reference:
            selected = groups[reference]
            for name, rows in groups.items():
                if name == reference:
                    continue
                effects[name] = contrast(selected, rows, True)
        answer[title] = {"methods": stats, "contrast": effects}
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--reference")
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            report(a.files, a.reference, a.partial),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )
