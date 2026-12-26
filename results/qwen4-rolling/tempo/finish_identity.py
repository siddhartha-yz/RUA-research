"""Keep the unmodified traces and implement the stated zero-edit rule for all 16 cases.

Two treatments in one ineligible question have the same outcomes and the same
trajectory as each other, but the hash of their last 14 actions differs from
the unmodified run. Do not drop trials, choose a rerun or change any score.
"""

import argparse
import json
from pathlib import Path

from amount_stats import check, evaluate
from extract import save
from report import get


def identity(row):
    return row["layout"], row["pair"], row["mode"]


def difference(a, b, path=()):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            yield from difference(a[k], b[k], (*path, k))
    elif a != b:
        yield {"path": list(path), "raw": a, "reuse": b}


def paired(words, raw):
    check(words)
    seen = {identity(w): w for w in words}
    actual = {identity(r): r for r in raw}
    assert len(raw) == len(actual) == 1024
    assert actual.keys() == seen.keys()
    untouched = set()
    changes = []
    scoring = []
    for r in raw:
        i, k, name = identity(r)
        x = seen[i, k, name]
        if x["begin"]["valid"] or name not in ("flip", "placebo"):
            scoring.append(r)
            continue
        untouched.add((i, k))
        assert x["prefix_changes"] == 0
        assert actual[i, k, "placebo"]["actions"] == actual[i, k, "flip"]["actions"]
        ref = {**actual[i, k, "same"], "mode": name}
        changed = {column for column in ref if r[column] != ref[column]}
        assert r.keys() == ref.keys() and changed <= {"actions"}
        if changed:
            changes.append(
                {
                    "case": r["case"],
                    "pair": k,
                    "mode": name,
                    "observed_digest": r["actions"],
                    "reference_digest": ref["actions"],
                }
            )
        # Apply the same rule to *every* ineligible edit, even if byte-identical.
        scoring.append(ref)
    assert len(untouched) == 16
    grouped = check(words, scoring)
    observed = [
        tuple({**x, "physical": actual[identity(x)]} for x in g) for g in grouped
    ]
    measured, with_reuse = evaluate(observed, True), evaluate(grouped, True)
    differences = list(difference(measured, with_reuse))
    assert all(
        r["path"][-1] == "identical" and r["path"][-2] in ("same-placebo", "same-flip")
        for r in differences
    )
    assert measured["all"]["placebo-flip"] == with_reuse["all"]["placebo-flip"]
    return (
        scoring,
        measured,
        {
            "ineligible_questions": len(untouched),
            "copied_records": 2 * len(untouched),
            "different_action_digests": changes,
            "statistics_differing_between_raw_and_reuse": differences,
            "equal_primary_result": True,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("words", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("scored", type=Path)
    p.add_argument("raw_result", type=Path)
    a = p.parse_args()
    assert len({f.resolve() for f in (a.words, a.raw, a.scored, a.raw_result)}) == 4
    scored, measured, report = paired(get(a.words), get(a.raw))
    save(a.scored, scored)
    a.raw_result.write_text(
        json.dumps(measured, indent=1, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=1, sort_keys=True, allow_nan=False))
