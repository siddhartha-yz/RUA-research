"""When can one tell three different replacement instructions apart by their actions?"""

import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        name: round(float(q), 7)
        for name, q in zip(
            ["min", "p05", "p50", "p95", "max"],
            np.quantile(x, [0, 0.05, 0.5, 0.95, 1]),
            strict=True,
        )
    }


def count(data):
    cases = []
    for i in range(24):
        p = data / f"train-{i:05d}"
        for row, lab in zip(
            json.loads((p / "inputs.json").read_text()),
            json.loads((p / "labels.json").read_text()),
            strict=True,
        ):
            assert row["id"] == lab["id"]
            if lab["kind"] == "multibranch_switch":
                assert len(lab["within"]) == 3 and len(row["new"]) == 4
                cases.append((row, lab))
    assert len(cases) == 126
    rows = []
    earliest = []
    latest = []
    mses = []
    trans = 0
    all_equal = collections.Counter()
    after_det = []
    all_different = collections.Counter()
    for row, lab in cases:
        trans += len({tuple(z) for z in row["new"][1:]}) == 3
        c = lab["within"]
        rows += c
        first = [x["first"] for x in c if x["first"] is not None]
        if first:
            earliest.append(min(first))
            # Start timing after the latest of the three different spoken updates.
            after_det.append(
                (lab["tick"] + min(first)) / 10 - max(lab["determinations"]) / 24000
            )
        if len(first) == 3:
            latest.append(max(first))
        for h in (1, 10, 20, 30, 40, 50, 60):
            if all(x["common_length"] >= h for x in c):
                all_equal[str(h)] += all(
                    x["first"] is None or x["first"] >= h for x in c
                )
                all_different[str(h)] += all(
                    x["first"] is not None and x["first"] < h for x in c
                )
        a = np.asarray(lab["actions"])[1:]
        assert np.allclose(
            [np.mean((u - v) ** 2) for u, v in itertools.combinations(a, 2)],
            [x["mse10"] for x in c],
            atol=1e-7,
        )
        mses.append(((a - a.mean(axis=0)) ** 2).mean())
    return {
        "families": len(cases),
        "families_with_three_distinct_transcripts": trans,
        "pairwise_comparisons_between_replacement_branches": len(rows),
        "reference_included": False,
        "no_action_difference_by_shorter_end": sum(x["first"] is None for x in rows),
        "all_three_equal_for_first_h": all_equal,
        "all_three_separable_within_first_h": all_different,
        "all_three_observed_h": {
            str(h): sum(
                all(x["common_length"] >= h for x in lab["within"]) for _, lab in cases
            )
            for h in (1, 10, 20, 30, 40, 50, 60)
        },
        "first_different_action_by_pair_ticks_from_fork": stats(
            [x["first"] for x in rows if x["first"] is not None]
        ),
        "first_different_executed_by_pair_ticks_from_fork": stats(
            [x["executed"] for x in rows if x["executed"] is not None]
        ),
        "different_label_and_execution_onset_count": sum(
            x["first"] != x["executed"] for x in rows
        ),
        "pairwise_nonzero_mse10": sum(x["mse10"] > 0 for x in rows),
        "three_branch_mse10_floor": float(np.mean(mses)),
        "families_with_any_difference": len(earliest),
        "first_separation_ticks_after_fork_per_family": stats(earliest),
        "first_separation_s_after_last_determination_per_family": stats(after_det),
        "families_fully_separated": len(latest),
        "all_separated_ticks_after_fork_per_family": stats(latest),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    print(json.dumps(count(ap.parse_args().data), indent=2, sort_keys=True))
