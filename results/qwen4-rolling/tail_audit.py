"""Count unique valid commands, window starts, phase tags and sign transitions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from selection import split


def summarize(pairs, branch):
    rows = [p[branch] for p in pairs]
    lengths = np.array([r["n"] for r in rows])
    n = int(lengths.sum())
    phase = Counter()
    for r in rows:
        phase.update(r["phase"])
    out = {
        "branches": len(rows),
        "length_ticks_min_median_max": np.percentile(lengths, [0, 50, 100]).tolist(),
        "ticks": n,
        "old_unique": 19 * len(rows),
        "extra_ticks": n - 19 * len(rows),
        "old_starts": 10 * len(rows),
        "new_starts": n - 9 * len(rows),
        "expected_first_ten_fraction_full": float(np.mean(10 / (lengths - 9))),
        "explicit_hold_ticks": phase["hold"],
        "old_goal_positive": sum(x["old_goal_score"] for x in rows),
    }
    for name, l, u in [("old", 0, 19), ("extra", 19, int(max(lengths)))]:
        out[name + "_gripper_flip_trajectories"] = sum(
            any(l <= t < u for t in r["grip_flips"]) for r in rows
        )
        out[name + "_gripper_flip_ticks"] = sum(
            sum(l <= t < u for t in r["grip_flips"]) for r in rows
        )
    out["first_flip_after_old_window"] = sum(
        bool(r["grip_flips"]) and r["grip_flips"][0] >= 19 for r in rows
    )
    return out


def audit(pack):
    folders = sorted(pack.glob("train-*/complete.json"))
    assert len(folders) == 24
    pairs = {}
    for path in folders:
        for r in json.loads(path.read_text()):
            b = r["branch"]
            row = pairs.setdefault(r["key"], [None, None])
            assert row[b] is None
            row[b] = r | {"folder": path.parent}
    assert len(pairs) == 759
    results = {}
    splits = {}
    for name, count in [("train", 453), ("dev", 58), ("test", 130), ("novel", 118)]:
        selected = [r for r in pairs.values() if r[0]["split"] == name]
        assert len(selected) == count
        starts = 0
        groups = set()
        flips_differ = 0
        for pair in selected:
            assert pair[1]["split"] == name
            assert pair[0]["n"] == pair[1]["n"]
            assert [p["predicate"] for p in pair[0]["goal"]] == [
                p["predicate"] for p in pair[1]["goal"]
            ]
            first = []
            for b, x in enumerate(pair):
                assert x["n"] == x["valid"] and x["extra_before10"] == 0
                with np.load(
                    x["folder"] / "rollouts" / (x["stem"] + ".npz"), allow_pickle=False
                ) as z:
                    assert np.array_equal(z["ticks"], np.arange(0, x["n"], 10))
                    assert z["mask"].all() and len(z["a"]) == x["n"]
                    group = str(z["task"]), int(z["demo"])
                    assert split(*group) == name
                    groups.add(group)
                    first.append(z["a"][0])
                    executed = z["past"][1:, 6]
                    flips_differ += int(
                        np.sum(np.sign(executed) != np.sign(z["a"][:, 6]))
                    )
            starts += int(not np.array_equal(*first))
        splits[name] = groups
        results[name] = {
            "pairs": len(selected),
            "distinct_task_demo": len(groups),
            "first_commands_differ": starts,
            "unchanged_old_predicates": len(selected),
            "expert_executed_sign_mismatch_ticks": flips_differ,
            "keep": summarize(selected, 0),
            "switch": summarize(selected, 1),
        }
    assert len(set.union(*splits.values())) == sum(map(len, splits.values()))
    return {
        "pairs": len(pairs),
        "new_frame_pairs": sum(r["frames"] - 1 for p in pairs.values() for r in p),
        "splits": results,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, default=Path("pack"))
    ap.add_argument("--out", type=Path, default=Path("tail_audit.json"))
    args = ap.parse_args()
    args.out.write_text(json.dumps(audit(args.pack), indent=2, allow_nan=False) + "\n")
