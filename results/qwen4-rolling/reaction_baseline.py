"""Describe the earlier 96 wall-clock trials without sharing any raw action or text."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from selection import split
from tail_online import read


def outcomes(path):
    data = read(path)
    return {
        (r["index"], r["arm"], r["branch"]): r
        for r in data
        if r["arm"] in ("early", "full")
    }


def first_clock(x):
    assert x["compute"][0]["version"] == -1
    return next(
        (j, c["version"])
        for j, c in enumerate(x["compute"])
        if not x["steps"][j]["missed"] and c["version"] >= 0
    )


def private_rows(plan, prepared, live):
    labels = {}
    for f in sorted(prepared.glob("train-*/observations/inputs.json")):
        for row in json.loads(f.read_text()):
            key = row["id"]
            with np.load(
                f.parents[1] / "targets" / (key + ".npz"), allow_pickle=False
            ) as z:
                task, demo = str(z["task"]), int(z["demo"])
                old, k = int(z["btick"]), int(z["ktick"])
            labels[key] = (
                split(task, demo),
                task,
                demo,
                row["initial"],
                row["new"],
                old,
                k,
            )
    train = [v for v in labels.values() if v[0] == "train"]
    assert len(train) == 453
    raw = {
        (r["index"], r["arm"], r["branch"]): r
        for r in map(json.loads, live.read_text().splitlines())
    }
    assert len(raw) == 96
    rows = []
    for i, it in enumerate(json.loads(plan.read_text())):
        fold, task, demo, text, new, b, k = labels[it["key"]]
        assert fold in ("test", "novel") and all(x[1:3] != (task, demo) for x in train)
        data = {
            "index": i,
            "same_update_train": sum(x[4] == new for x in train),
            "both_train": sum(x[3] == text and x[4] == new for x in train),
            "prior_tick": b,
            "fork_tick": k,
            "fold": fold,
        }
        for arm in ("early", "full"):
            a, c = (raw[i, arm, j] for j in (0, 1))
            for h in (a, c):
                for j, m in enumerate(h["compute"]):
                    if m["version"] < 0:
                        assert m["age_ms"] == (k - b + j) * 100
            d, e = ([u["action"] for u in h["steps"]] for h in (a, c))
            assert d[0] == e[0]
            data[arm] = {
                "first_command_diff": next(
                    (j for j in range(len(d)) if d[j] != e[j]), None
                ),
                "first_grip_sign_diff": next(
                    (j for j in range(len(d)) if (d[j][6] > 0) != (e[j][6] > 0)), None
                ),
            }
        rows.append(data)
    return {
        "indices": rows,
        "train_updates_with_floor": sum(
            bool(re.search(r"\bfloor\b", v[4].lower())) for v in train
        ),
    }


def stats(data, clocks, goals):
    c = {(x["index"], x["arm"], x["branch"]): x for x in read(clocks)}
    g = outcomes(goals)
    assert len(g) == len(c) == 96 and {x["index"] for x in data["indices"]} == set(
        range(24)
    )
    ages = []
    before = []
    report = {}
    for x in data["indices"]:
        for arm in ("early", "full"):
            for branch in [0, 1]:
                r = c[x["index"], arm, branch]
                j0 = first_clock(r)[0]
                frame = {f["frame"]: f for f in r["frames"]}
                for j, (cmd, step) in enumerate(
                    zip(r["compute"], r["steps"], strict=True)
                ):
                    if step["missed"]:
                        continue
                    if cmd["version"] < 0:
                        assert j < j0
                        before.append(100 * (x["fork_tick"] - x["prior_tick"] + j))
                    else:
                        ages.append(step["applied"] - frame[cmd["version"]]["capture"])
    assert (
        len(ages)
        + len(before)
        + sum(y["missed"] for x in c.values() for y in x["steps"])
        == 10040
    )
    report["timing"] = {
        "n_before_update": len(before),
        "before_range": [min(before), max(before)],
        "n_after_update": len(ages),
        "after_age_median_p95_max": np.round(
            np.percentile(ages, [50, 95, 100]), 3
        ).tolist(),
    }
    for arm in ("early", "full"):
        table = []
        for x in data["indices"]:
            i = x["index"]
            a, b = (c[i, arm, j] for j in [0, 1])
            ka, kb = first_clock(a), first_clock(b)
            left, right = (g[i, arm, j] for j in [0, 1])
            equal_0 = ka == kb == (1, 0)
            table.append(
                {
                    "old": right["native"],
                    "new": right["new"],
                    "pair": left["native"] and right["new"] and not left["new"],
                    "one_tick": kb[0] == 1,
                    "same_first": equal_0,
                    "diff_first": x[arm]["first_command_diff"] == 1,
                    "same_grip": x[arm]["first_grip_sign_diff"] is None,
                    "new_words": not x["same_update_train"],
                }
            )
        report[arm] = {}
        for key, subset in [
            ("all", table),
            ("reached_old", [r for r in table if r["old"]]),
            ("both_read_frame0_at_100ms", [r for r in table if r["same_first"]]),
            ("literal_seen", [r for r in table if not r["new_words"]]),
            ("literal_unseen", [r for r in table if r["new_words"]]),
        ]:
            report[arm][key] = {
                "n": len(subset),
                **{k: sum(v[k] for v in subset) for k in table[0]},
            }
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "plan": "plan.json",
        "data": "prepared",
        "clocks": "tail_clocks.jsonl.gz",
        "goals": "tail_outcomes.jsonl.gz",
        "rows": "reaction_start.json",
        "out": "reaction_baseline.json",
    }.items():
        ap.add_argument("--" + k, type=Path, default=Path(v))
    ap.add_argument("--live", type=Path)
    a = ap.parse_args()
    if a.live:
        a.rows.write_text(
            json.dumps(private_rows(a.plan, a.data, a.live), indent=2, allow_nan=False)
            + "\n"
        )
    result = stats(json.loads(a.rows.read_text()), a.clocks, a.goals)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Verified", len(result), "groups")
