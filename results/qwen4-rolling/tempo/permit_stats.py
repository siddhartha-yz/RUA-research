"""Offline verification and paired inference, with the whole physical layout as unit."""

import argparse
import json
from pathlib import Path

import numpy as np
from contest_stats import item, pairs, score, verify
from pulse_stats import compare, right, site
from report import get, q


def signal(r, name):
    rows = [e for e in r["events"] if e["kind"] == name]
    assert len(rows) <= 1
    return rows[0] if rows else None


def stages(rows):
    n = len(rows)
    data = {
        "n": n,
        "complete": sum(r["ok"] for r in rows),
        "wrong_lift": sum(r["wrong_lift"] for r in rows),
        "grip_command_s": q(
            r["grip_command"] * 0.001 for r in rows if r["grip_command"] is not None
        ),
        "paused": sum(bool(r["door"]) for r in rows),
        "paused_to_end": sum(
            bool(r["door"]) and r["door"][0]["resume"] == r["steps"] for r in rows
        ),
        "hold_s": q((a["resume"] - a["tick"]) * 0.05 for r in rows for a in r["door"]),
        "tentative_moved": sum(r["tentative_moves"] > 0 for r in rows),
        "tentative_closed": sum(r["tentative_closed"] for r in rows),
        "before_text_or_missing": sum(
            r["started"] is not None
            and (r.get("decision") is None or r["started"] < r["decision"])
            for r in rows
        ),
        "complete_no_choice": sum("choice" not in r and r["ok"] for r in rows),
        "other_success": sum(not right(r) and "choice" in r and r["ok"] for r in rows),
        "task_and_lm_s": round(
            float(np.mean([max(r["elapsed"], r["finished"]) for r in rows])) * 0.001, 5
        ),
    }
    for key in ("approach", "grasp", "place", "latent"):
        signals = [(e, r) for r in rows if (e := signal(r, key))]
        active = [(e, r) for e, r in signals if e["active"]]

        def correct(e, r, key=key):
            return e["category"] == (site(r["goal"]) if key == "place" else item(r))

        data[key] = {
            "issued": len(signals),
            "correct": sum(correct(e, r) for e, r in signals),
            "active": len(active),
            "wrong_active": sum(not correct(e, r) for e, r in active),
            "first_view": sum(e["phase"] == 0 for e, r in signals),
            "wrong_first": sum(
                e["phase"] == 0 and not correct(e, r) for e, r in signals
            ),
            "median_s": q(e["time"] * 0.001 for e, r in signals),
            "step": q(e["step"] for e, r in signals),
        }
    a = [(e, r) for r in rows if (e := signal(r, "approach")) and e["active"]]
    z = [r for e, r in a if e["category"] != item(r)]
    b = [
        r
        for r in z
        if (h := signal(r, "grasp")) and h["active"] and h["category"] == item(r)
    ]
    moving = [r for r in z if r["tentative_moves"]]
    places = [r for r in rows if "first_goal" in r]
    data.update(
        wrong_approach=len(z),
        switched_right=len(b),
        switched_success=sum(r["ok"] for r in b),
        moved_wrong=len(moving),
        moved_wrong_success=sum(r["ok"] for r in moving),
        moved_wrong_lift=sum(r["wrong_lift"] for r in moving),
        early_goal=len(places),
        early_goal_right=sum(r["goal"] == r["first_goal"] for r in places),
        early_goal_success=sum(r["ok"] for r in places),
        grip_before_answer=sum(
            r["grip_command"] is not None
            and ("decision" not in r or r["grip_command"] < r["decision"])
            for r in rows
        ),
        first_same_as_final=sum(
            "choice" in r and r["first_goal"] == r["choice"] for r in places
        ),
    )
    return data


def group(rows, kind):
    return [
        r
        for r in rows
        if kind == "all"
        or r["family"] == kind
        or ("future" if r["pair"] >= 4 else "current") == kind
    ]


def describe(rows):
    verify(rows)
    res = {"all": score(rows), "pairs": pairs(rows)}
    for family in sorted({r["family"] for r in rows}):
        res[family] = score(group(rows, family))
    if "events" in rows[0]:
        res["authorization"] = {
            k: stages(group(rows, k)) for k in ("all", "current", "future")
        }
    return res


def report(runs, contr):
    results = {k: describe(v) for k, v in runs.items()}
    for k in contr:
        a, b = k.split(":")
        assert a != b and k not in results
        results[k] = {
            z: compare(group(runs[a], z), group(runs[b], z))
            for z in ("all", "current", "future")
        }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--compare", nargs="*", default=[])
    a = p.parse_args()
    runs = {}
    for file in a.files:
        obj = get(file)
        assert not set(obj) & set(runs)
        runs.update(obj)
    print(
        json.dumps(report(runs, a.compare), indent=1, sort_keys=True, allow_nan=False)
    )
