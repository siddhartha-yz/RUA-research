"""Decompose failures and check whether a decision intervention changes a held-out action.

Reports in this script are secondary diagnostics. The deadline, paired trials and
comparisons are defined in protocol.md and selection.md.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from counter import summarize, validate
from report import get, key, q


def targets(v):
    caught = [r for r in v if r.get("choice_live") and r.get("choice") == r["goal"]]
    failures = [r for r in caught if not r["ok"]]
    breakdown = {
        "no_lift": sum(r["lift_tick"] < 0 for r in failures),
        "lift_no_predicate": sum(
            r["lift_tick"] >= 0 and r["first"] < 0 for r in failures
        ),
        "native_only": sum(r["first"] >= 0 for r in failures),
    }
    assert sum(breakdown.values()) == len(failures)
    out = dict(
        n=len(v),
        ok=sum(r["ok"] for r in v),
        arrived=sum(bool(r.get("choice_live")) for r in v),
        correct=len(caught),
        correct_not_done=len(failures),
        **breakdown,
    )
    out["both"] = sum(
        n == 2 for n in Counter((r["family"], r["case"]) for r in caught).values()
    )
    out["before_decision"] = sum(
        r.get("choice_live") and (r["motion_ms"] or 1e9) < r["answer_ms"]
        for r in v
        if r.get("choice_live")
    )
    out["first_before"] = sum(
        r.get("choice_live", False) and 0 < r["lift_tick"] <= r["answer_tick"]
        for r in v
    )
    out["pick_wrong"] = sum("pick" in r and r["pick"] != int(r["goal"] >= 3) for r in v)
    out["t_first_ms"] = q(r.get("first_word_ms") for r in v)
    out["t_answer_ms"] = q(r.get("accepted_ms") for r in v if r.get("choice_live"))
    return out


def behavior(rs):
    ok = [r for r in rs if r["ok"]]
    for r in rs:
        assert r["replay"]
    out = {
        "n": len(rs),
        "passed": len(ok),
        "until_end": sum(r.get("held", 0) == 50 for r in ok),
        "still_final": sum(r.get("after", 0) == 1 for r in ok),
        "over_cm": sum(r.get("drift", 0) > 10 for r in ok),
    }
    if ok and "postcheck" in ok[0]:
        u = [r["postcheck"] for r in ok]
        assert all(a["final"] == (len(a["reasons"]) == 0) for a in u)
        out.update(
            late_causes=Counter("+".join(x["reasons"]) or "ok" for x in u),
            open=sum(x["released_command"] for x in u),
            native_still=sum(x["last_site"] for x in u),
        )
    out["count_by_goal"] = [sum(r["goal"] == g for r in ok) for g in range(5)]
    out["motion_start"] = q(r["motion_ms"] for r in rs)
    out["action_age_ms"] = [
        q(r["frame_to_issue"][i] for r in rs if r["frame_to_issue"]) for i in range(3)
    ]
    if "base" in rs[0]:
        out["decision"] = targets(rs)
        out["bowl"] = targets([r for r in rs if r["goal"] < 3])
        out["bottle"] = targets([r for r in rs if r["goal"] >= 3])
    return out


def counterfactual(rows, interventions):
    validate(interventions)
    book = {key(x): x for x in rows}
    refs = [v for v in interventions if v["method"] == "identical"]
    assert len(refs) == len(rows)
    assert len(book) == len(rows)
    for v in refs:
        x = book[key(v)]
        assert v["steps"] == x["steps"] and v["request"] == x["goal"]
        assert v["choice"] == (x["choice"] if x.get("choice_live") else -1)
        assert v["changed"] == -1
    out = summarize(interventions)
    for k, s in out.items():
        selected = [v for v in interventions if v["method"] == k]
        del s["steps_on_success"]
        s["pixel_repeat_differences"] = sum(
            len(v.get("image_differences", [])) for v in selected
        )
        if k != "flip":
            continue
        s["ready"] = sum(r.get("choice_live", False) for r in rows)
        s["same_choice"] = sum(v["donor"] == v["choice"] for v in selected)
        s["changed_if_different"] = sum(
            v["changed"] >= 0 and v["donor"] != v["choice"] for v in selected
        )
        s["changed_if_same"] = sum(
            v["changed"] >= 0 and v["donor"] == v["choice"] for v in selected
        )
        s["full_prefix"] = sum(v["same_steps"] == v["arrival"] for v in selected)
        s["matched_if_correct"] = sum(
            book[key(v)]["ok"]
            and v["request"] == v["choice"]
            and v["donor"] == v["assigned"]
            for v in selected
        )
        s["paired"] = sum(
            n == 2
            for n in Counter(
                (r["family"], r["case"]) for r in selected if r["other"]
            ).values()
        )
        s["first_change_ticks"] = Counter(
            v["changed"] - v["arrival"] for v in selected if v["changed"] >= 0
        )
    return out


def totals(data, interventions, main):
    by = defaultdict(list)
    for folder, rows in data["runs"].items():
        for r in rows:
            if "at" in r:
                continue
            by[folder + "/" + r["kind"]].append(r)
    stats = {k: behavior(rs) for k, rs in by.items()}
    if interventions is not None:
        stats["counterfactual"] = counterfactual(by[main], interventions)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--swap", type=Path)
    p.add_argument("--main", default="holdq/parallel")
    a = p.parse_args()
    print(
        json.dumps(
            totals(get(a.source), get(a.swap) if a.swap else None, a.main),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
