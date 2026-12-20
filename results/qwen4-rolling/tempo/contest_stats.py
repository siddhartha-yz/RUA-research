"""Crossover by physical layout. Accounts for the deadline, first offer and actual use."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pulse_stats import compare, indexed, paid, right, verbal
from report import get, q


def item(r):
    return int(r["goal"] >= 3)


def verify(rows):
    groups = indexed(rows)
    for block in groups.values():
        assert set(block) == set(range(8))
        for key in ("family", "case", "tint", "init", "reset", "image", "base", "mode"):
            assert len({x[key] for x in block.values()}) == 1
        assert all(x["windows"] == block[0]["windows"] for x in block.values())
        if "views" in block[0]:
            assert len({x["views"][0] for x in block.values()}) == 1
        assert len({x["question"] for x in block.values()}) == 4
        for k, r in block.items():
            assert block[k ^ 1]["question"] == r["question"] != block[k ^ 2]["question"]
            assert (
                r["goal"] != block[k ^ 1]["goal"] and r["goal"] != block[k ^ 2]["goal"]
            )
            assert (item(block[k ^ 1]) != item(r)) == (k >= 4)
            assert (item(block[k ^ 2]) != item(r)) == (k < 4)
        assert sorted(Counter(x["goal"] for x in block.values()).values()) == [2] * 4
    assert len({g[0]["init"] for g in groups.values()}) == len(groups)


def score(rows):
    blocks = indexed(rows)
    good = [r for r in rows if r["ok"]]
    out = {
        "n": len(rows),
        "layouts": len(blocks),
        "complete": len(good),
        "perfect": sum(
            all(z["ok"] for z in block.values()) for block in blocks.values()
        ),
        "held": sum(r["held"] == 50 for r in good),
        "ever": sum(r["first"] > 0 for r in rows),
        "missed_ticks": sum(r["late"] for r in rows),
        "ticks": sum(r["steps"] for r in rows),
        "worst_ms": max(r["worst"] for r in rows),
        "wrong_lift": sum(r["wrong_lift"] for r in rows),
        "wrong_stable": sum(bool(r["wrong"]) for r in rows),
        "by8": sum(r["elapsed"] <= 8000 for r in good),
        "by10": sum(r["elapsed"] <= 10000 for r in good),
        "cost_s": round(sum(map(paid, rows)) / len(rows), 5),
        "median_s": q(r["elapsed"] / 1000 for r in good),
        "first_motion_s": q(
            r["movement"] / 1000 for r in rows if r["movement"] is not None
        ),
        "idle_ticks": q(r["idle"] for r in rows),
        "motor_ms": q(r["motor"][0] for r in rows if r["motor"]),
        "age_ms": q(r["age"][0] for r in rows if r["age"]),
        "pre_camera": sum(r["acted_early"] for r in rows),
        "pre_lift": sum(r["raised_early"] for r in rows),
    }
    if "monitor" not in rows[0]:
        return out
    picks = [r for r in rows if r.get("pick_active")]
    used = [r for r in rows if r.get("started") is not None]
    before = [r for r in picks if not r["pick_phase"]]
    proposed = [r for r in rows if "proposal" in r]
    out.update(
        decisions=sum(map(right, rows)),
        monitor=sum(map(verbal, rows)),
        correct_item=sum(
            "choice" in r and int(r["choice"] >= 3) == item(r) for r in rows
        ),
        perfect_decisions=sum(
            all(map(right, block.values())) for block in blocks.values()
        ),
        no_choice=sum("choice" not in r for r in rows),
        text_after_deadline=sum(r["finished"] > 12000 for r in rows),
        total_worker_s=q(max(r["elapsed"], r["finished"]) / 1000 for r in rows),
        right_failed=sum(right(r) and not r["ok"] for r in rows),
        word_only=sum(verbal(r) and not right(r) for r in rows),
        action_only=sum(right(r) and not verbal(r) for r in rows),
        pickup=len(picks),
        pre_sent=len(before),
        pre_wrong=sum(r["pick"] != item(r) for r in before),
        wrong_pickup=sum(r["pick"] != item(r) for r in picks),
        first_wrong_but_success=sum(r["pick"] != item(r) and r["ok"] for r in picks),
        actual_used=len(used),
        used_wrong=sum(r["pick"] != item(r) for r in used),
        moved_before=sum(r["moved_before"] for r in rows),
        moved_success=sum(r["moved_before"] and r["ok"] for r in rows),
        proposed=len(proposed),
        proposed_wrong=sum(r["proposal"] != item(r) for r in proposed),
        earliest_s=q(r["pick_ms"] / 1000 for r in picks),
        start_s=q(r["started"] / 1000 for r in used),
        lead_s=q(
            (r["decision"] - r["started"]) / 1000
            for r in used
            if r.get("decision") is not None
        ),
        answer_s=q(r["decision"] / 1000 for r in rows if r.get("decision") is not None),
        commit_s=q(r["issued"] / 1000 for r in rows if r.get("issued") is not None),
        prefix_tokens=q(r["prefix_tokens"] for r in rows),
        all_tokens=q(r["total_tokens"] for r in rows),
        updated_ms=q(r["late_after_samples"] for r in rows),
        decision_lag_ms=q(
            r["issued"] - r["decision"] for r in rows if r.get("issued") is not None
        ),
        fallback=sum(r["fallback"] for r in rows),
        streamed=sum(r["streamed"] for r in rows),
        interrupt_ms=q(
            r["turns"][0]["ack"] - r["delivery"][0]
            for r in rows
            if r["turns"][0]["ack"] is not None
        ),
    )
    return out


def pairs(rows):
    groups = indexed(rows)
    out = {}
    for label, bit in (
        ("flash", 1),
        ("comparison", 2),
        ("swap_changed", 4),
        ("swap_fixed", 4),
    ):
        matches = [
            (s, g[k ^ bit])
            for g in groups.values()
            for k, s in g.items()
            if not k & bit
            and (
                bit != 4 or (s["goal"] == g[k ^ bit]["goal"]) == (label == "swap_fixed")
            )
        ]
        v = {
            "n": len(matches),
            "both": sum(a["ok"] and b["ok"] for a, b in matches),
            "same_prefix": sum(a["hands"] == b["hands"] for a, b in matches),
        }
        if "monitor" in rows[0]:
            v.update(
                choices=sum(right(a) and right(b) for a, b in matches),
                monitor=sum(verbal(a) and verbal(b) for a, b in matches),
                valid=sum("choice" in a and "choice" in b for a, b in matches),
                changed=sum(
                    "choice" in a and "choice" in b and a["choice"] != b["choice"]
                    for a, b in matches
                ),
            )
        out[label] = v
    return out


def report(runs, main):
    results = {}
    slices = {
        "all": lambda r: True,
        "text_pick": lambda r: r["pair"] < 4,
        "image_pick": lambda r: r["pair"] >= 4,
        "fee": lambda r: r["family"] == "fee",
        "race": lambda r: r["family"] == "race",
        "bowl": lambda r: not item(r),
        "bottle": lambda r: item(r),
    }
    for label, rows in runs.items():
        verify(rows)
        results[label] = {"pairs": pairs(rows)}
        for key, sub in slices.items():
            block = list(filter(sub, rows))
            if block:
                results[label][key] = score(block)
    for label in main:
        base = runs[label]
        for key, others in runs.items():
            if key == label:
                continue
            results[label].setdefault("comparison", {})[key] = {}
            for cut in ("all", "text_pick", "image_pick"):
                f = slices[cut]
                v = compare(list(filter(f, base)), list(filter(f, others)))
                results[label]["comparison"][key][cut] = v
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--compare", nargs="*", default=[])
    a = p.parse_args()
    runs = {}
    for path in a.files:
        more = get(path)
        assert not set(more) & set(runs)
        runs.update(more)
    print(
        json.dumps(report(runs, a.compare), sort_keys=True, indent=1, allow_nan=False)
    )
