"""Matched comparisons on all starts. No conditioning on whether the model reasoned correctly."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from bag_records import experiments
from bag_tasks import OMIT
from report import get, q

CLEAN = {"02", "20", "16", "61", "25", "52", "46", "64"}


def valid(r, strict):
    return bool(r["ok"] and (r["order"] or not strict))


def cost(r, strict):
    return r["ms"] * 0.001 if valid(r, strict) else 26.0


def correct(r):
    return r.get("front", "") + r.get("second", "") == r["code"]


def summarize(rows, strict, detail=True):
    success = [v for v in rows if valid(v, strict)]
    hits = [v for v in rows if v["in"]]
    pairs = defaultdict(list)
    for v in rows:
        pairs[v["layout"]].append(v)
    both = [g for g in pairs.values() if len(g) == 2]
    summary = {
        "n": len(rows),
        "complete": len(success),
        "stable_in_time": sum(v["ok"] for v in rows),
        "first_joint": len(hits),
        "first_joint_s": q(v["in_ms"] * 0.001 for v in hits),
        "first_joint_by26": sum(v["in_ms"] <= 26000 for v in hits),
        "median_s": q(v["ms"] * 0.001 for v in success),
        "charged_s": round(sum(cost(v, strict) for v in rows) / len(rows), 4),
        "still_50": sum(v["still"] == 50 for v in success),
        "order_violation": sum(v["ok"] and not v["order"] for v in rows),
        "extra_pick": sum(v["extra"] for v in rows),
        "extra_insert": sum(v["wrong"] for v in rows),
        "clean": sum(not v["extra"] and not v["wrong"] for v in success),
        "pairs": len(both),
        "both": sum(all(valid(v, strict) for v in pair) for pair in both),
    }
    if "monitor" in rows[0]:
        summary.update(
            choice1=sum(v.get("front") == v["code"][0] for v in rows),
            choice2=sum(v.get("second") == v["code"][1] for v in rows),
            choices=sum(map(correct, rows)),
            monitor=sum(v["monitor"] == v["code"] for v in rows),
            both_choices=sum(all(map(correct, pair)) for pair in both),
            both_monitor=sum(
                all(v["monitor"] == v["code"] for v in pair) for pair in both
            ),
            acted_early=sum(
                v.get("moving") is not None
                and v.get("second") is not None
                and v["moving"] < v["decision"]
                for v in rows
            ),
            moved_before_answer_produced=sum(
                v["moving"] is not None
                and v.get("answer", -1) > 0
                and v["produced"] is not None
                and v["moving"] < v["produced"]
                and v["thought"] > 0
                for v in rows
            ),
            missed=sum("second" not in v for v in rows),
            right_and_done=sum(map(correct, success)),
            right_and_fail=sum(correct(v) and not valid(v, strict) for v in rows),
            answer_s=q(v["decision"] * 0.001 for v in rows if "decision" in v),
            thought=q(v["thought"] for v in rows if v["thought"] >= 0),
            prompt=q(v["tokens_in"] for v in rows),
            ttft_ms=q(v["prefill_ms"] for v in rows),
        )
    if detail:
        summary.update(
            by_code={
                k: summarize([v for v in rows if v["code"] == k], strict, False)
                for k in sorted({r["code"] for r in rows})
            },
            overrun_steps=sum(v["overruns"] for v in rows),
            all_steps=sum(v["ticks"] for v in rows),
            max_late_ms=max(v["excess"] for v in rows),
            motor_ms=q(v["motor"][0] for v in rows if v["motor"]),
            frame_age_ms=q(v["age"][0] for v in rows if v["age"]),
            start_s=q(v["moving"] * 0.001 for v in rows if v["moving"] is not None),
            calls=q(v["n_cmds"] for v in rows),
            idle=q(v["idle"] for v in rows),
            deadlines={
                str(k): sum(v["ms"] <= k * 1000 for v in success)
                for k in [12, 14, 16, 18, 20, 24, 26]
            },
        )
    if "progress" in rows[0] and detail:
        opened = [x for x in rows if "release" in x]
        summary.update(
            release_observed=len(opened),
            prior_two=sum(x["prior_two"] for x in opened),
            fell_below_half=sum(x["weight_last"] < 0.50 for x in opened),
            fell_below_five=sum(x["weight_last"] < 0.05 for x in opened),
            fell_and_passed=sum(
                x["weight_last"] < 0.05 and valid(x, strict) for x in opened
            ),
            attention_changed=sum(x.get("bound_calls", 0) > 0 for x in rows),
        )
        if any("raw_last" in x for x in opened):
            summary["raw_below_five"] = sum(x["raw_last"] < 0.05 for x in opened)
    return summary


def ci(arr):
    a = np.asarray(arr)
    a = a[np.isfinite(a)]
    return np.round(np.quantile(a, [0.025, 0.975]), 4).tolist() if len(a) else None


def contrast(a, b, strict):
    groups = defaultdict(list)
    for i, (v, w) in enumerate(zip(a, b, strict=True)):
        assert (v["layout"], v["code"], v["pair"]) == (
            w["layout"],
            w["code"],
            w["pair"],
        )
        groups[v["layout"]].append(i)
    ok = np.array([[int(valid(v, strict)) for v in g] for g in (a, b)])
    delta = ok[0] - ok[1]
    paid = np.array(
        [cost(v, strict) - cost(w, strict) for v, w in zip(a, b, strict=True)]
    )
    ratio = np.array(
        [
            v["ms"] / w["ms"] if valid(v, strict) and valid(w, strict) else np.nan
            for v, w in zip(a, b, strict=True)
        ]
    )
    overlap = int(np.isfinite(ratio).sum())
    assert len({len(g) for g in groups.values()}) == 1
    groups = np.asarray(list(groups.values()))
    idx = groups[
        np.random.default_rng(82913).integers(len(groups), size=(10000, len(groups)))
    ].reshape(10000, -1)
    valid_ratios = ratio[idx]
    nonempty = np.isfinite(valid_ratios).any(1)
    return {
        "layouts": len(groups),
        "n": len(a),
        "win": int((delta > 0).sum()),
        "loss": int((delta < 0).sum()),
        "pp": round(float(100 * delta.mean()), 3),
        "ci_pp": ci(100 * delta[idx].mean(1)),
        "cost_s": round(float(paid.mean()), 4),
        "ci_s": ci(paid[idx].mean(1)),
        "joint": overlap,
        "ratio": round(float(np.nanmedian(ratio)), 4) if overlap else None,
        "ci_ratio": ci(np.nanmedian(valid_ratios[nonempty], axis=1))
        if overlap
        else None,
        "undefined_draws": int((~nonempty).sum()),
    }


def external(folder, questions, rows):
    public = get(folder / "astra_basket.json")["runs"]
    lookup = {(z["world"], z["index"]): z for z in public}
    runs = [lookup[(r["world"], r["index"])] for r in questions]
    assert len(lookup) == len(questions) == 20 and all(
        a["code"] == b["code"] for a, b in zip(runs, questions, strict=True)
    )
    res = {}
    for field in ("ok", "within520"):
        sub = [r for r in runs if r[field]]
        res[field] = {
            "n": len(sub),
            "wall_s": q(r["wall_s"] for r in sub),
            "physical_s": q(r["physical_s"] for r in sub),
            "steps": q(r["steps"] for r in sub),
        }
    for name, g in rows.items():
        joint = [
            (a, b) for a, b in zip(g, runs, strict=True) if a["in"] and b["within520"]
        ]
        res["common/" + name] = {
            "n": len(joint),
            "local_goal_s": q(a["in_ms"] / 1000 for a, b in joint),
            "astra_wall_s": q(b["wall_s"] for a, b in joint),
            "astra_physical_s": q(b["physical_s"] for a, b in joint),
        }
    return res


def analyze(blob, folder, partial=False):
    section = blob["section"]
    official = section == "official"
    plan, questions = experiments(section)
    rows = blob["rows"]
    assert set(rows) <= set(plan) if partial else set(rows) == set(plan)
    same = {}
    for name, g in rows.items():
        for v, r in zip(g, questions, strict=True):
            assert (v["layout"], v["pair"], v["code"]) == (
                r["layout"],
                r["pair"],
                r["code"],
            )
            key = v["layout"]
            reset = v["state"], v["reset"]
            assert same.setdefault(key, reset) == reset
            text = r[
                "direct" if name in ("pi_targets", "adapt_targets") else "question"
            ]
            from scene import frozen

            assert v["text"] == frozen(np.frombuffer(text.encode(), dtype="u1"))[:16]
            assert v["ok"] == (v["stable"] and v["ms"] <= 26000)
            assert not v["ok"] or v["in"]
    assert len(set(same.values())) == len(same)
    subsets = {"all": lambda x: True}
    if section == "adapt" and not partial:
        weights = {
            v["adapter"] for k in ("adapt_targets", "adapt_problem") for v in rows[k]
        }
        assert len(weights) == 1
    if section in ("main", "extra", "rank", "adapt"):
        assert Counter(q["code"] for q in questions) == {k: 8 for k in OMIT}
        subsets.update(
            clean=lambda x: x["code"] in CLEAN,
            both_clean=lambda x: x["code"][0] in "26",
            touched=lambda x: x["code"] not in CLEAN,
        )
    result = {}
    for subset, keep in subsets.items():
        sel = {k: [v for v in g if keep(v)] for k, g in rows.items()}
        result[subset] = {
            name: summarize(g, not official, subset == "all") for name, g in sel.items()
        }
        result[subset]["pairwise"] = {}
        if "qwen" in rows:
            for k in set(sel) - {"qwen"}:
                if subset in ("all", "both_clean"):
                    result[subset]["pairwise"][k] = contrast(
                        sel["qwen"], sel[k], not official
                    )
        if subset in ("all", "both_clean"):
            for k, j in [
                ("targets", "targets_joint"),
                ("adapt_targets", "pi_targets"),
                ("adapt_problem", "pi_problem"),
                ("adapt_targets", "adapt_problem"),
                ("targets", "adapt_targets"),
                ("memory_targets", "targets"),
                ("memory_qwen", "qwen"),
                ("memory_qwen", "off"),
                ("memory_qwen", "ora"),
                ("memory_qwen", "pi_problem"),
                ("memory_qwen", "pi_targets"),
            ]:
                if k in sel and j in sel:
                    result[subset]["pairwise"][k + "_minus_" + j] = contrast(
                        sel[k], sel[j], True
                    )
    if official:
        result["astra"] = external(folder, questions, rows)
    result["distinct_images"] = len({v["image"] for g in rows.values() for v in g})
    result["layouts"] = len(same)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--folder", type=Path, default=Path(__file__).parent)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            analyze(get(a.file), a.folder, a.partial),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
