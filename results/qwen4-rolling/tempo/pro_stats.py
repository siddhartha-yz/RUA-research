"""Analyses on public, scored trial summaries only. All times in seconds unless indicated."""

import argparse
import json
from pathlib import Path

import numpy as np
from report import get, q


def key(r):
    return r["family"], r["case"]


def correct(r):
    return r.get("choice") == [r["item"], r["site"]]


def cost(r):
    return 0.001 * r["elapsed"] if r["ok"] else 12.0


def describe(rows):
    ok = [r for r in rows if r["ok"]]
    native = [r for r in rows if r["first"] > 0 and r["first_ms"] <= 12000.0]
    d = {
        "n": len(rows),
        "complete": len(ok),
        "stable_again": sum(r["held"] == 50 for r in ok),
        "first": len(native),
        "by8": sum(r["elapsed"] <= 8000 for r in ok),
        "median": q(r["elapsed"] * 0.001 for r in ok),
        "mean_paid": round(float(np.mean([cost(r) for r in rows])), 5),
        "mean_raw": round(float(np.mean([r["elapsed"] * 0.001 for r in rows])), 5),
        "first_median": q(r["first_ms"] * 0.001 for r in native),
        "lift": sum(r["lift"][r["item"]] for r in rows),
        "first_move": q(
            r["movement"] * 0.001 for r in rows if r["movement"] is not None
        ),
        "ticks": sum(r["steps"] for r in rows),
        "overruns": sum(r["late"] for r in rows),
        "slowest_ms": max(r["worst"] for r in rows),
    }
    if "model" in rows[0]:
        d.update(
            decisions=sum("choice" in r for r in rows),
            right=sum(map(correct, rows)),
            chosen_item=sum(r["choice"][0] == r["item"] for r in rows if "choice" in r),
            chosen_site=sum(r["choice"][1] == r["site"] for r in rows if "choice" in r),
            said_site=sum(r["model"]["place_monitor"] == r["site"] for r in rows),
            early=sum("early" in r for r in rows),
            first_wrong=sum(r["early"] != r["item"] for r in rows if "early" in r),
            handoff=sum("transfer_tick" in r for r in rows),
            move_before_answer=sum(
                r["movement"] is not None
                and any(
                    s["stage"] == "dest" and r["movement"] < s["ms"]
                    for s in r["signals"]
                )
                for r in rows
            ),
            right_failed=sum(correct(r) and not r["ok"] for r in rows),
            wrong_done=sum(not correct(r) for r in ok),
            answer=q(r["arrived"] * 0.001 for r in rows if "arrived" in r),
            all_done=round(
                float(
                    np.mean(
                        [
                            max(r["elapsed"], r["model"]["finished"]) * 0.001
                            for r in rows
                        ]
                    )
                ),
                5,
            ),
            finished_words=q(r["model"]["words"] for r in rows),
        )
    return d


def compare(rows, other):
    a, b = sorted(rows, key=key), sorted(other, key=key)
    for x, y in zip(a, b, strict=True):
        assert key(x) == key(y) and all(x[k] == y[k] for k in ("goal", "init", "reset"))
    diff = np.array(
        [[x["ok"] - y["ok"], cost(x) - cost(y)] for x, y in zip(a, b, strict=True)]
    )
    names = np.array([x["family"] for x in a])
    rng = np.random.default_rng(341189)
    # Each family has unique physical starts. Keep task counts fixed.
    index = np.concatenate(
        [
            rng.choice(np.flatnonzero(names == s), (10000, (names == s).sum()))
            for s in np.unique(names)
        ],
        axis=1,
    )
    draw = diff[index].mean(1)
    paired = np.array(
        [
            [x["elapsed"], y["elapsed"]]
            for x, y in zip(a, b, strict=True)
            if x["ok"] and y["ok"]
        ]
    ).reshape(-1, 2)
    return {
        "n": len(a),
        "both": len(paired),
        "won": int((diff[:, 0] > 0).sum()),
        "lost": int((diff[:, 0] < 0).sum()),
        "images_agree": sum(
            x["image"] == y["image"] for x, y in zip(a, b, strict=True)
        ),
        "success": [
            round(float(x), 5)
            for x in (diff[:, 0].mean(), *np.quantile(draw[:, 0], [0.025, 0.975]))
        ],
        "charged": [
            round(float(x), 5)
            for x in (diff[:, 1].mean(), *np.quantile(draw[:, 1], [0.025, 0.975]))
        ],
        "success_ratio": q(paired[:, 0] / paired[:, 1]),
        "success_delta": q((paired[:, 0] - paired[:, 1]) * 0.001),
    }


def live(rows, partial=False):
    batches = {}
    for r in rows:
        group = r["group"]
        method = r["who"] + ("-" + r["mode"] if r["who"] != "pi" else "")
        batches.setdefault(group, {}).setdefault(method, []).append(r)
    out = {}
    if not partial:
        assert set(batches) == {"task", "lan", "swap"}
    for group, models in batches.items():
        anchor = models.get("qwen-aligned")
        if not partial:
            assert len(models) == (5 if group == "task" else 3) and anchor
        sub = {}
        for name, g in models.items():
            assert len(set(map(key, g))) == len(g) == len({r["init"] for r in g})
            if not partial:
                assert len(g) == 50
            sub[name] = describe(g)
            if anchor and name != "qwen-aligned":
                sub[name]["aligned_minus_this"] = compare(anchor, g)
            if group != "pilot":
                sub[name]["first_ten_each"] = describe([x for x in g if x["case"] < 10])
                sub[name]["per_task"] = {
                    k: describe([x for x in g if x["family"] == k])
                    for k in sorted({x["family"] for x in g})
                }
        out[group] = sub
    return out


def external(data, rows):
    out = {}
    gold = {("libero_goal_" + x["family"], x["case"]) for x in rows if x["case"] < 10}
    assert len(gold) == 110
    for s in ("task", "lan", "swap"):
        g = [
            r
            for r in data["rows"]
            if (r["task"], r["case"]) in gold
            and r["task"].startswith("libero_goal_" + s + "/")
        ]
        assert len(g) == (10 if s == "task" else 50)
        yes = [r for r in g if r["success"]]
        out[s] = {
            "n": len(g),
            "complete": len(yes),
            "wall_good": q(r["wall_s"] for r in yes),
            "wall_all": q(r["wall_s"] for r in g),
            "motor_good": q(r["motor_s"] for r in yes),
            "budget": sorted({r["budget"] for r in g}),
            "calls": q(r["calls"] for r in g),
            "wall_by12": sum(r["wall_s"] <= 12 for r in yes),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", nargs="+", type=Path)
    p.add_argument("--astra", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    rows = [r for src in a.archive for r in get(src)]
    out = live(rows, a.partial)
    if a.astra:
        out["gpt-6-astra"] = external(get(a.astra), rows)
    print(json.dumps(out, allow_nan=False, indent=1, sort_keys=True))
