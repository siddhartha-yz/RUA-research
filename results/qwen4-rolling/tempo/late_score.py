"""Matched motor tests. Keep one row per delivery and check the common action prefix.

Training seeds and physical starts form crossed factors. Intervals here sample
resets as clusters, averaging the measured training seeds inside each reset.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from redirect_stats import aggregate, contrast, fitmeta, relevant, summaries
from report import get
from scene import frozen

from extract import read, save

PILOT = {"lagnew1": ("recover_all", 32), "lagpart1": ("rep_partial_1", 32)}
PILOT.update(
    {
        f"held_rep_{name}_{i}": (f"rep_{name}_{i}", 0)
        for i in (2, 3)
        for name in ("plain", "new")
    }
)


def names(i):
    return [
        ("recover_all" if i == 1 else f"rep_new_{i}"),
        f"join_new_{i}",
        f"rep_partial_{i}",
        f"join_partial_{i}",
    ]


def record(root, folder, model, lag):
    rows = aggregate(root, folder)
    info = fitmeta(root, model)
    h = read(root / model / "fit.json")
    info["blind_count"] = h.get("blind_count", 0)
    assert info["initial"] == "e113481c6b52d2ef9a98" and info["params"] == 8074660
    assert info["steps"] == 5200 and info["bs"] == 128 and info["lr"] == 0.00009
    assert info["blind_count"] == (16 if "partial" in model else 0)
    if "plain" not in model:
        assert info["span"] == 28 and info["corrective"] == 0.25
    for r in rows:
        k, j, g = r["at"], r["case"], r["goal"]
        base = root / folder / r["mode"] / f"t{k}" / str(j) / str(g)
        assert read(base.with_suffix(".json")).get("site_delay", 0) == lag
        if model.startswith("join_") and g == 4 and r["ok"]:
            review = read(
                root / "durable" / base.relative_to(root).with_suffix(".json")
            )
            assert review["goal"] == g and review["passing"] == r["held"]
            assert review["final"] == r["last"]
            keys = (
                "touch",
                "late_touch",
                "site",
                "last_site",
                "reasons",
                "peak_mm",
                "first_loss",
                "first_touch",
                "released_command",
            )
            r["stability"] = {key: review[key] for key in keys}
        if lag:
            with np.load(base.with_suffix(".npz")) as z:
                end = k + lag
                assert len(z["actions"]) >= end
                r["partial_pose"] = frozen(z["states"][: end + 1])[:16]
                r["partial_action"] = frozen(z["actions"][:end].astype("d"))[:16]
    return {"weights": model, "delay": lag, "config": info, "rows": rows}


def collect_demo(root):
    rows = aggregate(root, "rescue")
    for r in rows:
        k, j, y = r["at"], r["case"], r["goal"]
        a = read(root / "rescue" / r["mode"] / f"t{k}" / str(j) / f"{y}.json")
        keep = (
            "ref",
            "motion",
            "settle",
            "connection",
            "subset",
            "arrival_mm",
            "grasp_mm",
        )
        r.update({key: a[key] for key in keep if key in a})
        assert a["change"] == (relevant(r) == "wrong") == bool(r["connection"])
        assert r["motion"] + r["settle"] == k
    return rows


def paired(rows, starts, modes, ticks, delay, common):
    sig, parts = common, {}
    all_keys = {
        (j, m, t, y) for j in starts for m in modes for t in ticks for y in range(5)
    }
    for r in rows:
        j, m, t, y = (r[s] for s in ("case", "mode", "at", "goal"))
        all_keys.remove((j, m, t, y))
        assert 0 < t < r["steps"] <= 240
        parts.setdefault(j, r["init"])
        assert parts[j] == r["init"]
        item = (r["init"], r["reset"], r["prefix"], r["arm"], r["before"])
        assert sig.setdefault((j, m, t), item) == item
        if delay:
            marker = (r["partial_action"], r["partial_pose"])
            assert parts.setdefault((j, m, t, int(y >= 3)), marker) == marker
    assert not all_keys and len({parts[i] for i in starts}) == len(starts)


def demo_report(rows):
    expect = {(j, k) for j in range(16500, 16788) for k in range(5)}
    branches = {}
    for x in rows:
        expect.remove((x["case"], x["goal"]))
        sig = tuple(
            x[k]
            for k in (
                "ref",
                "subset",
                "prefix",
                "at",
                "motion",
                "settle",
                "init",
                "reset",
                "mode",
            )
        )
        assert branches.setdefault(x["case"], sig) == sig
    assert not expect
    result = {}
    for mode in ["same", "wrong"]:
        g = [v for v in rows if relevant(v) == mode]
        result[mode] = summaries(g)
        for lo, hi in [(10, 20), (20, 29), (29, 35), (35, 39)]:
            part = [r for r in g if lo <= r["motion"] < hi]
            result[f"{mode}/{lo}-{hi - 1}"] = summaries(part)
    result["distinct_initial"] = len({r["init"] for r in rows})
    return result


def subset(rows, at, mode):
    return [r for r in rows if r["at"] == at and relevant(r) == mode]


def combine(groups, tick, kind):
    base = []
    alt = []
    per = []
    for left, right in groups:
        a, b = [subset(k, tick, kind) for k in (right, left)]
        per.append(
            {
                "original": summaries(b),
                "replacement": summaries(a),
                "difference": contrast(a, b),
            }
        )
        base += b
        alt += a

    def persistence(rows):
        by_goal = []
        for y in range(5):
            g = [r for r in rows if r["goal"] == y]
            by_goal.append(
                {
                    "n": len(g),
                    "ok": sum(r["ok"] for r in g),
                    "held": sum(r["held"] == 50 for r in g),
                    "last": sum(r["last"] == 1 for r in g),
                }
            )
        return {
            "by_goal": by_goal,
            "previous_contact": sum(any(r["before"][:2]) for r in rows),
            "previous_lift": sum(any(r["before"][2:]) for r in rows),
        }

    return {
        "each": per,
        "all": {
            "retention": {
                "original": persistence(base),
                "replacement": persistence(alt),
            },
            "original": summaries(base),
            "replacement": summaries(alt),
            "difference": contrast(alt, base),
            "durable_difference": contrast(
                *[[{**r, "ok": r["held"] == 50} for r in rows] for rows in (alt, base)]
            ),
        },
    }


def pilot(blob, folder):
    runs = get(folder / "redirect_runs.json.gz")["runs"]
    common = {}
    for name in ("heldprior", "heldlonger", "heldcorrect"):
        paired(
            runs[name],
            range(14000, 14024),
            ["wait", "bowl", "wine", "mix", "mean"],
            [16, 32],
            0,
            common,
        )
    for name, entry in blob["runs"].items():
        assert (entry["weights"], entry["delay"]) == PILOT[name]
        paired(
            entry["rows"],
            range(14000, 14024),
            ["bowl", "wine"] + ([] if entry["delay"] else ["wait"]),
            [16, 32],
            entry["delay"],
            common,
        )
        runs[name] = entry["rows"]
    groups = [(runs["heldlonger"], runs["heldcorrect"])]
    groups.extend(
        (runs[f"held_rep_plain_{i}"], runs[f"held_rep_new_{i}"]) for i in (2, 3)
    )
    out = {}
    for t in [16, 32]:
        for key in ["wrong", "same", "wait"]:
            out[f"{key}/{t}"] = combine(groups, t, key)
            if key != "wait":
                out[f"delayed/{key}/{t}"] = combine(
                    [(runs["lagnew1"], runs["lagpart1"])], t, key
                )
    return {"earlier": out, "new_training": demo_report(blob["training"])}


def formal(blob, folder):
    common = {}
    used = get(folder / "late_pilot.json.gz")["training"]
    old = get(folder / "redirect_runs.json.gz")["training"]
    seen = {r["init"] for r in used + old}
    pools = {"instant": [], "delayed": []}
    for seed in range(1, blob["seeds"] + 1):
        rows = []
        for k, model in enumerate(names(seed)):
            e = blob["runs"][model]
            assert model == e["weights"] and e["config"]["seed"] == 23848 + seed
            assert e["delay"] == (32 if k >= 2 else 0)
            teacher = used if k % 2 else old
            assert e["config"]["recovery_episodes"] == sum(r["ok"] for r in teacher)
            assert e["config"]["recovery_samples"] == sum(
                min(28, r["steps"] - r["at"]) for r in teacher if r["ok"]
            )
            assert not {v["init"] for v in e["rows"]} & seen
            paired(
                e["rows"],
                range(18200, 18232),
                ["bowl", "wine"],
                [32],
                e["delay"],
                common,
            )
            rows.append(e["rows"])
        pools["instant"].append(rows[:2])
        pools["delayed"].append(rows[2:])
    answer = {
        key + "/" + mode: combine(group, 32, mode)
        for key, group in pools.items()
        for mode in ("wrong", "same")
    }
    for key, groups in pools.items():
        for kind in ("wrong", "same"):
            outcomes = [
                r["stability"]
                for _, rows in groups
                for r in subset(rows, 32, kind)
                if r["ok"] and r["goal"] == 4 and r["held"] < 50
            ]
            answer[key + "/" + kind]["bottle_followup"] = {
                "lost_once": len(outcomes),
                "open": sum(v["released_command"] for v in outcomes),
                "touch": sum(v["touch"] > 0 for v in outcomes),
                "in_zone_all": sum(v["site"] == 50 for v in outcomes),
                "still_on_last": sum(v["last_site"] for v in outcomes),
                "within_10mm": sum(v["peak_mm"] <= 10 for v in outcomes),
                "final_failure_touch_alone": sum(
                    v["reasons"] == ["touch"] for v in outcomes
                ),
                "peak_mm_median": round(
                    float(np.median([v["peak_mm"] for v in outcomes])), 3
                )
                if outcomes
                else None,
            }
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--seeds", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    if a.root:
        if a.pilot:
            d = {
                "runs": {k: record(a.root, k, *v) for k, v in PILOT.items()},
                "training": collect_demo(a.root),
            }
        else:
            d = {
                "seeds": a.seeds,
                "runs": {
                    model: record(
                        a.root, f"late{i}/{model}", model, 32 if k >= 2 else 0
                    )
                    for i in range(1, a.seeds + 1)
                    for k, model in enumerate(names(i))
                },
            }
        save(a.file, d)
    else:
        result = (pilot if a.pilot else formal)(get(a.file), a.folder)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
