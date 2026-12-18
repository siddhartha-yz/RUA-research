"""Recompute live metrics from unfiltered paired traces and held-out reference paths."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def stats(values):
    if not len(values):
        return None
    return dict(
        zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(values, [50, 95, 99, 100]).round(3).tolist(),
            strict=True,
        )
    )


def latency(rows):
    at = []
    elapsed = []
    compute = []
    ages = []
    versions = []
    deadlines = []
    misses = []
    hot = []
    available = []
    selected = []
    cost = []
    scheduling = []
    phys = []
    rendered = []
    for r in rows:
        frames = r["frames"]
        lookup = {f["frame"]: f for f in frames}
        assert len(lookup) == len(frames)
        assert frames[0]["frame"] == 0
        assert (
            len(r["steps"]) == len(r["compute"]) == 10
            and r["sim_ms"] == 1000
            and r["physics_steps"] == 500
        )
        elapsed.append(r["elapsed_ms"])
        available.append(frames[0]["end"])
        finished = [f for f in frames if f["end"] <= r["elapsed_ms"]]
        hot.append(len(finished))
        cost.extend([f["total"] for f in frames])
        applied = set()
        seen = False
        for i, (s, d) in enumerate(zip(r["steps"], r["compute"], strict=True)):
            assert s["tick"] == d["command"] == i
            scheduling.append(s["applied"] - 100 * i)
            phys.append(s["step_end"] - s["applied"])
            rendered.append(s["step_end"] - 100 * i)
            if i:
                deadlines.append(100 * i - d["sent"])
                compute.append(d["compute_ms"])
                misses.append(s["missed"])
            if d["version"] >= 0 and not s["missed"]:
                f = lookup[d["version"]]
                assert f["end"] <= d["sent"] + 0.001 and f["frame"] < i
                ages.append(s["applied"] - f["capture"])
                applied.add(d["version"])
                if not seen:
                    seen = True
                    at.append(s["applied"])
                    selected.append(i)
        versions.append(len(applied))
    return {
        "windows": len(rows),
        "updated_windows": len(at),
        "no_update": len(rows) - len(at),
        "first_feature_ready_ms": stats(available),
        "first_applied_ms_updated_only": stats(at),
        "first_applied_slot": {str(k): v for k, v in sorted(Counter(selected).items())},
        "updated_within_100ms": sum(z <= 100 for z in at),
        "all_fresh_actions_image_age_ms": stats(ages),
        "actions_after_first_update": len(ages),
        "elapsed_ms": stats(elapsed),
        "scheduled_online": len(compute),
        "missed_online": sum(misses),
        "sent_after_nominal_deadline": sum(x < 0 for x in deadlines),
        "min_send_slack_ms": round(min(deadlines), 3),
        "compute_to_send_ms": stats(compute),
        "scheduled_to_applied_ms": stats(scheduling),
        "step_cost_ms": stats(phys),
        "steps_ending_after_next_nominal_tick": sum(v > 100 for v in rendered),
        "step_end_vs_start_ms": stats(rendered),
        "all_camera_get_ms_including_drain": stats(cost),
        "frames_offered": 9 * len(rows),
        "frames_processed_including_drain": len(cost),
        "frames_ready_in_window": sum(hot),
        "unique_frames_used": sum(versions),
        "mean_frames_used_per_second": round(float(np.mean(versions)), 3),
        "frames_dropped_before_get": 9 * len(rows) - len(cost),
    }


def distances(a, b):
    return np.linalg.norm(a - b, axis=-1)


def pair(index, plan, group, data):
    item = plan[index]
    with np.load(
        data / item["folder"] / "targets" / (item["key"] + ".npz"), allow_pickle=False
    ) as target:
        y = target["paths"][:, 1:11, :3].astype("float64") * 1000
        actions = target["target"][:, :10]
        source_age = int(target["ktick"]) - int(target["btick"])
    assert all(group[b]["split"] == item["split"] for b in [0, 1])
    pos = (
        np.asarray([[s["position"] for s in group[b]["steps"]] for b in (0, 1)]) * 1000
    )
    controls = np.asarray([[s["action"] for s in group[b]["steps"]] for b in (0, 1)])
    assert np.array_equal(controls[0, 0], controls[1, 0])
    delta = distances(pos[0], pos[1])
    err = distances(pos, y)
    swap = distances(pos, y[::-1])
    ka, sa = err[:, -1]
    kb, sb = swap[:, -1]
    first = []
    when = []
    first_feature = []
    for b in (0, 1):
        r = group[b]
        first_feature.append(r["frames"][0]["end"])
        w = next(
            (
                s
                for s, d in zip(r["steps"], r["compute"], strict=True)
                if d["version"] >= 0 and not s["missed"]
            ),
            None,
        )
        first.append(w["applied"] if w else None)
    for tick in np.where(delta > 5)[0][:1]:
        when.append(max(group[b]["steps"][tick]["step_end"] for b in (0, 1)))
    return {
        "index": index,
        "split": item["split"],
        "suite": item["suite"],
        "initial_age_ms": 100 * source_age,
        "first_ms": first,
        "feature_ms": first_feature,
        "pair_separation_5mm_wall_ms": when[0] if when else None,
        "paired_curve_mm": delta.round(3).tolist(),
        "pair_end_mm": float(delta[-1]),
        "expert_end_separation_mm": float(distances(y[0, -1], y[1, -1])),
        "keep_final_mm": float(ka),
        "keep_to_switch_mm": float(kb),
        "switch_final_mm": float(sa),
        "switch_to_keep_mm": float(sb),
        "switch_margin_mm": float(sb - sa),
        "mean_final_mm": float((ka + sa) / 2),
        "keep_closer": bool(ka < kb),
        "switch_closer": bool(sa < sb),
        "both_closer": bool(ka < kb and sa < sb),
        "both_closer_10mm": bool(ka + 10 < kb and sa + 10 < sb),
        "mean_path_error_mm": float(err.mean()),
        "switch_path_mm": float(err[1].mean()),
        "keep_path_mm": float(err[0].mean()),
        "controls_mse": float(((controls - actions) ** 2).mean()),
        "control_change_l2_per_tick": float(
            distances(controls[:, 1:], controls[:, :-1]).mean()
        ),
    }


def mean(x):
    return round(float(np.mean(x)), 5)


def quality(cases):
    scores = {}
    for name in (
        "pair_end_mm",
        "keep_final_mm",
        "switch_final_mm",
        "switch_margin_mm",
        "mean_final_mm",
        "mean_path_error_mm",
        "switch_path_mm",
        "keep_path_mm",
        "controls_mse",
        "control_change_l2_per_tick",
    ):
        v = [z[name] for z in cases]
        scores[name] = {"mean": mean(v), "median": round(float(np.median(v)), 5)}
    q = [
        z["pair_separation_5mm_wall_ms"]
        for z in cases
        if z["pair_separation_5mm_wall_ms"] is not None
    ]
    return {
        "pairs": len(cases),
        **{
            k: sum(z[k] for z in cases)
            for k in ["keep_closer", "switch_closer", "both_closer", "both_closer_10mm"]
        },
        "separated_over_5mm": len(q),
        "first_observed_over_5mm_wall_ms_conditional": stats(q),
        **scores,
    }


def compare(a, b):
    assert [z["index"] for z in a] == [z["index"] for z in b]
    # Resample matched scenes within each suite × split. Do not treat 192 runs as independent.
    groups = defaultdict(list)
    for j, r in enumerate(a):
        groups[r["split"], r["suite"]].append(j)
    rng = np.random.default_rng(81121)
    ix = np.concatenate(
        [
            rng.choice(choices, size=(10000, len(choices)))
            for choices in groups.values()
        ],
        axis=1,
    )
    out = {}
    for k in (
        "mean_final_mm",
        "switch_final_mm",
        "keep_final_mm",
        "mean_path_error_mm",
        "switch_closer",
        "both_closer",
        "controls_mse",
    ):
        d = np.array([float(r[k]) - float(t[k]) for r, t in zip(a, b, strict=True)])
        out[k] = {
            "difference": mean(d),
            "interval": np.quantile(d[ix].mean(-1), [0.025, 0.975]).round(6).tolist(),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--movie", type=Path)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    config = json.loads((args.run / "settings.json").read_text())
    assert config["plan_hash"] == hashlib.sha256(args.plan.read_bytes()).hexdigest()
    rows = list(map(json.loads, (args.run / "live.jsonl").read_text().splitlines()))
    assert len(rows) == len(config["modes"]) * len(plan) * 2
    result = {
        "settings": config,
        "all": latency(rows),
        "qwen_only": latency([r for r in rows if not r["mode"].startswith("bit")]),
        "qwen_switch_only": latency(
            [r for r in rows if not r["mode"].startswith("bit") and r["branch"] == 1]
        ),
        "timing": {},
        "outcomes": {},
        "matched_deltas": {},
    }
    if config.get("revise") is not None:
        result["updates"] = {}
        for mode in ("normal", "late"):
            sub = [
                r
                for r in rows
                if not r["mode"].startswith("bit")
                and r["mode"].endswith("+late") == (mode == "late")
            ]
            attempts = [v for r in sub for v in r["revisions"]]
            result["updates"][mode] = {
                "all": latency(sub),
                "switch": latency([r for r in sub if r["branch"]]),
                "attempts": len(attempts),
                "accepted": sum(q["accepted"] for q in attempts),
                "first_revocations": sum(
                    int(q["accepted"] and q["primary"]["version"] < 0) for q in attempts
                ),
                "late_compute_ms": stats(
                    [q["alternative"]["compute_ms"] for q in attempts]
                ),
                "all_next_step_calls": 9 * len(sub) + len(attempts),
            }
    staged = {}
    for mode in config["modes"]:
        sub = [r for r in rows if r["mode"] == mode]
        g = defaultdict(dict)
        for r in sub:
            assert r["branch"] not in g[r["index"]]
            g[r["index"]][r["branch"]] = r
        pairs = [pair(i, plan, g[i], args.data) for i in range(len(plan))]
        staged[mode] = pairs
        result["timing"][mode] = {
            tag: latency([r for r in sub if tag == "all" or r["branch"] == 1])
            for tag in ("all", "switch")
        }
        result["outcomes"][mode] = {
            split: quality([a for a in pairs if split == "all" or split == a["split"]])
            for split in ("all", "test", "novel")
        }
        result["outcomes"][mode]["scenes"] = [
            {k: round(v, 6) if isinstance(v, float) else v for k, v in s.items()}
            for s in pairs
        ]
    for a, b in [
        ("standard/flush", "standard/retain"),
        ("repair/retain", "standard/retain"),
        ("repair/retain", "standard/flush"),
        ("repair/retain", "bit-repair/retain"),
        ("repair/flush", "repair/retain"),
        ("standard/retain+late", "standard/retain"),
        ("standard/flush+late", "standard/flush"),
        ("repair/retain+late", "repair/retain"),
        ("repair/retain+late", "standard/flush+late"),
        ("standard/flush+late", "standard/retain+late"),
        ("repair/retain+late", "bit-repair/retain+late"),
    ]:
        if a in staged and b in staged:
            result["matched_deltas"][a + " minus " + b] = compare(staged[a], staged[b])
    if args.movie:
        cases = []
        for i in (17, 21, 2):
            z = staged["repair/retain"][i]
            cases.append(
                {
                    "i": i,
                    "t": list(map(round, z["first_ms"])),
                    "h": list(map(round, z["feature_ms"])),
                    "s": round(z["pair_end_mm"]),
                    "towards": round(z["switch_final_mm"]),
                    "old": round(z["switch_to_keep_mm"]),
                    "curve": list(map(round, z["paired_curve_mm"])),
                }
            )
        args.movie.write_text(json.dumps(cases))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["all"])
    for mode, group in result["outcomes"].items():
        z = group["all"]
        print(
            mode,
            z["switch_closer"],
            z["both_closer"],
            z["switch_final_mm"],
            z["mean_final_mm"],
        )


if __name__ == "__main__":
    main()
