"""Recompute outcomes and timing from evaluation summaries and sanitized clocks."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from clocks import scrub
from summarize import stats


def emit(path, rows):
    lines = [
        json.dumps(r, separators=(",", ":"), sort_keys=True, allow_nan=False)
        for r in rows
    ]
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))


def read(path):
    return list(map(json.loads, gzip.decompress(path.read_bytes()).splitlines()))


def export(a):
    private = list(
        map(json.loads, (a.root / a.live / "live.jsonl").read_text().splitlines())
    )
    checks = []
    seen = {}
    for r in private:
        key = (r["index"], r["arm"])
        first = r["steps"][0]["action"]
        assert seen.setdefault(key, first) == first
        z = scrub(r)
        z["arm"] = r["arm"]
        checks.append(z)
    emit(a.clocks, checks)
    rows = []
    for file in (a.references, a.measurements):
        for r in json.loads((a.root / file).read_text()):
            if "bowl" in r:
                m = r["bowl"]
                start = m.pop("xyz_initial_mm")[-1]
                m["delta_z_1s_mm"] = round(m.pop("xyz_at_1s_mm")[-1] - start, 3)
                m["delta_z_last_mm"] = round(m.pop("xyz_last_mm")[-1] - start, 3)
            rows.append(r)
    emit(a.outcomes, rows)


def clocks(rows):
    applied = []
    offered = []
    received = []
    schedule = []
    stepped = []
    compute = []
    capture_age = []
    published_age = []
    costs = []
    frames = 0
    picks = []
    used = 0
    elapsed = []
    ticks = 0
    miss = 0
    late = 0
    revisions = 0
    modified = 0
    for r in rows:
        s = r["steps"]
        d = r["compute"]
        n = len(s)
        assert (
            len(d) == n
            and r["physics_steps"] == n * 50
            and np.isclose(r["sim_ms"], n * 100)
        )
        elapsed.append(r["elapsed_ms"])
        ticks += n
        versions = {f["frame"]: f for f in r["frames"]}
        assert len(versions) == len(r["frames"])
        frames += len(versions)
        costs.extend(f["total"] for f in versions.values())
        if 0 in versions:
            received.append(versions[0]["end"])
        revisions += len(r["revisions"])
        modified += sum(z["accepted"] for z in r["revisions"])
        seen = set()
        for j, (x, y) in enumerate(zip(s, d, strict=True)):
            assert x["tick"] == j == y["command"]
            schedule.append(x["applied"] - 100 * j)
            stepped.append(x["step_end"] - 100 * j)
            if j:
                miss += int(x["missed"])
                late += int(y["sent"] > 100 * j)
                compute.append(y["compute_ms"])
                offered.append(j)
            if y["version"] >= 0 and not x["missed"]:
                f = versions[y["version"]]
                assert f["end"] <= y["sent"] + 0.001 and f["frame"] < j
                capture_age.append(x["applied"] - f["capture"])
                published_age.append(x["applied"] - f["frame"] * 100)
                if not seen:
                    applied.append(x["applied"])
                    picks.append(j)
                seen.add(f["frame"])
        used += len(seen)
    return {
        "trials": len(rows),
        "steps": ticks,
        "wall_seconds": round(sum(elapsed) / 1000, 6),
        "nominal_seconds": ticks / 10,
        "scheduled_after_initial": len(offered),
        "missed": miss,
        "sent_after_nominal_time": late,
        "revisions_sent": revisions,
        "revisions_accepted": modified,
        "apply_minus_schedule_ms": stats(schedule),
        "step_end_minus_schedule_ms": stats(stepped),
        "overrun_steps": sum(x > 100 for x in stepped),
        "compute_to_send_ms": stats(compute),
        "processed_frames_including_drain": frames,
        "offered_frames": ticks - len(rows),
        "unique_frames_applied": used,
        "frame_hz_used": round(used * 1000 / sum(elapsed), 5),
        "first_ready_ms": stats(received),
        "all_get_ms": stats(costs),
        "first_applied_ms": stats(applied),
        "no_new_context": len(rows) - len(applied),
        "first_slot": {str(k): v for k, v in sorted(Counter(picks).items())},
        "actions_with_context": len(capture_age),
        "age_since_capture_ms": stats(capture_age),
        "age_since_nominal_frame_release_ms": stats(published_age),
    }


def label(rows):
    x = {r["index"]: r for r in rows if r["branch"] == 0}
    y = {r["index"]: r for r in rows if r["branch"] == 1}
    assert set(x) == set(y) == set(range(24)) and len(rows) == 48

    def count(key, group):
        return sum(row[key] for row in group.values())

    return {
        "keep_native": count("native", x),
        "keep_new": count("new", x),
        "switch_native": count("native", y),
        "switch_new": count("new", y),
        "switch_new_only": sum(y[i]["new"] and not x[i]["new"] for i in x),
        "both_correct": sum(
            y[i]["new"] and not x[i]["new"] and x[i]["native"] for i in x
        ),
        "switch_new_indices": [i for i in sorted(y) if y[i]["new"]],
        "switch_conditions_met": {
            k: sum(z["conditions"][k] for z in y.values()) for k in y[0]["conditions"]
        },
    }


def score(a):
    r = read(a.outcomes)
    t = read(a.clocks)
    arms = sorted({row["arm"] for row in t})
    initial = [x for x in r if x["arm"] == "initial"]
    assert len(initial) == 24 and set(arms) >= {"early", "full"}
    values = {
        "arms": arms,
        "initial_new": sum(x["new"] for x in initial),
        "clocks": {"all": clocks(t)},
        "outcomes": {},
        "errors": {},
        "bowl_2": {},
    }
    for arm in arms:
        rows = [x for x in t if arm == x["arm"]]
        assert len(rows) == 48
        values["clocks"][arm] = clocks(rows)
        values["clocks"][arm + "_switch"] = clocks(
            [x for x in rows if x["branch"] == 1]
        )
    keys = ("recording", "replay", *arms)
    index = {(x["arm"], x["index"], x.get("branch", -1)): x for x in r}
    assert len(index) == len(r) == 24 + 48 * len(keys)
    for row in t:
        assert (
            len(row["steps"]) == index[row["arm"], row["index"], row["branch"]]["ticks"]
        )
    for arm in keys:
        values["outcomes"][arm] = label([x for x in r if x["arm"] == arm])
        values["bowl_2"][arm] = index[arm, 2, 1]["bowl"]
    tests = [
        k
        for k in index["early", 0, 0]
        if k.endswith("_mm")
        and k.startswith(("eef_", "all_objects_max_", "switch_subject_"))
    ]
    ids = json.loads(a.plan.read_text())
    strata = sorted({(it["suite"], it["split"]) for it in ids})
    group = np.array(
        [
            [i for i, it in enumerate(ids) if (it["suite"], it["split"]) == g]
            for g in strata
        ]
    )
    assert group.shape == (8, 3)
    draw = np.random.default_rng(4049).integers(0, 3, (5000, 8, 3))
    samples = group[np.arange(8)[:, None], draw].reshape(5000, -1)
    for b, branch in enumerate(("keep", "switch")):
        values["errors"][branch] = {}
        for metric in sorted(tests):
            v = {
                arm: np.array([index[arm, i, b][metric] for i in range(24)])
                for arm in keys[1:]
            }
            row = {
                arm: {"mean": round(float(x.mean()), 4), "quantiles": stats(x)}
                for arm, x in v.items()
            }
            for arm in arms:
                if arm == "early":
                    continue
                d = v[arm] - v["early"]
                row[arm + "_minus_early"] = {
                    "mean": round(float(d.mean()), 4),
                    "interval": np.quantile(d[samples].mean(1), [0.025, 0.975])
                    .round(4)
                    .tolist(),
                    "improved": int((d < 0).sum()),
                    "equal": int((d == 0).sum()),
                }
            values["errors"][branch][metric] = row
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    for k, v in {
        "plan": "plan.json",
        "references": "ref_measures.json",
        "measurements": "live_measures.json",
        "live": "live_tail",
        "clocks": "tail_clocks.jsonl.gz",
        "outcomes": "tail_outcomes.jsonl.gz",
        "out": "tail_online.json",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    args = p.parse_args()
    if args.root:
        export(args)
    result = score(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "wall_s",
        result["clocks"]["all"]["wall_seconds"],
        "missed",
        result["clocks"]["all"]["missed"],
    )
