"""Test paired outcomes and timing on one selected success. No model inputs released."""

import argparse
import json
from pathlib import Path

import numpy as np

REQUESTS = {"keep": "basket", "change": "floor", "basket": "basket", "floor": "floor"}


def physical(env, row, folder, request, arm, draw):
    from tail_contacts import inspect
    from tail_goals import RULES, evaluate, restore, touches

    with np.load(folder / (row["label"] + ".npz"), allow_pickle=False) as z:
        motion = z["motion"]
        assert len(motion) == 301 and np.isclose(z["dt"], 0.02)
    assert row["index"] == 15 and row["physics_steps"] == 3000
    config = evaluate(env, 15, motion[::5])
    event = inspect(env, 15, motion)
    floor_only = 0
    near_count = 0
    for s in motion[-21::5]:
        restore(env, s)
        contacts = touches(env, RULES[15][0])
        if contacts - {"floor"}:
            near_count += 1
        if contacts == {"floor"}:
            floor_only += 1
    steps = row["steps"]
    assert len(steps) == len(row["compute"]) == 60 and row["frames"]
    versions = [
        d["version"] if not z["missed"] else -2
        for d, z in zip(row["compute"], steps, strict=True)
    ]
    first = next((j for j, v in enumerate(versions) if v >= 0), None)
    frame = {f["frame"]: f for f in row["frames"]}
    for i, v in enumerate(versions):
        if v >= 0:
            assert v < i and frame[v]["end"] <= row["compute"][i]["sent"] + 0.001
    open_index = next((j for j, z in enumerate(steps) if z["action"][6] < 0), None)
    x = {
        "draw": draw,
        "schedule": arm,
        "prompt": request,
        "positions": sorted({s["n"] for s in row["frames"]}),
        "versions": versions,
        "first_frame_slot": first,
        "slot1_age_input_ms": row["compute"][1]["age_ms"],
        "slot1_sent_ms": row["compute"][1]["sent"],
        "slot2_age_input_ms": row["compute"][2]["age_ms"],
        "first_frame_applied_ms": steps[first]["applied"]
        if first is not None
        else None,
        "missed": sum(s["missed"] for s in steps),
        "elapsed_ms": row["elapsed_ms"],
        "first_open_slot": open_index,
        "first_open_applied_ms": steps[open_index]["applied"]
        if open_index is not None
        else None,
        "no_reclose": open_index is not None
        and all(z["action"][6] < 0 for z in steps[open_index:]),
        "last_hand_ms": event["last_hand_ms"],
        "first_floor_ms": event["first_support_ms"],
        "above_rest_mm": event["above_rest_at_last_hand_mm"],
        "touching_at_end": event["hand_at_end"],
        "floor_contacts_only_last5": floor_only,
        "nonfloor_contacts_last5": near_count,
        "endpoint_drift_mm": config["motion_last_400ms_mm"],
        "basket": config["native"],
        "floor": config["new"],
    }
    if arm in ("fixed", "first"):
        x["off_target_slots"] = [
            j
            for j, v in enumerate(versions)
            if v != (0 if arm == "first" and j == 1 else max(-1, j - 2))
        ]
    return x


def extract(a):
    from world import make_env

    original = [
        r
        for s in (a.original / "live.jsonl").read_text().splitlines()
        if (r := json.loads(s))["index"] == 15 and r["arm"] == "full"
    ]
    repeats = list(map(json.loads, (a.folder / "live.jsonl").read_text().splitlines()))
    assert len(original) == 2 and len(repeats) == 30
    if a.first_folder:
        later = list(
            map(json.loads, (a.first_folder / "live.jsonl").read_text().splitlines())
        )
        assert len(later) == 20 and all(r["schedule"] == "first" for r in later)
        repeats.extend(later)
    rows = []
    env = make_env("libero_object/t06", 10, False)
    try:
        for r in original:
            rows.append(
                physical(
                    env,
                    r,
                    a.original,
                    "change" if r["branch"] else "keep",
                    "observed",
                    0,
                )
            )
        with np.load(a.original / (original[0]["label"] + ".npz")) as z:
            initial = z["motion"][0]
        for r in repeats:
            directory = a.first_folder if r["schedule"] == "first" else a.folder
            with np.load(directory / (r["label"] + ".npz")) as z:
                assert np.array_equal(z["motion"][0], initial)
            rows.append(
                physical(env, r, directory, r["request"], r["schedule"], r["draw"])
            )
    finally:
        env.close()
    # All pre-update commands must agree across prompts using the same seed.
    raw = {("observed", 0, "change" if r["branch"] else "keep"): r for r in original}
    raw.update({(r["schedule"], r["draw"], r["request"]): r for r in repeats})
    assert len(raw) == len(rows) in (32, 52)
    for draw in range(5):
        first = {tuple(r["steps"][0]["action"]) for k, r in raw.items() if k[1] == draw}
        assert len(first) == 1
    for x in rows:
        ref = raw[x["schedule"], x["draw"], x["prompt"]]
        baseline = raw[x["schedule"], x["draw"], "keep"]
        first = min(
            x["first_frame_slot"] or 60,
            next(
                (j for j, c in enumerate(baseline["compute"]) if c["version"] >= 0), 60
            ),
        )
        x["pre_update_equal"] = all(
            ref["steps"][i]["action"] == baseline["steps"][i]["action"]
            for i in range(first)
        )
        x["first_command_different_from_keep"] = next(
            (
                j
                for j in range(60)
                if ref["steps"][j]["action"] != baseline["steps"][j]["action"]
            ),
            None,
        )
    return rows


def score(rows):
    z = {(r["schedule"], r["draw"], r["prompt"]): r for r in rows}
    assert len(z) == len(rows) in (32, 52)
    for r in rows:
        assert len(r["versions"]) == 60 and r["versions"][0] == -1
        assert all(v < j for j, v in enumerate(r["versions"]))
        assert r["missed"] == r["versions"].count(-2)
        if r["schedule"] in ("fixed", "first"):
            assert r["off_target_slots"] == [
                j
                for j, v in enumerate(r["versions"])
                if v != (0 if r["schedule"] == "first" and j == 1 else max(-1, j - 2))
            ]
            if r["versions"][1] in (-1, 0):
                assert r["slot1_age_input_ms"] == (
                    4100 if r["versions"][1] == -1 else 100
                )
            if r["versions"][2] == 0:
                assert r["slot2_age_input_ms"] == 200
    repeats = [x for x in rows if x["schedule"] != "observed"]
    fixed = [x for x in rows if x["schedule"] == "fixed"]
    report = {
        "repeats": len(repeats),
        "control_steps": 60 * len(repeats),
        "misses": sum(x["missed"] for x in repeats),
        "elapsed_s": round(sum(x["elapsed_ms"] for x in repeats) / 1000, 5),
        "fixed_off_schedule": sum(len(x["off_target_slots"]) for x in fixed),
        "fixed_unaffected_trials": sum(not x["off_target_slots"] for x in fixed),
        "pre_update_equal": sum(r["pre_update_equal"] for r in repeats),
        "slot1_feature_age_ms": {
            arm: sorted(
                {x["slot1_age_input_ms"] for x in repeats if x["schedule"] == arm}
            )
            for arm in sorted({x["schedule"] for x in repeats})
        },
    }
    conditions = [
        ("observed", "keep", "change"),
        ("live", "keep", "change"),
        ("fixed", "keep", "change"),
        ("fixed", "basket", "floor"),
    ]
    if len(rows) == 52:
        conditions.extend([("first", "keep", "change"), ("first", "basket", "floor")])
        first = [r for r in rows if r["schedule"] == "first"]
        report["first_unaffected_trials"] = sum(
            not r["off_target_slots"] for r in first
        )
        report["first_missed_opportunity"] = sum(r["versions"][1] != 0 for r in first)
        report["earlier_image_only"] = {}
        for name, target in REQUESTS.items():
            checks = []
            for draw in range(5):
                base, intervention = (z[k, draw, name] for k in ("fixed", "first"))
                exact = bool(
                    base["versions"][1] == -1
                    and intervention["versions"][1] == 0
                    and base["versions"][2:] == intervention["versions"][2:]
                    and base["missed"] == intervention["missed"] == 0
                )
                other = "floor" if target == "basket" else "basket"
                checks.append(
                    {
                        "exact": exact,
                        "before": base[target] and not base[other],
                        "after": intervention[target] and not intervention[other],
                    }
                )
            report["earlier_image_only"][name] = {
                "exact": sum(x["exact"] for x in checks),
                "gained": sum(
                    x["exact"] and x["after"] and not x["before"] for x in checks
                ),
                "lost": sum(
                    x["exact"] and x["before"] and not x["after"] for x in checks
                ),
                "checks": checks,
            }
    for schedule, left, right in conditions:
        pairs = []
        for draw in range(1 if schedule == "observed" else 5):
            a, b = z[schedule, draw, left], z[schedule, draw, right]
            keep = a["basket"] and not a["floor"]
            new = b["floor"] and not b["basket"]
            pairs.append(
                {
                    "draw": draw,
                    "basket_ok": keep,
                    "floor_ok": new,
                    "both": keep and new,
                    "strict": keep
                    and new
                    and b["floor_contacts_only_last5"] == 5
                    and not a["touching_at_end"],
                    "identical_frame_slots": a["versions"] == b["versions"],
                    "correct_fixed_slots": not (
                        a.get("off_target_slots") or b.get("off_target_slots")
                    )
                    if schedule in ("fixed", "first")
                    else None,
                }
            )
        report[schedule + "_" + left] = {
            "pairs": len(pairs),
            "basket_ok": sum(p["basket_ok"] for p in pairs),
            "floor_ok": sum(p["floor_ok"] for p in pairs),
            "both": sum(p["both"] for p in pairs),
            "strict": sum(p["strict"] for p in pairs),
            "same_versions": sum(p["identical_frame_slots"] for p in pairs),
            "both_new_draws": sum(p["both"] for p in pairs[1:]),
            "rows": pairs,
        }
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to verify recordings")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--first-folder", type=Path)
    p.add_argument("--original", type=Path, default=Path("live_tail"))
    p.add_argument("--events", type=Path, default=Path("butter_events.json"))
    p.add_argument("--out", type=Path, default=Path("butter_results.json"))
    a = p.parse_args()
    if a.folder:
        records = extract(a)
        a.events.write_text(json.dumps(records, allow_nan=False, indent=2) + "\n")
    result = score(json.loads(a.events.read_text()))
    a.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(
        "Checked repeats",
        result["repeats"],
        "arrivals off schedule",
        result["fixed_off_schedule"],
    )
