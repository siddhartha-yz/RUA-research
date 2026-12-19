"""Paired summaries of the paused-clock trials and the earlier, unpaused full arm."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

PAIRS = {
    "now": "keep",
    "one": "keep",
    "two": "keep",
    "old_now": "old_keep",
    "redo_now": "redo_keep",
}
ALL = set(PAIRS) | set(PAIRS.values())
DELAY = {"one": 1, "two": 2}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def get(path):
    return list(map(json.loads, gzip.decompress(path.read_bytes()).splitlines()))


def pair(a, b):
    return {
        "old_keep": a["native"],
        "new_keep": a["new"],
        "old_switch": b["native"],
        "new_switch": b["new"],
        "avoid_old": not b["native"],
        "old_both": a["native"] and b["native"],
        "switch_only": not a["new"] and b["new"],
        "both_correct": not a["new"] and b["new"] and a["native"],
        "neither_switch": not b["new"] and not b["native"],
    }


def grouped(y):
    return {k: sum(bool(r[k]) for r in y) for k in y[0]}


def diff(left, right, key):
    assert len(left) == len(right)
    return {
        "gained": [
            i
            for i, (a, b) in enumerate(zip(left, right, strict=True))
            if b[key] and not a[key]
        ],
        "lost": [
            i
            for i, (a, b) in enumerate(zip(left, right, strict=True))
            if a[key] and not b[key]
        ],
        "kept_true": sum(a[key] and b[key] for a, b in zip(left, right, strict=True)),
        "kept_false": sum(
            not a[key] and not b[key] for a, b in zip(left, right, strict=True)
        ),
    }


def central(values):
    return round(float(median(values)), 6)


def score(events, original, observer):
    traces = {(x["index"], x["name"]): x for x in events}
    assert set(traces) == {(i, n) for i in range(24) for n in ALL}
    assert len(events) == len(traces) == 192
    before = {(x["index"], x["branch"]): x for x in original if x["arm"] == "full"}
    assert len(before) == 48
    rows = {"live": [pair(before[i, 0], before[i, 1]) for i in range(24)]}
    checks = {}
    switch = []
    outcomes = {}
    for i in range(24):
        n = {traces[i, k]["n"] for k in ALL}
        assert len(n) == 1 and 40 <= next(iter(n)) <= 160
        for name in ALL:
            x = traces[i, name]
            assert x["new"] == all(x["criteria"].values())
            if name in PAIRS:
                assert (
                    x["second_sentence"]
                    == x["comparison"]["release"]
                    == DELAY.get(name, 0)
                )
                if x["comparison"]["first_diff"] is not None:
                    assert x["comparison"]["first_diff"] >= x["second_sentence"]
            else:
                assert x["second_sentence"] is None
            if name.startswith(("redo_", "old_")):
                assert not x["versus_fresh"]["different_context"]
    for mode, left in PAIRS.items():
        sample = [traces[i, mode] for i in range(24)]
        rows[mode] = [pair(traces[i, left], s) for i, s in enumerate(sample)]
        c = [x["comparison"] for x in sample]
        checks[mode] = {
            "different_last_row_at_release": sum(x["different_context"] for x in c),
            "different_command_at_release": sum(
                x["first_diff"] == x["release"] for x in c
            ),
            "different_gripper_at_release": sum(
                x["first_grip_sign_diff"] == x["release"] for x in c
            ),
            "different_gripper_anytime": sum(
                x["first_grip_sign_diff"] is not None for x in c
            ),
            "median_command_pose_diff": central([x["at_release_pose_l2"] for x in c]),
            "median_hand_distance_after_1s_mm": central([x["hand_1s_mm"] for x in c]),
            "median_hand_distance_last_mm": central([x["hand_end_mm"] for x in c]),
        }
    for key, values in rows.items():
        outcomes[key] = {
            **grouped(values),
            "new_indices": [i for i, v in enumerate(values) if v["new_switch"]],
            "pair_indices": [i for i, v in enumerate(values) if v["both_correct"]],
            "old_indices": [i for i, v in enumerate(values) if v["old_switch"]],
        }
    for early, late in [
        ("one", "now"),
        ("two", "now"),
        ("old_now", "now"),
        ("now", "redo_now"),
        ("live", "old_now"),
        ("live", "now"),
    ]:
        switch.append(
            {
                "from": early,
                "to": late,
                **{
                    k: diff(rows[early], rows[late], k)
                    for k in ("new_switch", "both_correct", "avoid_old")
                },
            }
        )
    answers = observer["grid"]["answers_by_index"]
    stable = [i for i in range(24) if answers[str(i)][2:] == [1, 1]]
    assert len(stable) == 16
    targeted = [i for i in range(24) if rows["live"][i]["old_switch"]]
    selected = {}
    joint = sorted(set(stable).intersection(targeted))
    assert len(joint) == 7
    for k, idx in [
        ("language_target_stable", stable),
        ("old_from_live", targeted),
        ("old_from_live_and_stable_new_answer", joint),
        ("bowl", [0, 1, 2]),
    ]:
        selected[k] = {
            "indices": idx,
            "counts": {m: grouped([r[j] for j in idx]) for m, r in rows.items()},
            "control": {
                m: {
                    "changed_first": sum(
                        traces[i, m]["comparison"]["first_diff"] == DELAY.get(m, 0)
                        for i in idx
                    ),
                    "same_grip_all": sum(
                        traces[i, m]["comparison"]["first_grip_sign_diff"] is None
                        for i in idx
                    ),
                    "median_hand_1s_mm": central(
                        [traces[i, m]["comparison"]["hand_1s_mm"] for i in idx]
                    ),
                }
                for m in PAIRS
            },
        }
    return {
        "trials": len(events),
        "steps": sum(r["n"] for r in events),
        "reused": sum(r["hits"] for r in events),
        "episode_wall_seconds": round(sum(r["elapsed_ms"] for r in events) / 1000, 3),
        "outcomes": outcomes,
        "response": checks,
        "paired_changes": switch,
        "selected": selected,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--table", type=Path, default=Path("reaction_trials.jsonl.gz"))
    ap.add_argument("--out", type=Path, default=Path("reaction_results.json"))
    ap.add_argument("--baseline", type=Path, default=Path("tail_outcomes.jsonl.gz"))
    ap.add_argument("--observer", type=Path, default=Path("observer_results.json"))
    a = ap.parse_args()
    if a.source:
        lines = [
            json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":"))
            for r in json.loads(a.source.read_text())
        ]
        a.table.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))
    results = score(get(a.table), get(a.baseline), json.loads(a.observer.read_text()))
    assert results["steps"] == 20080
    dump(a.out, results)
    print(
        "Verified",
        results["trials"],
        "episodes,",
        results["steps"],
        "simulation commands",
    )
