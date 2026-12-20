"""Recompute a small table from the public Agent as Policy LIBERO collection.

Expected input files are the eleven original *.jsonl.gz, not the parquet files.
No messages, images or actions are exported. Original data CC-BY-4.0, see SOURCE.
"""

import argparse
import gzip
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from statistics import median

REV = "0286d531c69037c3a23f25784cc010a58eb20375"
SOURCE = (
    "https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim/tree/"
    + REV
    + "/libero/meta"
)
TASKS = (8, 1, 4, 9, 2)
DIGESTS = [
    "a39f7905fb50aa3d",
    "698f41323821bbcc",
    "70205a5f1d25294c",
    "b76fdc99f671aa8a",
    "3f76d55beba56fd4",
    "663de5123b4493c1",
    "7bd7c3a2bc58ad68",
    "f6eb453ccf9d8328",
    "827cfbf2643c673e",
    "d4573a915a543a08",
    "5871301486b36121",
]


def gather(root):
    rows = []
    seen = set()
    total = 0
    for i, prefix in enumerate(DIGESTS):
        f = root / f"collect-{i:04d}.jsonl.gz"
        assert hashlib.sha256(f.read_bytes()).hexdigest().startswith(prefix)
        with gzip.open(f) as data:
            for raw in data:
                r = json.loads(raw)
                a = r["official_result"]
                total += int(a["success"])
                key = r["episode_id"]
                assert key not in seen
                seen.add(key)
                if (
                    a["variant"] != "libero"
                    or a["suite"] != "libero_goal"
                    or a["task_id"] not in TASKS
                ):
                    continue
                m = r["episode_metrics"]
                q = r["launch"]
                b = a["benchmark"]
                assert q["model"] == "gpt-6-astra" and q["effort"] == "high"
                assert r["episode"]["hide_end"] and not r["episode"]["task_note"]
                assert a["evaluated"] and not m["infrastructure_failure"]
                assert a["wait_steps"] == 10 and a["official_step_lim"] == 300
                assert a["steps_used"] == m["low_level_actions"]
                assert abs(a["steps_used"] / 20 - m["control_time_s"]) < 1e-7
                assert b["versions"]["mujoco"] == "3.2.3"
                assert b["protocol"]["dummy_action"] == [0.0] * 6 + [-1.0]
                assert {
                    v["camera"]: v["size"]
                    for v in b["protocol"]["agent_cameras"].values()
                } == {"agentview": [512, 512], "robot0_eye_in_hand": [512, 512]}
                timing = r["tool_timing"]
                durations = sum(v["duration_s"] for v in timing)
                assert 0 <= durations <= m["wall_duration_s"]
                assert all(v["duration_s"] >= 0 for v in timing)
                assert b["protocol"]["control_freq_hz"] == 20 and a["step_lim"] == (
                    300 if a["init_index"] < 6 else 600
                )
                if a["success"]:
                    assert a["first_success_step"] == a["steps_used"]
                else:
                    assert a["first_success_step"] is None
                assert (
                    m["wall_duration_s"] >= r["policy_finished"]["wall_duration_s"] > 0
                )
                rows.append(
                    {
                        "task": a["task_id"],
                        "case": a["init_index"],
                        "source_id": key,
                        "language": a["instruction"],
                        "ok": a["success"],
                        "steps": a["steps_used"],
                        "budget": a["step_lim"],
                        "first": a["first_success_step"],
                        "why": a["end_reason"],
                        "wall_s": round(m["wall_duration_s"], 6),
                        "model_process_s": round(
                            r["policy_finished"]["wall_duration_s"], 6
                        ),
                        "calls": m["tool_requests"],
                        "timed_events": len(timing),
                        "tool_seconds": round(durations, 3),
                        "remaining_seconds": round(m["wall_duration_s"] - durations, 6),
                        "arm": b["robot_start"]["arm_qpos_from_init_state"],
                        "task_digest": b["files"]["bddl_loaded_sha256"][:24],
                        "init_digest": b["files"]["init_sha256"][:24],
                    }
                )
    assert (len(seen), total) == (3300, 2424)
    return {
        "source": SOURCE,
        "credit": "Agent as Policy, Simulation Episodes. CC BY 4.0. Selected numeric records, rounded to 1 microsecond.",
        "rows": sorted(rows, key=lambda x: (x["task"], x["case"])),
    }


def describe(rows):
    def take(key, subset):
        return float(median(Decimal(str(x[key])) for x in subset))

    def motion(subset):
        return float(median(Decimal(x["steps"]) for x in subset) / 20)

    good = [x for x in rows if x["ok"]]
    return {
        "n": len(rows),
        "reached": len(good),
        "first_240": sum(x["steps"] <= 240 for x in good),
        "first_300": sum(x["steps"] <= 300 for x in good),
        "all_wall_s": take("wall_s", rows),
        "all_motion_s": motion(rows),
        "success_wall_s": take("wall_s", good),
        "success_policy_s": take("model_process_s", good),
        "success_motion_s": motion(good),
        "success_calls": take("calls", good),
        "success_timed_events": take("timed_events", good),
        "success_tool_sum_s": take("tool_seconds", good),
        "success_remainder_s": take("remaining_seconds", good),
        "success_min_s": min(x["wall_s"] for x in good),
        "success_max_s": max(x["wall_s"] for x in good),
        "seconds_total": round(sum(x["wall_s"] for x in rows), 6),
        "successful_seconds_total": round(sum(x["wall_s"] for x in good), 6),
        "minimum_wall_s": min(x["wall_s"] for x in rows),
    }


def check(rec):
    assert rec["source"] == SOURCE
    rows = rec["rows"]
    assert sorted((x["task"], x["case"]) for x in rows) == sorted(
        (t, j) for t in TASKS for j in range(10)
    )
    assert (
        len({x["init_digest"] for x in rows})
        == len({x["task_digest"] for x in rows})
        == 5
    )
    return {
        str(t): describe([x for x in rows if x["task"] == t or t == "all"])
        for t in (*TASKS, "all")
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("table", type=Path)
    p.add_argument("--collect", type=Path)
    a = p.parse_args()
    if a.collect:
        data = gather(a.collect)
        check(data)
        a.table.write_text(
            json.dumps(data, sort_keys=True, indent=1, allow_nan=False) + "\n"
        )
    print(
        json.dumps(
            check(json.loads(a.table.read_text())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
