"""Twenty same-scene GPT-6 Astra trials from public LIBERO records (CC BY 4.0).
No messages, hidden states, actions, user identifiers or tool outputs in the export.
"""

import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path

from astra_source import DIGESTS, SOURCE

CASES = [
    ("soup", "02", "put both the alphabet soup and the tomato sauce in the basket"),
    ("butter", "16", "put both the cream cheese box and the butter in the basket"),
]


def tasks(world):
    return [
        {
            "split": "official",
            "case": k + 10 * i,
            "pair": 0,
            "world": w,
            "layout": 25000 + i * 100 + k,
            "index": k,
            "code": c,
            "question": lang,
            "direct": lang,
        }
        for i, (w, c, lang) in enumerate(CASES)
        if w == world
        for k in range(10)
    ]


def collect(root):
    rows = []
    for j, prefix in enumerate(DIGESTS):
        path = root / f"collect-{j:04d}.jsonl.gz"
        assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(prefix)
        with gzip.open(path) as data:
            for line in data:
                r = json.loads(line)
                a = r["official_result"]
                if (
                    a["suite"] != "libero_10"
                    or a["variant"] != "libero"
                    or a["task_id"] not in (0, 1)
                ):
                    continue
                i = a["task_id"]
                key = a["init_index"]
                w, code, instruction = CASES[i]
                assert a["instruction"] == instruction and a["evaluated"]
                assert a["wait_steps"] == 10 and a["official_step_lim"] == 520
                assert a["step_lim"] == (520 if key < 6 else 1040)
                m = r["episode_metrics"]
                assert not m["infrastructure_failure"]
                assert (
                    r["launch"]["model"] == "gpt-6-astra"
                    and r["launch"]["effort"] == "high"
                )
                assert r["episode"]["hide_end"] and not r["episode"]["task_note"]
                b = a["benchmark"]
                assert (
                    b["versions"]["mujoco"] == "3.2.3"
                    and b["protocol"]["control_freq_hz"] == 20
                )
                assert b["protocol"]["dummy_action"] == [0.0] * 6 + [-1.0]
                assert {
                    v["camera"]: v["size"]
                    for v in b["protocol"]["agent_cameras"].values()
                } == {"agentview": [512, 512], "robot0_eye_in_hand": [512, 512]}
                n = a["steps_used"]
                assert (
                    n == m["low_level_actions"]
                    and abs(n / 20 - m["control_time_s"]) < 1e-7
                ), (n, m["low_level_actions"], m["control_time_s"])
                assert not a["success"] or n == a["first_success_step"]
                assert a["success"] or a["first_success_step"] is None
                assert (
                    0 < r["policy_finished"]["wall_duration_s"] <= m["wall_duration_s"]
                )
                rows.append(
                    {
                        "task": i,
                        "index": key,
                        "world": w,
                        "code": code,
                        "source_id": r["episode_id"],
                        "budget": a["step_lim"],
                        "first": a["first_success_step"],
                        "ok": a["success"],
                        "within520": a["success"] and n <= 520,
                        "steps": n,
                        "wall_s": round(m["wall_duration_s"], 6),
                        "physical_s": n / 20,
                        "calls": m["tool_requests"],
                        "arm": b["robot_start"]["arm_qpos_from_init_state"],
                        "task_digest": b["files"]["bddl_loaded_sha256"][:24],
                        "init_digest": b["files"]["init_sha256"][:24],
                    }
                )
    rows.sort(key=lambda x: (x["task"], x["index"]))
    assert [(x["task"], x["index"]) for x in rows] == [
        (i, j) for i in range(2) for j in range(10)
    ]
    return {
        "source": SOURCE,
        "attribution": "Agent as Policy, simulation episodes",
        "license": "CC BY 4.0",
        "changes": "Selected episode timing and official outcomes, added common 520 step cutoff.",
        "model": "gpt-6-astra",
        "effort": "high",
        "runs": rows,
    }


def summarize(rows):
    def counts(u):
        keep = [r for r in u if r["ok"]]
        return {
            "n": len(u),
            "any_budget": len(keep),
            "within520": sum(r["within520"] for r in u),
            "wall_success_s": statistics.median(r["wall_s"] for r in keep),
            "wall_success_520_s": statistics.median(
                r["wall_s"] for r in keep if r["within520"]
            ),
            "physical_success_s": statistics.median(r["physical_s"] for r in keep),
            "median_calls": statistics.median(r["calls"] for r in keep),
            "total_wall_s": round(sum(r["wall_s"] for r in u), 6),
        }

    return {
        w: counts([r for r in rows if w == "all" or r["world"] == w])
        for w in ["soup", "butter", "all"]
    }


def verify(info, root):
    """Check benchmark files and each saved state. Never loads a model."""
    import numpy as np
    from bag_world import official
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    for i, (world, _, text) in enumerate(CASES):
        task = Path(suite.get_task_bddl_file_path(i))
        init = (
            task.parents[2] / "init_files" / "libero_10" / (task.stem + ".pruned_init")
        )
        cases = official(suite, i)
        assert suite.get_task(i).language == text
        selected = [x for x in info["runs"] if x["task"] == i]
        assert {x["index"] for x in selected} == set(range(10)) and len(selected) == 10
        for x in selected:
            assert x["world"] == world
            for k, p in [("task_digest", task), ("init_digest", init)]:
                assert hashlib.sha256(p.read_bytes()).hexdigest()[:24] == x[k]
            v = cases[x["index"]]
            np.testing.assert_allclose(v[1:8], x["arm"], atol=0.00000051, rtol=0)
            for name in (
                "nativepi/raw",
                "nativeo/run",
                "nativeqoff/run",
                "nativem/run",
            ):
                path = root / name / str(25000 + 100 * i + x["index"]) / "0.npz"
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["init"], v)
        print("checked", world, len(selected))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--collect", type=Path)
    p.add_argument("--tasks", type=Path)
    p.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.collect:
        a.file.write_text(
            json.dumps(collect(a.collect), indent=2, ensure_ascii=False) + "\n"
        )
    info = json.loads(a.file.read_bytes())
    print(json.dumps(summarize(info["runs"]), indent=2))
    if a.verify:
        verify(info, a.verify)
    if a.tasks:
        a.tasks.mkdir(exist_ok=True, parents=True)
        for w, _, _ in CASES:
            (a.tasks / f"official-{w}.json").write_text(
                json.dumps(tasks(w), indent=2) + "\n"
            )
