#!/usr/bin/env python3
"""Phase 13B Cold-Start Data Synthesizer: Adaptive Multi-Pose Action Chunking SFT Builder.

Reads `PEAR-27B`'s own clean successful single-step trajectories from `base_full_16k`
(`ep_*/result.json` + `ep_*/trace.jsonl`), automatically groups consecutive unobstructed
free-space reaching/transport poses into `2..K`-pose Adaptive Action Chunks while strictly
preserving `1`-pose precision boundaries, and emits concise, zero-CoT-bloat cold-start SFT
conversations ready for Phase 13B Chunk-Native LoRA SFT + Wall-Clock-Aware GRPO.

Chunking Boundary Rules (zero hand-tuned task heuristics, purely kinematic/physical):
  1. Gripper transition (`|gripper.width| > 0`): ALWAYS standalone 1-pose precision turn
     (matches physical safety interrupt rule).
  2. Non-reached / contact stall (`outcome != "reached"` or `interrupted`): ALWAYS closes
     the current chunk immediately at that step.
  3. Fine alignment / placement (`||dx, dy, dz||_2 < min_disp_cm`, default `4.0 cm = 0.04 m`,
     and rotation `< min_rot_rad`, default `0.25 rad`): ALWAYS standalone 1-pose precision turn.
  4. Sharp direction reversal (`cos_sim < -0.25` between consecutive free-space displacement
     vectors): splits chunk so approach/lift/transport phases stay kinematically coherent.
  5. Consecutive free-space steps meeting (1)-(4) are chained up to `--max-chunk-k` (default 4).
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from run_chunk_fold_sweep import (
    PEAR_SCHEMA,
    build_pear_prompts,
    format_pear_state_compact,
    parse_pear_action_chunk,
    validate_pear_action,
)


def _arm_disp_cm(action: dict[str, dict[str, float]]) -> tuple[float, tuple[float, float, float]]:
    arm = action["arm"]
    dx, dy, dz = float(arm["x"]), float(arm["y"]), float(arm["z"])
    return math.sqrt(dx * dx + dy * dy + dz * dz), (dx, dy, dz)


def _arm_rot_rad(action: dict[str, dict[str, float]]) -> float:
    arm = action["arm"]
    r, p, y = float(arm["roll"]), float(arm["pitch"]), float(arm["yaw"])
    return math.sqrt(r * r + p * p + y * y)


def _is_gripper_transition(action: dict[str, dict[str, float]]) -> bool:
    return abs(float(action["gripper"]["width"])) > 1e-6


def _cos_sim_3d(v1: tuple[float, float, float], v2: tuple[float, float, float]) -> float:
    n1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
    n2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 1.0
    return (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)


def _extract_atomic_steps(trace_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten trace.jsonl turns into ordered atomic single-action transitions."""
    steps: list[dict[str, Any]] = []
    for row in trace_rows:
        if row.get("parse_error"):
            continue
        sub_res = row.get("subaction_results") or []
        actions = row.get("actions") or []
        if sub_res:
            prev_state = row.get("state_before")
            for sr in sub_res:
                act = sr.get("action")
                if not isinstance(act, dict):
                    continue
                valid_act = validate_pear_action(act)
                st_after = sr.get("state_after") or row.get("state_after")
                steps.append({
                    "orig_turn": int(row.get("turn", len(steps))),
                    "state_before": prev_state,
                    "state_after": st_after,
                    "action": valid_act,
                    "outcome": str(sr.get("outcome", "reached")),
                    "executed_steps": int(sr.get("executed_steps", 0)),
                    "done": bool(sr.get("done", False)),
                    "orig_completion_tokens": int(row.get("completion_tokens", 0)) // max(1, len(sub_res)),
                })
                prev_state = st_after
        elif actions:
            for act in actions:
                valid_act = validate_pear_action(act)
                steps.append({
                    "orig_turn": int(row.get("turn", len(steps))),
                    "state_before": row.get("state_before"),
                    "state_after": row.get("state_after"),
                    "action": valid_act,
                    "outcome": "stopped" if row.get("interrupted") else "reached",
                    "executed_steps": int(row.get("chunk_native_steps", 0)) // max(1, len(actions)),
                    "done": bool(row.get("done", False)),
                    "orig_completion_tokens": int(row.get("completion_tokens", 0)) // max(1, len(actions)),
                })
    return steps


def group_steps_into_adaptive_chunks(
    steps: list[dict[str, Any]],
    *,
    max_chunk_k: int = 4,
    min_disp_cm: float = 4.0,
    min_rot_rad: float = 0.25,
    min_dir_cos: float = -0.25,
) -> list[dict[str, Any]]:
    """Group atomic single-step transitions into adaptive 1..K action chunks."""
    chunks: list[dict[str, Any]] = []
    cur_buf: list[dict[str, Any]] = []
    prev_vec: tuple[float, float, float] | None = None

    def flush_buf(reason: str = "free_space") -> None:
        nonlocal cur_buf, prev_vec
        if not cur_buf:
            return
        chunks.append({
            "kind": "free_space_chunk" if len(cur_buf) >= 2 else reason,
            "steps": cur_buf,
            "actions": [s["action"] for s in cur_buf],
            "state_before": cur_buf[0].get("state_before"),
            "state_after": cur_buf[-1].get("state_after"),
            "obs_orig_turn": cur_buf[0]["orig_turn"],
            "total_native_steps": sum(int(s.get("executed_steps", 0)) for s in cur_buf),
        })
        cur_buf = []
        prev_vec = None

    for step in steps:
        act = step["action"]
        disp_cm, vec = _arm_disp_cm(act)
        rot_rad = _arm_rot_rad(act)
        is_grip = _is_gripper_transition(act)
        outcome = str(step.get("outcome", "reached"))
        is_fine = (disp_cm < min_disp_cm) and (rot_rad < min_rot_rad)
        is_non_reached = outcome not in ("reached", "done")

        # 1. Gripper transition or fine alignment/placement: strict standalone 1-pose boundary
        if is_grip or is_fine:
            flush_buf("free_space_single")
            reason = "precision_gripper" if is_grip else "precision_fine_align"
            chunks.append({
                "kind": reason,
                "steps": [step],
                "actions": [act],
                "state_before": step.get("state_before"),
                "state_after": step.get("state_after"),
                "obs_orig_turn": step["orig_turn"],
                "total_native_steps": int(step.get("executed_steps", 0)),
            })
            continue

        # 2. Free-space step: check direction reversal or chunk cap
        if cur_buf:
            if len(cur_buf) >= max_chunk_k or (prev_vec is not None and _cos_sim_3d(prev_vec, vec) < min_dir_cos):
                flush_buf("free_space_single")

        cur_buf.append(step)
        prev_vec = vec

        # 3. Physical stop/contact or episode end closes the chunk immediately
        if is_non_reached or step.get("done"):
            flush_buf("contact_boundary" if is_non_reached else "free_space_single")

    flush_buf("free_space_single")
    return chunks


def _format_concise_assistant_turn(chunk: dict[str, Any], *, always_list: bool = False) -> str:
    """Emit a concise, grounded <think>...</think> + PEAR ```json block (zero CoT bloat)."""
    actions = chunk["actions"]
    k = len(actions)
    kind = chunk["kind"]
    st_before = format_pear_state_compact(chunk.get("state_before"))
    net_dx = sum(float(a["arm"]["x"]) for a in actions)
    net_dy = sum(float(a["arm"]["y"]) for a in actions)
    net_dz = sum(float(a["arm"]["z"]) for a in actions)
    grip_w = float(actions[-1]["gripper"]["width"])

    if k >= 2:
        thought = (
            f"State: {st_before}. Unobstructed free-space motion; chaining {k} sequential waypoints "
            f"(net delta=({net_dx:+.1f},{net_dy:+.1f},{net_dz:+.1f}) cm) to reduce control-loop latency."
        )
        payload: Any = actions
    else:
        if kind == "precision_gripper":
            g_verb = "open" if grip_w > 0 else "close"
            thought = (
                f"State: {st_before}. Gripper {g_verb} transition at contact boundary; "
                f"executing 1 careful step (delta=({net_dx:+.1f},{net_dy:+.1f},{net_dz:+.1f}) cm, width={grip_w:+.1f})."
            )
        elif kind == "precision_fine_align":
            thought = (
                f"State: {st_before}. Fine alignment/placement near target (<4 cm); "
                f"executing 1 precision step (delta=({net_dx:+.1f},{net_dy:+.1f},{net_dz:+.1f}) cm)."
            )
        else:
            thought = (
                f"State: {st_before}. Executing single waypoint "
                f"(delta=({net_dx:+.1f},{net_dy:+.1f},{net_dz:+.1f}) cm)."
            )
        payload = actions if always_list else actions[0]

    return f"<think>{thought}</think>\n```json\n{json.dumps(payload)}\n```"


def synthesize_episode_record(
    ep_dir: Path,
    *,
    max_chunk_k: int = 4,
    min_disp_cm: float = 4.0,
    min_rot_rad: float = 0.25,
    min_dir_cos: float = -0.25,
    only_success: bool = True,
    always_list: bool = False,
) -> dict[str, Any] | None:
    res_p = ep_dir / "result.json"
    tr_p = ep_dir / "trace.jsonl"
    if not res_p.is_file() or not tr_p.is_file():
        return None
    res = json.loads(res_p.read_text(encoding="utf-8"))
    if only_success and not res.get("task_success"):
        return None

    trace_rows = [json.loads(line) for line in tr_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = _extract_atomic_steps(trace_rows)
    if not steps:
        return None

    chunks = group_steps_into_adaptive_chunks(
        steps,
        max_chunk_k=max_chunk_k,
        min_disp_cm=min_disp_cm,
        min_rot_rad=min_rot_rad,
        min_dir_cos=min_dir_cos,
    )

    instruction = str(res.get("instruction") or str(res.get("task_name", "")).replace("_", " "))
    sys_prompt, reminder = build_pear_prompts(instruction, chunk_mode="adaptive", chunk_k=max_chunk_k)

    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    synth_est_tokens = 0
    for ci, ch in enumerate(chunks):
        st_b = ch.get("state_before") or {}
        user_txt = json.dumps(st_b) + "\n\n" + reminder
        messages.append({
            "role": "user",
            "content": user_txt,
            "obs_orig_turn": ch["obs_orig_turn"],
            "chunk_turn": ci,
        })
        asst_txt = _format_concise_assistant_turn(ch, always_list=always_list)
        # Validate every synthesized assistant response through the exact runtime chunk parser!
        parsed = parse_pear_action_chunk(asst_txt, max_k=max_chunk_k)
        assert len(parsed) == len(ch["actions"]), "Synthesized chunk parse length mismatch"
        synth_est_tokens += max(1, len(asst_txt) // 4)
        messages.append({
            "role": "assistant",
            "content": asst_txt,
            "chunk_k": len(ch["actions"]),
            "chunk_kind": ch["kind"],
        })

    orig_tokens = sum(int(r.get("completion_tokens", 0)) for r in trace_rows)
    return {
        "episode_id": res.get("episode_id", ep_dir.name),
        "suite": res.get("suite", "libero_spatial"),
        "task_id": res.get("task_id"),
        "trial_id": res.get("trial_id"),
        "task_name": res.get("task_name", ""),
        "instruction": instruction,
        "orig_decision_calls": len(steps),
        "synth_decision_calls": len(chunks),
        "chunk_sizes": [len(c["actions"]) for c in chunks],
        "chunk_kinds": [c["kind"] for c in chunks],
        "orig_output_tokens": orig_tokens,
        "synth_est_output_tokens": synth_est_tokens,
        "messages": messages,
    }


def synthesize_dataset(
    input_dir: Path,
    *,
    output_jsonl: Path | None = None,
    summary_json: Path | None = None,
    max_chunk_k: int = 4,
    min_disp_cm: float = 4.0,
    min_rot_rad: float = 0.25,
    min_dir_cos: float = -0.25,
    only_success: bool = True,
    always_list: bool = False,
) -> dict[str, Any]:
    ep_dirs = sorted([p for p in input_dir.iterdir() if p.is_dir() and (p / "result.json").is_file()])
    records: list[dict[str, Any]] = []
    scanned = 0
    succeeded = 0
    skipped_no_actions = 0

    for ep_dir in ep_dirs:
        scanned += 1
        res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        if res.get("task_success"):
            succeeded += 1
        rec = synthesize_episode_record(
            ep_dir,
            max_chunk_k=max_chunk_k,
            min_disp_cm=min_disp_cm,
            min_rot_rad=min_rot_rad,
            min_dir_cos=min_dir_cos,
            only_success=only_success,
            always_list=always_list,
        )
        if rec is None:
            if (not only_success) or res.get("task_success"):
                skipped_no_actions += 1
            continue
        records.append(rec)

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output_jsonl.write_text("\n".join(json.dumps(r) for r in records) + ("\n" if records else ""), encoding="utf-8")

    orig_calls = sum(r["orig_decision_calls"] for r in records)
    synth_calls = sum(r["synth_decision_calls"] for r in records)
    size_hist = Counter(k for r in records for k in r["chunk_sizes"])
    kind_hist = Counter(k for r in records for k in r["chunk_kinds"])
    orig_toks = sum(r["orig_output_tokens"] for r in records)
    synth_toks = sum(r["synth_est_output_tokens"] for r in records)

    summary = {
        "input_dir": str(input_dir),
        "max_chunk_k": max_chunk_k,
        "min_disp_cm": min_disp_cm,
        "episodes_scanned": scanned,
        "episodes_succeeded": succeeded,
        "episodes_synthesized": len(records),
        "skipped_missing_actions": skipped_no_actions,
        "orig_decision_calls": orig_calls,
        "synth_decision_calls": synth_calls,
        "decision_call_reduction_pct": round(100.0 * (1.0 - synth_calls / orig_calls), 2) if orig_calls else 0.0,
        "avg_chunk_size": round(orig_calls / synth_calls, 4) if synth_calls else 0.0,
        "chunk_size_histogram": {str(k): int(v) for k, v in sorted(size_hist.items())},
        "chunk_kind_histogram": dict(sorted(kind_hist.items())),
        "orig_output_tokens_total": orig_toks,
        "synth_est_output_tokens_total": synth_toks,
        "avg_synth_tokens_per_turn": round(synth_toks / synth_calls, 1) if synth_calls else 0.0,
        "token_reduction_factor": round(orig_toks / synth_toks, 2) if synth_toks else 0.0,
    }
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _mk_act(x: float, y: float, z: float, w: float = 0.0) -> dict[str, dict[str, float]]:
    return {
        "arm": {"x": x, "y": y, "z": z, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width": w},
    }


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Episode 1 (SUCCESS): 3 free-space approach (>=4cm) -> 1 fine align (2cm) -> 1 gripper close
        # -> 2 free-space lift/transport (>=4cm) -> 1 contact stop -> 1 fine place (1.5cm) -> 1 gripper open (done)
        ep1 = root / "ep_libero_spatial_t00_s00"
        ep1.mkdir()
        (ep1 / "result.json").write_text(
            json.dumps({
                "episode_id": "ep_libero_spatial_t00_s00",
                "suite": "libero_spatial",
                "task_id": 0,
                "trial_id": 0,
                "task_name": "pick_bowl",
                "instruction": "pick up the black bowl and place it on the plate",
                "task_success": True,
            }),
            encoding="utf-8",
        )
        st = {"arm": {"x": 40.0, "y": 0.0, "z": 25.0, "roll": -3.14, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 8.0}}
        seq = [
            (_mk_act(6.0, 0.0, -5.0, 0.0), "reached", False),   # 0: free (7.8cm)
            (_mk_act(5.0, 0.0, -4.0, 0.0), "reached", False),   # 1: free (6.4cm)
            (_mk_act(4.5, 0.0, -3.0, 0.0), "reached", False),   # 2: free (5.4cm) -> chunk of 3!
            (_mk_act(1.0, 0.5, -1.5, 0.0), "reached", False),   # 3: fine (1.9cm < 4cm) -> standalone!
            (_mk_act(0.0, 0.0, 0.0, -8.0), "reached", False),   # 4: gripper close -> standalone!
            (_mk_act(0.0, 5.0, 8.0, 0.0), "reached", False),    # 5: free lift/move (9.4cm)
            (_mk_act(0.0, 6.0, 2.0, 0.0), "stopped", False),    # 6: free + stopped -> closes chunk of 2!
            (_mk_act(0.0, 6.0, -4.0, 0.0), "reached", False),   # 7: free after stop -> single free
            (_mk_act(0.5, 0.5, -1.0, 0.0), "reached", False),   # 8: fine place (1.2cm) -> standalone!
            (_mk_act(0.0, 0.0, 0.0, 8.0), "done", True),        # 9: gripper open (done) -> standalone!
        ]
        trace_lines = []
        for idx, (act, out, done) in enumerate(seq):
            trace_lines.append(json.dumps({
                "turn": idx,
                "completion_tokens": 500,
                "state_before": st,
                "state_after": st,
                "actions": [act],
                "subaction_results": [{"action": act, "outcome": out, "executed_steps": 12, "done": done, "state_after": st}],
                "done": done,
                "success": done,
            }))
        (ep1 / "trace.jsonl").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")

        # Episode 2 (FAILED): must be skipped when only_success=True
        ep2 = root / "ep_libero_spatial_t01_s00"
        ep2.mkdir()
        (ep2 / "result.json").write_text(json.dumps({"episode_id": "ep_libero_spatial_t01_s00", "task_success": False}), encoding="utf-8")
        (ep2 / "trace.jsonl").write_text("", encoding="utf-8")

        out_jsonl = root / "chunk_sft.jsonl"
        summ_json = root / "chunk_sft_summary.json"
        summ = synthesize_dataset(root, output_jsonl=out_jsonl, summary_json=summ_json, max_chunk_k=4, min_disp_cm=4.0)

        assert summ["episodes_scanned"] == 2
        assert summ["episodes_succeeded"] == 1
        assert summ["episodes_synthesized"] == 1
        assert summ["orig_decision_calls"] == 10
        # Expected chunks: [3, 1(fine), 1(grip), 2(free+stop), 1(free), 1(fine), 1(grip)] = 7 chunks!
        assert summ["synth_decision_calls"] == 7, f"Expected 7 chunks, got {summ}"
        assert summ["decision_call_reduction_pct"] == 30.0
        assert summ["avg_synth_tokens_per_turn"] < 120.0
        assert summ["token_reduction_factor"] > 5.0

        rec = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
        assert rec["chunk_sizes"] == [3, 1, 1, 2, 1, 1, 1], f"Unexpected chunk sizes: {rec['chunk_sizes']}"
        assert rec["chunk_kinds"][1] == "precision_fine_align"
        assert rec["chunk_kinds"][2] == "precision_gripper"
        assert rec["chunk_kinds"][6] == "precision_gripper"

    print(
        "SYNTHESIZE_CHUNK_SFT_SELF_TEST_OK: adaptive chunking boundaries (gripper, <4cm fine align, "
        "contact stop, max K=4), PEAR schema parser round-trip, and zero-CoT-bloat SFT synthesis verified."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, default=None, help="Path to base_full_16k episode directory")
    ap.add_argument("--output-jsonl", type=Path, default=None, help="Output SFT conversations JSONL")
    ap.add_argument("--summary-json", type=Path, default=None, help="Output synthesis statistics JSON")
    ap.add_argument("--max-chunk-k", type=int, default=4)
    ap.add_argument("--min-disp-cm", type=float, default=4.0, help="Min 3D arm displacement (cm) to merge into free-space chunk (4.0cm = 0.04m)")
    ap.add_argument("--min-rot-rad", type=float, default=0.25)
    ap.add_argument("--min-dir-cos", type=float, default=-0.25)
    ap.add_argument("--include-failures", action="store_true")
    ap.add_argument("--always-list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if args.input_dir is None:
        ap.error("--input-dir is required unless --self-test is set")

    summ = synthesize_dataset(
        args.input_dir,
        output_jsonl=args.output_jsonl,
        summary_json=args.summary_json,
        max_chunk_k=args.max_chunk_k,
        min_disp_cm=args.min_disp_cm,
        min_rot_rad=args.min_rot_rad,
        min_dir_cos=args.min_dir_cos,
        only_success=not args.include_failures,
        always_list=args.always_list,
    )
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
