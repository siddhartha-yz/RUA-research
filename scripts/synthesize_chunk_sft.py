#!/usr/bin/env python3
"""Phase 14 Multimodal Cold-Start Data Synthesizer: Adaptive Chunk + Block-Periodic Folding SFT Builder.

Reads `PEAR-27B`'s own clean successful trajectories across one or more sharded collection
directories (`--input-dirs` / repeatable `--input-dir` / glob patterns), detects per-turn RGB
images (`trace.jsonl` `row["images"]`, `result.json` `turns[i]["images"]`, or
`<shard_dir>/frames/<ep_id>/tNNN_{agentview,wrist}.png`), verifies EVERY referenced PNG exists
and is non-empty on disk (`missing_images == 0`), enforces strict zero-oracle-leak verification
(`oracle_leaks == 0`), groups consecutive unobstructed free-space poses into `2..K`-pose Adaptive
Action Chunks, and emits **Block-Periodic-Folded (`[init + last W=2]`, period `M=4`)** multimodal
SFT JSONL samples usable by BOTH `PEAR-27B` (`Qwen3_5`) and `Qwen4-35B-A3B` (`Qwen4Moe`).

Chunking Boundary Rules (purely kinematic/physical, zero task-specific heuristics):
  1. Gripper transition (`|gripper.width| > 0`): ALWAYS standalone 1-pose precision turn.
  2. Non-reached / contact stall (`outcome != "reached"` or `interrupted`): ALWAYS closes chunk.
  3. Fine alignment / placement (`||dx, dy, dz||_2 < min_disp_cm`, default `4.0 cm = 0.04 m`,
     and rotation `< min_rot_rad`, default `0.25 rad`): ALWAYS standalone 1-pose precision turn.
  4. Sharp direction reversal (`cos_sim < -0.25`): splits chunk for kinematic coherence.
  5. Consecutive free-space steps meeting (1)-(4) chain up to `--max-chunk-k` (default 4).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from run_chunk_fold_sweep import (
    VisualFoldTracker,
    build_pear_prompts,
    format_pear_chunk_compact,
    format_pear_state_compact,
    parse_pear_action_chunk,
    validate_pear_action,
)

BOILERPLATE_SENTENCE_RE = re.compile(
    r"(?:"
    r"^\s*let me understand the task\b|"
    r"^\s*task\s*:\s*[\"']|"
    r"the robot'?s base is at the top of|"
    r"\+x points toward\b|"
    r"\+y points (?:to|toward)\b|"
    r"with the gripper pointing straight down at yaw 0|"
    r"^\s*first,\s*let'?s (?:check|look at|understand|analyze)\b|"
    r"^\s*let'?s (?:analyze|understand|review) the (?:task|current state|observation|coordinate)\b"
    r")",
    re.IGNORECASE,
)
ORACLE_TERM_RE = re.compile(r"task_success|task objective is already complete", re.IGNORECASE)
HAS_X_OFFSET_RE = re.compile(r"\bx[_ ]?offset\b|\bdelta[_ ]?x\b|\bΔx\b", re.IGNORECASE)
HAS_Y_OFFSET_RE = re.compile(r"\by[_ ]?offset\b|\bdelta[_ ]?y\b|\bΔy\b", re.IGNORECASE)


def extract_grounded_visual_sentences(raw_excerpt: str, *, max_words: int = 180) -> str:
    """Grounded CoT v2: strip Turn-0/axis boilerplate and preserve FULL complete pinhole x/y visual grounding.

    - Strips boilerplate lines (`Let me understand the task...`, `+x points toward...`, duplicate `Task: "..."`).
    - Drops any incomplete trailing fragment when `reasoning_excerpt` hit the char-800 cap mid-sentence.
    - Preserves complete sentences and object-layout bullets in original narrative order up to `max_words`
      (default 180 words — never truncates `y_offset` after `x_offset`!).
    - Strips any forbidden oracle terminology.
    """
    text = (raw_excerpt or "").replace("<think>", " ").replace("</think>", " ").strip()
    if not text:
        return ""

    # Strip incomplete truncated tail when excerpt hit 800-char cap without sentence-ending punctuation
    if len(raw_excerpt) >= 790 and text[-1] not in ".!?)":
        last_end = max(text.rfind(". "), text.rfind(".\n"), text.rfind("! "), text.rfind("? "), text.rfind("\n"))
        if last_end > 40:
            text = text[: last_end + 1].strip()

    # Split into clean narrative clauses/sentences & object-layout bullets
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    kept_clauses: list[str] = []
    for ln in raw_lines:
        if ORACLE_TERM_RE.search(ln):
            continue
        if ln.startswith(("-", "*", "•")):
            cleaned = re.sub(r"^[-*•]\s*", "", ln).strip()
            if len(cleaned) < 8 or BOILERPLATE_SENTENCE_RE.search(cleaned):
                continue
            if cleaned[-1] not in ".!?)":
                cleaned += "."
            kept_clauses.append(cleaned)
        else:
            # Remove leading camera-header boilerplate if followed by useful scene description
            for sent in re.split(r"(?<=[.!?])\s+", ln):
                s = sent.strip()
                if len(s) < 10 or ORACLE_TERM_RE.search(s) or BOILERPLATE_SENTENCE_RE.search(s):
                    continue
                kept_clauses.append(s)

    if not kept_clauses:
        return ""

    # Keep complete clauses in exact original narrative order up to max_words (preserving BOTH x and y math!)
    chosen: list[str] = []
    used_words = 0
    seen_norm: set[str] = set()
    for clause in kept_clauses:
        norm = re.sub(r"\W+", " ", clause.lower()).strip()
        if not norm or norm in seen_norm:
            continue
        w_cnt = len(clause.split())
        if used_words + w_cnt > max_words:
            if not chosen:
                chosen.append(" ".join(clause.split()[:max_words]).rstrip(",;:") + ".")
            break
        seen_norm.add(norm)
        chosen.append(clause)
        used_words += w_cnt

    return " ".join(chosen).strip()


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


def _resolve_turn_images(
    ep_dir: Path,
    ep_id: str,
    orig_turn: int,
    row_images: list[str] | None,
    result_turns_map: dict[int, list[str]],
) -> tuple[list[str], int]:
    """Resolve turn PNGs to verified absolute paths; returns `(abs_paths, missing_count)`."""
    shard_root = ep_dir.parent
    raw_rels = list(row_images or []) or list(result_turns_map.get(orig_turn) or [])
    if not raw_rels:
        # Fallback check for standard `<shard_root>/frames/<ep_id>/tNNN_{agentview,wrist}.png`
        cand = [
            shard_root / "frames" / ep_id / f"t{orig_turn:03d}_agentview.png",
            shard_root / "frames" / ep_id / f"t{orig_turn:03d}_wrist.png",
        ]
        if all(p.is_file() and p.stat().st_size > 0 for p in cand):
            return [str(p.resolve()) for p in cand], 0
        return [], 0

    abs_paths: list[str] = []
    missing = 0
    for rel in raw_rels:
        p = Path(rel)
        if not p.is_absolute():
            p = shard_root / rel
        if p.is_file() and p.stat().st_size > 0:
            abs_paths.append(str(p.resolve()))
        else:
            missing += 1
    return abs_paths, missing


def _extract_atomic_steps(
    trace_rows: list[dict[str, Any]],
    ep_dir: Path,
    ep_id: str,
    result_turns_map: dict[int, list[str]],
) -> tuple[list[dict[str, Any]], int]:
    """Flatten trace.jsonl turns into ordered atomic single-action transitions with resolved PNGs."""
    steps: list[dict[str, Any]] = []
    missing_images = 0
    for row in trace_rows:
        if row.get("parse_error"):
            continue
        orig_turn = int(row.get("turn", len(steps)))
        turn_imgs, miss = _resolve_turn_images(ep_dir, ep_id, orig_turn, row.get("images"), result_turns_map)
        missing_images += miss

        sub_res = row.get("subaction_results") or []
        actions = row.get("actions") or []
        if sub_res:
            prev_state = row.get("state_before")
            for s_i, sr in enumerate(sub_res):
                act = sr.get("action")
                if not isinstance(act, dict):
                    continue
                valid_act = validate_pear_action(act)
                st_after = sr.get("state_after") or row.get("state_after")
                steps.append({
                    "orig_turn": orig_turn,
                    "state_before": prev_state,
                    "state_after": st_after,
                    "action": valid_act,
                    "outcome": str(sr.get("outcome", "reached")),
                    "executed_steps": int(sr.get("executed_steps", 0)),
                    "done": bool(sr.get("done", False)),
                    "images": list(turn_imgs) if s_i == 0 else [],
                    "reasoning_excerpt": str(row.get("reasoning_excerpt") or "") if s_i == 0 else "",
                    "orig_completion_tokens": int(row.get("completion_tokens", 0)) // max(1, len(sub_res)),
                })
                prev_state = st_after
        elif actions:
            for s_i, act in enumerate(actions):
                valid_act = validate_pear_action(act)
                steps.append({
                    "orig_turn": orig_turn,
                    "state_before": row.get("state_before"),
                    "state_after": row.get("state_after"),
                    "action": valid_act,
                    "outcome": "stopped" if row.get("interrupted") else "reached",
                    "executed_steps": int(row.get("chunk_native_steps", 0)) // max(1, len(actions)),
                    "done": bool(row.get("done", False)),
                    "images": list(turn_imgs) if s_i == 0 else [],
                    "reasoning_excerpt": str(row.get("reasoning_excerpt") or "") if s_i == 0 else "",
                    "orig_completion_tokens": int(row.get("completion_tokens", 0)) // max(1, len(actions)),
                })
    return steps, missing_images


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
            "images": list(cur_buf[0].get("images") or []),
            "reasoning_excerpt": str(cur_buf[0].get("reasoning_excerpt") or ""),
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

        if is_grip or is_fine:
            flush_buf("free_space_single")
            reason = "precision_gripper" if is_grip else "precision_fine_align"
            chunks.append({
                "kind": reason,
                "steps": [step],
                "actions": [act],
                "state_before": step.get("state_before"),
                "state_after": step.get("state_after"),
                "images": list(step.get("images") or []),
                "reasoning_excerpt": str(step.get("reasoning_excerpt") or ""),
                "obs_orig_turn": step["orig_turn"],
                "total_native_steps": int(step.get("executed_steps", 0)),
            })
            continue

        if cur_buf:
            if len(cur_buf) >= max_chunk_k or (prev_vec is not None and _cos_sim_3d(prev_vec, vec) < min_dir_cos):
                flush_buf("free_space_single")

        cur_buf.append(step)
        prev_vec = vec

        if is_non_reached or step.get("done"):
            flush_buf("contact_boundary" if is_non_reached else "free_space_single")

    flush_buf("free_space_single")
    return chunks


def _classify_chunk_phase(net_dx: float, net_dy: float, net_dz: float, grip_w: float, kind: str) -> tuple[str, str]:
    """Classify kinematic phase & gripper command strictly from executed chunk (zero-oracle)."""
    if grip_w < -1e-6:
        return "close", "grasp"
    if grip_w > 1e-6:
        return "open", "release"
    xy_disp = math.sqrt(net_dx * net_dx + net_dy * net_dy)
    if net_dz <= -5.0 and xy_disp < 4.0:
        return "hold", "aligned->descend"
    if net_dz >= 5.0:
        return "hold", "lift/transport"
    if xy_disp >= 4.0:
        return "hold", "align/transport"
    if kind == "precision_fine_align":
        return "hold", "fine-align"
    return "hold", "approach"


def _format_concise_assistant_turn(
    chunk: dict[str, Any],
    *,
    cot_mode: str = "grounded",
    max_grounded_words: int = 180,
    always_list: bool = False,
) -> tuple[str, bool]:
    """Emit a Grounded CoT v2 <think>...</think> + PEAR ```json block; returns `(text, used_grounded_cot)`."""
    actions = chunk["actions"]
    k = len(actions)
    kind = chunk["kind"]
    st_before = format_pear_state_compact(chunk.get("state_before"))
    net_dx = sum(float(a["arm"]["x"]) for a in actions)
    net_dy = sum(float(a["arm"]["y"]) for a in actions)
    net_dz = sum(float(a["arm"]["z"]) for a in actions)
    grip_w = float(actions[-1]["gripper"]["width"])
    g_str, phase = _classify_chunk_phase(net_dx, net_dy, net_dz, grip_w, kind)

    payload: Any = actions if (k >= 2 or always_list) else actions[0]
    plan_line = (
        f"State: {st_before}. "
        f"Plan: chunk_k={k}, net Δ=({net_dx:+.1f}, {net_dy:+.1f}, {net_dz:+.1f}) cm, "
        f"gripper={g_str}, phase={phase}."
    )

    used_grounded = False
    if cot_mode == "grounded":
        visual_cue = extract_grounded_visual_sentences(
            str(chunk.get("reasoning_excerpt") or ""),
            max_words=max_grounded_words,
        )
        if visual_cue:
            # If raw 800-char excerpt stopped after x_offset without y_offset, add explicit full 3D target anchor
            if HAS_X_OFFSET_RE.search(visual_cue) and not HAS_Y_OFFSET_RE.search(visual_cue):
                plan_line = (
                    f"Full target offset: Δx={net_dx:+.1f} cm, Δy={net_dy:+.1f} cm, Δz={net_dz:+.1f} cm. "
                    + plan_line
                )
            thought = f"{visual_cue} {plan_line}"
            used_grounded = True
        else:
            thought = plan_line
    else:
        thought = plan_line

    return f"<think>{thought}</think>\n```json\n{json.dumps(payload)}\n```", used_grounded


def _make_multimodal_user_msg(
    state: dict[str, dict[str, float]] | None,
    images: list[str],
    *,
    reminder: str,
    turn_idx: int,
    prev_chunk_summary: str,
) -> dict[str, Any]:
    text = json.dumps(state or {}) + "\n\n" + reminder
    fold_summary = (
        f"[Folded Turn {turn_idx}: executed {prev_chunk_summary}, "
        f"resulting {format_pear_state_compact(state)}]"
    )
    if not images:
        return {
            "role": "user",
            "content": text,
            "_is_visual_obs": True,
            "_obs_turn": turn_idx,
            "_fold_summary": fold_summary,
        }

    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
    cam_names = ("agentview", "wrist") if len(images) == 2 else tuple(f"cam{i}" for i in range(len(images)))
    for cam, img_path in zip(cam_names, images):
        blocks.append({"type": "text", "text": f"[{cam}]"})
        blocks.append({"type": "image_url", "image_url": {"url": img_path}, "image": img_path})
    return {
        "role": "user",
        "content": blocks,
        "_is_visual_obs": True,
        "_obs_turn": turn_idx,
        "_fold_summary": fold_summary,
    }


def _collect_message_images_and_check_leaks(messages: list[dict[str, Any]]) -> tuple[list[str], int]:
    """Extract ordered image paths from clean messages and count any forbidden `task_success` leaks."""
    imgs: list[str] = []
    leaks = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            if "task_success" in c.lower():
                leaks += 1
        elif isinstance(c, list):
            for blk in c:
                if not isinstance(blk, dict):
                    continue
                if blk.get("type") == "text":
                    if "task_success" in str(blk.get("text", "")).lower():
                        leaks += 1
                elif blk.get("type") in ("image_url", "image"):
                    p = blk.get("image") or (blk.get("image_url") or {}).get("url")
                    if p:
                        imgs.append(str(p))
    return imgs, leaks


def _normalize_messages_for_vlm(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce clean OpenAI/HF-VLM messages (`{"type": "image", "image": abs_path}` for images)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            new_c: list[dict[str, Any]] = []
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") in ("image_url", "image"):
                    p = blk.get("image") or (blk.get("image_url") or {}).get("url")
                    new_c.append({"type": "image", "image": str(p)})
                else:
                    new_c.append(blk)
            out.append({"role": m["role"], "content": new_c})
        else:
            out.append({"role": m["role"], "content": c})
    return out


def synthesize_episode_samples(
    ep_dir: Path,
    *,
    max_chunk_k: int = 4,
    min_disp_cm: float = 4.0,
    min_rot_rad: float = 0.25,
    min_dir_cos: float = -0.25,
    visual_window: int = 2,
    fold_mode: str = "periodic",
    fold_period: int = 4,
    sample_granularity: str = "turn",
    cot_mode: str = "grounded",
    max_grounded_words: int = 180,
    only_success: bool = True,
    always_list: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int]:
    """Synthesize Block-Periodic-Folded multimodal SFT samples from one episode directory."""
    res_p = ep_dir / "result.json"
    tr_p = ep_dir / "trace.jsonl"
    if not res_p.is_file() or not tr_p.is_file():
        return None, [], 0
    res = json.loads(res_p.read_text(encoding="utf-8"))
    if only_success and not res.get("task_success"):
        return None, [], 0

    ep_id = str(res.get("episode_id") or ep_dir.name)
    result_turns_map: dict[int, list[str]] = {}
    for tr_meta in (res.get("turns") or []):
        if isinstance(tr_meta, dict) and tr_meta.get("images"):
            result_turns_map[int(tr_meta["turn"])] = list(tr_meta["images"])

    trace_rows = [json.loads(line) for line in tr_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps, missing_imgs = _extract_atomic_steps(trace_rows, ep_dir, ep_id, result_turns_map)
    if not steps:
        return None, [], missing_imgs

    chunks = group_steps_into_adaptive_chunks(
        steps,
        max_chunk_k=max_chunk_k,
        min_disp_cm=min_disp_cm,
        min_rot_rad=min_rot_rad,
        min_dir_cos=min_dir_cos,
    )

    instruction = str(res.get("instruction") or str(res.get("task_name", "")).replace("_", " "))
    sys_prompt, reminder = build_pear_prompts(instruction, chunk_mode="adaptive", chunk_k=max_chunk_k)

    raw_history: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    folder = VisualFoldTracker(visual_window=visual_window, fold_mode=fold_mode, fold_period=fold_period)

    samples: list[dict[str, Any]] = []
    synth_est_tokens = 0
    total_leaks = 0
    grounded_turns = 0
    has_any_images = any(bool(ch["images"]) for ch in chunks)
    prev_summary = "init"

    for ci, ch in enumerate(chunks):
        user_msg = _make_multimodal_user_msg(
            ch.get("state_before"),
            ch["images"],
            reminder=reminder,
            turn_idx=ci,
            prev_chunk_summary=prev_summary,
        )
        raw_history.append(user_msg)

        # Apply exact Block-Periodic KV-Friendly Folding BEFORE emitting this decision turn!
        folded_prefix, imgs_kept, prefix_mutated = folder.apply(raw_history)

        asst_txt, used_grounded = _format_concise_assistant_turn(
            ch,
            cot_mode=cot_mode,
            max_grounded_words=max_grounded_words,
            always_list=always_list,
        )
        if used_grounded:
            grounded_turns += 1
        parsed = parse_pear_action_chunk(asst_txt, max_k=max_chunk_k)
        assert len(parsed) == len(ch["actions"]), "Synthesized chunk parse length mismatch"
        synth_est_tokens += max(1, len(asst_txt) // 4)

        asst_msg = {"role": "assistant", "content": asst_txt}
        raw_history.append(asst_msg)
        prev_summary = format_pear_chunk_compact([
            {"action": s["action"], "outcome": s.get("outcome", "reached")} for s in ch["steps"]
        ])

        if sample_granularity == "turn":
            turn_msgs = _normalize_messages_for_vlm(folded_prefix + [asst_msg])
            img_list, leaks = _collect_message_images_and_check_leaks(turn_msgs)
            total_leaks += leaks
            samples.append({
                "sample_id": f"{ep_id}_c{ci:02d}",
                "episode_id": ep_id,
                "suite": res.get("suite", "libero_spatial"),
                "task_id": res.get("task_id"),
                "trial_id": res.get("trial_id"),
                "task_name": res.get("task_name", ""),
                "instruction": instruction,
                "chunk_turn": ci,
                "obs_orig_turn": ch["obs_orig_turn"],
                "chunk_k": len(ch["actions"]),
                "chunk_kind": ch["kind"],
                "visual_window": visual_window,
                "fold_mode": fold_mode,
                "fold_period": fold_period,
                "folded_cutoff": folder.folded_cutoff,
                "prefix_mutated": prefix_mutated,
                "num_images": len(img_list),
                "images": img_list,
                "messages": turn_msgs,
            })

    if sample_granularity == "episode":
        ep_msgs = _normalize_messages_for_vlm([
            {k: v for k, v in m.items() if not k.startswith("_")} for m in raw_history
        ])
        img_list, leaks = _collect_message_images_and_check_leaks(ep_msgs)
        total_leaks += leaks
        samples.append({
            "sample_id": ep_id,
            "episode_id": ep_id,
            "suite": res.get("suite", "libero_spatial"),
            "task_id": res.get("task_id"),
            "trial_id": res.get("trial_id"),
            "task_name": res.get("task_name", ""),
            "instruction": instruction,
            "orig_decision_calls": len(steps),
            "synth_decision_calls": len(chunks),
            "chunk_sizes": [len(c["actions"]) for c in chunks],
            "chunk_kinds": [c["kind"] for c in chunks],
            "num_images": len(img_list),
            "images": img_list,
            "messages": ep_msgs,
        })

    orig_tokens = sum(int(r.get("completion_tokens", 0)) for r in trace_rows)
    ep_meta = {
        "episode_id": ep_id,
        "orig_decision_calls": len(steps),
        "synth_decision_calls": len(chunks),
        "chunk_sizes": [len(c["actions"]) for c in chunks],
        "chunk_kinds": [c["kind"] for c in chunks],
        "orig_output_tokens": orig_tokens,
        "synth_est_output_tokens": synth_est_tokens,
        "grounded_turns": grounded_turns,
        "multimodal": has_any_images,
        "oracle_leaks": total_leaks,
    }
    return ep_meta, samples, missing_imgs


def resolve_input_dirs(raw_dirs: list[str]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for entry in raw_dirs:
        for tok in entry.split(","):
            s = tok.strip()
            if not s:
                continue
            matches = sorted(glob.glob(s)) if any(c in s for c in "*?[") else [s]
            for m in matches:
                p = Path(m).resolve()
                if p.is_dir() and p not in seen:
                    seen.add(p)
                    resolved.append(p)
    return resolved


def synthesize_dataset(
    input_dirs: list[Path],
    *,
    output_jsonl: Path | None = None,
    summary_json: Path | None = None,
    max_chunk_k: int = 4,
    min_disp_cm: float = 4.0,
    min_rot_rad: float = 0.25,
    min_dir_cos: float = -0.25,
    visual_window: int = 2,
    fold_mode: str = "periodic",
    fold_period: int = 4,
    sample_granularity: str = "turn",
    cot_mode: str = "grounded",
    max_grounded_words: int = 180,
    only_success: bool = True,
    always_list: bool = False,
    require_images: bool = False,
) -> dict[str, Any]:
    ep_dirs_by_id: dict[str, Path] = {}
    for root in input_dirs:
        for p in sorted(root.iterdir()):
            if p.is_dir() and (p / "result.json").is_file():
                ep_dirs_by_id.setdefault(p.name, p)

    ep_metas: list[dict[str, Any]] = []
    all_samples: list[dict[str, Any]] = []
    scanned = 0
    succeeded = 0
    skipped_no_actions = 0
    total_missing_images = 0

    for ep_name in sorted(ep_dirs_by_id):
        ep_dir = ep_dirs_by_id[ep_name]
        scanned += 1
        res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        if res.get("task_success"):
            succeeded += 1
        meta, samples, miss = synthesize_episode_samples(
            ep_dir,
            max_chunk_k=max_chunk_k,
            min_disp_cm=min_disp_cm,
            min_rot_rad=min_rot_rad,
            min_dir_cos=min_dir_cos,
            visual_window=visual_window,
            fold_mode=fold_mode,
            fold_period=fold_period,
            sample_granularity=sample_granularity,
            cot_mode=cot_mode,
            max_grounded_words=max_grounded_words,
            only_success=only_success,
            always_list=always_list,
        )
        total_missing_images += miss
        if meta is None:
            if (not only_success) or res.get("task_success"):
                skipped_no_actions += 1
            continue
        ep_metas.append(meta)
        all_samples.extend(samples)

    total_leaks = sum(m["oracle_leaks"] for m in ep_metas)
    if total_leaks > 0:
        raise RuntimeError(f"ZERO-LEAK VIOLATION: detected {total_leaks} `task_success` occurrences in synthesized SFT!")
    if total_missing_images > 0:
        raise RuntimeError(f"MISSING IMAGES VIOLATION: {total_missing_images} referenced PNGs missing or empty on disk!")

    multimodal_eps = sum(1 for m in ep_metas if m["multimodal"])
    if require_images and ep_metas and multimodal_eps < len(ep_metas):
        raise RuntimeError(f"--require-images set, but only {multimodal_eps}/{len(ep_metas)} episodes have PNG frames!")

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output_jsonl.write_text(
            "\n".join(json.dumps(s) for s in all_samples) + ("\n" if all_samples else ""),
            encoding="utf-8",
        )

    orig_calls = sum(m["orig_decision_calls"] for m in ep_metas)
    synth_calls = sum(m["synth_decision_calls"] for m in ep_metas)
    size_hist = Counter(k for m in ep_metas for k in m["chunk_sizes"])
    kind_hist = Counter(k for m in ep_metas for k in m["chunk_kinds"])
    orig_toks = sum(m["orig_output_tokens"] for m in ep_metas)
    synth_toks = sum(m["synth_est_output_tokens"] for m in ep_metas)
    grounded_turns = sum(int(m.get("grounded_turns", 0)) for m in ep_metas)
    total_img_refs = sum(int(s.get("num_images", 0)) for s in all_samples)

    summary = {
        "input_dirs": [str(p) for p in input_dirs],
        "max_chunk_k": max_chunk_k,
        "min_disp_cm": min_disp_cm,
        "visual_window": visual_window,
        "fold_mode": fold_mode,
        "fold_period": fold_period,
        "sample_granularity": sample_granularity,
        "cot_mode": cot_mode,
        "max_grounded_words": max_grounded_words,
        "episodes_scanned": scanned,
        "episodes_succeeded": succeeded,
        "episodes_synthesized": len(ep_metas),
        "multimodal_episodes": multimodal_eps,
        "samples_emitted": len(all_samples),
        "grounded_turns": grounded_turns,
        "template_fallback_turns": max(0, synth_calls - grounded_turns),
        "total_image_refs": total_img_refs,
        "missing_images": total_missing_images,
        "oracle_leaks": total_leaks,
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
        shard0 = root / "shard_0"
        shard1 = root / "shard_1"
        shard0.mkdir()
        shard1.mkdir()

        # Shard 0, Ep 1 (SUCCESS, 10 steps -> 7 chunks -> triggers Block-Periodic fold at chunk 6!)
        ep1_id = "ep_libero_spatial_t00_s05"
        ep1 = shard0 / ep1_id
        ep1.mkdir()
        frames_dir = shard0 / "frames" / ep1_id
        frames_dir.mkdir(parents=True)

        st = {"arm": {"x": 40.0, "y": 0.0, "z": 25.0, "roll": -3.14, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 8.0}}
        seq = [
            (_mk_act(6.0, 0.0, -5.0, 0.0), "reached", False),   # 0: free
            (_mk_act(5.0, 0.0, -4.0, 0.0), "reached", False),   # 1: free
            (_mk_act(4.5, 0.0, -3.0, 0.0), "reached", False),   # 2: free -> chunk0 (size 3)
            (_mk_act(1.0, 0.5, -1.5, 0.0), "reached", False),   # 3: fine -> chunk1 (size 1)
            (_mk_act(0.0, 0.0, 0.0, -8.0), "reached", False),   # 4: grip -> chunk2 (size 1)
            (_mk_act(0.0, 5.0, 8.0, 0.0), "reached", False),    # 5: free
            (_mk_act(0.0, 6.0, 2.0, 0.0), "stopped", False),    # 6: stopped -> chunk3 (size 2)
            (_mk_act(0.0, 6.0, -4.0, 0.0), "reached", False),   # 7: free -> chunk4 (size 1)
            (_mk_act(0.5, 0.5, -1.0, 0.0), "reached", False),   # 8: fine -> chunk5 (size 1)
            (_mk_act(0.0, 0.0, 0.0, 8.0), "done", True),        # 9: grip -> chunk6 (size 1, triggers periodic fold W=2,M=4!)
        ]
        turns_meta = []
        trace_lines = []
        for idx, (act, out, done) in enumerate(seq):
            rels = []
            for cam in ("agentview", "wrist"):
                fn = f"t{idx:03d}_{cam}.png"
                (frames_dir / fn).write_bytes(b"\x89PNG\r\n\x1a\nMOCKPNGDATA")
                rels.append(f"frames/{ep1_id}/{fn}")
            turns_meta.append({"turn": idx, "images": rels})
            trace_lines.append(json.dumps({
                "turn": idx,
                "images": rels,
                "completion_tokens": 500,
                "state_before": st,
                "state_after": st,
                "actions": [act],
                "reasoning_excerpt": (
                    (
                        "Let me understand the task: pick up the black bowl next to the ramekin. "
                        "Looking at the agentview camera: The robot's base is at the top of the image, "
                        "+x points toward the bottom of the image, and +y points to the left of the image.\n"
                        "Task: \"Pick up the black bowl next to the ramekin\"\n"
                        "In the agentview image:\n"
                        "- Top-left: black bowl next to ramekin\n"
                        "- Bottom-left: white plate with red stripes\n"
                    )
                    if idx == 0
                    else (
                        f"In the wrist camera (pointing downward), the black bowl next to the ramekin is visible at "
                        f"approximately (365, 175) in the 480x480 image on step {idx}. Center is (240, 240). "
                        f"Depth z = 26.2 cm. x offset = 26.2*(240-175)/240 = +7.1 cm. "
                        f"y offset = 26.2*(365-240)/240 = +13.6 cm. Move over bowl before descending."
                    )
                ),
                "subaction_results": [{"action": act, "outcome": out, "executed_steps": 12, "done": done, "state_after": st}],
                "done": done,
                "success": done,
            }))
        (ep1 / "result.json").write_text(
            json.dumps({
                "episode_id": ep1_id,
                "suite": "libero_spatial",
                "task_id": 0,
                "trial_id": 5,
                "task_name": "pick_bowl",
                "instruction": "pick up the black bowl and place it on the plate",
                "task_success": True,
                "turns": turns_meta,
            }),
            encoding="utf-8",
        )
        (ep1 / "trace.jsonl").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")

        # Shard 1, Ep 2 (FAILED): skipped cleanly
        ep2 = shard1 / "ep_libero_spatial_t01_s05"
        ep2.mkdir()
        (ep2 / "result.json").write_text(json.dumps({"episode_id": "ep_libero_spatial_t01_s05", "task_success": False}), encoding="utf-8")
        (ep2 / "trace.jsonl").write_text("", encoding="utf-8")

        out_jsonl = root / "chunk_sft_mm.jsonl"
        summ_json = root / "chunk_sft_mm_summary.json"
        dirs = resolve_input_dirs([str(root / "shard_*")])
        assert len(dirs) == 2

        summ = synthesize_dataset(
            dirs,
            output_jsonl=out_jsonl,
            summary_json=summ_json,
            max_chunk_k=4,
            min_disp_cm=4.0,
            visual_window=2,
            fold_mode="periodic",
            fold_period=4,
            sample_granularity="turn",
            cot_mode="grounded",
            require_images=True,
        )
        assert summ["episodes_scanned"] == 2 and summ["episodes_succeeded"] == 1
        assert summ["episodes_synthesized"] == 1 and summ["multimodal_episodes"] == 1
        assert summ["missing_images"] == 0 and summ["oracle_leaks"] == 0
        assert summ["orig_decision_calls"] == 10 and summ["synth_decision_calls"] == 7
        assert summ["samples_emitted"] == 7 and summ["decision_call_reduction_pct"] == 30.0
        assert summ["grounded_turns"] == 7 and summ["template_fallback_turns"] == 0

        samples = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(samples) == 7
        t0_asst = samples[0]["messages"][-1]["content"]
        t1_asst = samples[1]["messages"][-1]["content"]
        # Verify Turn-0 boilerplate is STRIPPED while scene layout + Plan anchor are PRESERVED!
        assert "Let me understand" not in t0_asst and "+x points toward" not in t0_asst
        assert "Top-left: black bowl" in t0_asst and "Bottom-left: white plate" in t0_asst
        assert "Plan: chunk_k=3" in t0_asst
        # Verify Turn 1+ preserves BOTH x offset AND y offset + analytical Plan anchor!
        assert "(365, 175)" in t1_asst and "x offset" in t1_asst and "y offset" in t1_asst
        assert "Plan: chunk_k=1" in t1_asst
        # Verify x-only truncated excerpt triggers explicit full 3D target offset anchor!
        x_only_chunk = {
            "kind": "free_space_single",
            "actions": [_mk_act(-4.4, 24.0, 0.0, 0.0)],
            "state_before": st,
            "reasoning_excerpt": "In the wrist camera, bowl at (460, 280). x offset = -4.4 cm.",
        }
        x_only_txt, _ = _format_concise_assistant_turn(x_only_chunk, cot_mode="grounded")
        assert "Full target offset: Δx=-4.4 cm, Δy=+24.0 cm" in x_only_txt
        # Verify truncated char-800 fragment stripping & template mode backward compatibility
        trunc_raw = "In the agentview camera, the black bowl is top-left near the ramekin. " + ("word " * 160) + "incomp"
        cleaned_g = extract_grounded_visual_sentences(trunc_raw)
        assert "incomp" not in cleaned_g and "black bowl" in cleaned_g
        summ_tpl = synthesize_dataset(dirs, cot_mode="template", require_images=True)
        assert summ_tpl["grounded_turns"] == 0 and summ_tpl["samples_emitted"] == 7

        # Turn 0 has 2 imgs (init), Turn 5 has 12 imgs (0..5 unfolded, W+M-1=5), Turn 6 triggers fold -> 6 imgs ([init + last 2])!
        assert samples[0]["num_images"] == 2
        assert samples[5]["num_images"] == 12 and samples[5]["folded_cutoff"] == 0
        assert samples[6]["num_images"] == 6 and samples[6]["folded_cutoff"] == 4 and samples[6]["prefix_mutated"]
        assert all(Path(p).is_file() for s in samples for p in s["images"])

    print(
        "SYNTHESIZE_CHUNK_SFT_SELF_TEST_OK: Grounded CoT v2 (Turn-0 boilerplate stripped, BOTH x & y pinhole "
        "offsets preserved, analytical Plan anchor + x-only completion, char-800 tail stripping), verified "
        "multimodal PNGs (missing_images=0), Block-Periodic (W=2,M=4) turn folding, and zero-leak guard verified."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", action="append", default=[], help="Shard directory or glob (repeatable)")
    ap.add_argument("--input-dirs", nargs="+", default=[], help="One or more shard directories or globs")
    ap.add_argument("--output-jsonl", type=Path, default=None, help="Output multimodal SFT JSONL")
    ap.add_argument("--summary-json", type=Path, default=None, help="Output synthesis statistics JSON")
    ap.add_argument("--max-chunk-k", type=int, default=4)
    ap.add_argument("--min-disp-cm", type=float, default=4.0, help="Min 3D arm displacement (cm) to merge (4.0cm = 0.04m)")
    ap.add_argument("--min-rot-rad", type=float, default=0.25)
    ap.add_argument("--min-dir-cos", type=float, default=-0.25)
    ap.add_argument("--visual-window", type=int, default=2, help="W recent visual turns to keep alongside init frame")
    ap.add_argument("--fold-mode", choices=("periodic", "sliding"), default="periodic")
    ap.add_argument("--fold-period", type=int, default=4, help="Block-periodic fold period M")
    ap.add_argument("--sample-granularity", choices=("turn", "episode"), default="turn", help="'turn' emits exact Block-Periodic-Folded per-decision samples")
    ap.add_argument("--cot-mode", choices=("grounded", "template"), default="grounded", help="'grounded' preserves complete boilerplate-free visual-spatial grounding + analytical Plan anchor")
    ap.add_argument("--max-grounded-words", type=int, default=180, help="Word budget for Grounded CoT v2 visual-grounding sentences (default 180 preserves both x & y offsets)")
    ap.add_argument("--require-images", action="store_true", help="Fail if any synthesized episode lacks PNG frames")
    ap.add_argument("--include-failures", action="store_true")
    ap.add_argument("--always-list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    raw_inputs = list(args.input_dir) + list(args.input_dirs)
    if not raw_inputs:
        ap.error("--input-dir or --input-dirs is required unless --self-test is set")
    dirs = resolve_input_dirs(raw_inputs)
    if not dirs:
        ap.error(f"No existing directories matched: {raw_inputs}")

    summ = synthesize_dataset(
        dirs,
        output_jsonl=args.output_jsonl,
        summary_json=args.summary_json,
        max_chunk_k=args.max_chunk_k,
        min_disp_cm=args.min_disp_cm,
        min_rot_rad=args.min_rot_rad,
        min_dir_cos=args.min_dir_cos,
        visual_window=args.visual_window,
        fold_mode=args.fold_mode,
        fold_period=args.fold_period,
        sample_granularity=args.sample_granularity,
        cot_mode=args.cot_mode,
        max_grounded_words=args.max_grounded_words,
        only_success=not args.include_failures,
        always_list=args.always_list,
        require_images=args.require_images,
    )
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
