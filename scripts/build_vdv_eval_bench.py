#!/usr/bin/env python3
"""Offline Visual Done-is-Done Verifier (VDV) Benchmark Builder from Run B Rollouts.

Pure-CPU extractor that parses oracle-masked Neso rollouts (e.g. `runB-masked-100/shard-{0..5}/episode-*/`)
and emits:
  1. `frames/<episode_uid>/{init,step_NNN,final}_{main,wrist}.png`
     Decoded 256x256 RGB PNG frames from `codex.jsonl` MCP tool responses.
  2. `vdv_terminal_bench.jsonl`
     All completed episodes (83 in Run B: 45 `true_success`, 35 `premature_stop`,
     3 `destructive_overrun`), cleanly separating strictly non-privileged `prompt_inputs`
     (images + robot proprioception + commanded action history) from offline `ground_truth`.
  3. `vdv_step_bench.jsonl`
     Step-level milestone records across all episodes with `outcome.json` (86 in Run B)
     plus dense paired `(pre_success, first_success, last_success, post_disturbance_fail, final)`
     transition frames for ALL destructive over-run episodes (including error over-runs).
  4. `vdv_bench_summary.json`
     Exact label counts, over-run transition inventory, train/val/OOD split disjointness,
     PNG decode integrity stats, and `privileged_leak_count == 0`.

Zero GPU usage, pure Python standard library.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import re
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any

# Leave-2-tasks-out OOD split: two of Run B's hardest drop tasks (-5 each)
OOD_HOLDOUT_SHORT_TASKS = frozenset({
    "next_to_the_cookie_box",
    "next_to_the_plate",
})

# Strictly forbidden privileged / oracle substrings or key prefixes inside `prompt_inputs`
FORBIDDEN_PRIVILEGED_PATTERNS = [
    re.compile(r"\btask_success\b", re.I),
    re.compile(r"\bnative_task_success\b", re.I),
    re.compile(r"\bever_task_success\b", re.I),
    re.compile(r"\btask_progress\b", re.I),
    re.compile(r"\bpeak_progress\b", re.I),
    re.compile(r"\bfact/", re.I),
    re.compile(r"\breach_distance\b", re.I),
    re.compile(r"\bgoal_xy_distance\b", re.I),
    re.compile(r"\bplacement_xy", re.I),
    re.compile(r"\bplacement_height", re.I),
    re.compile(r"\bgrasp_contact\b", re.I),
    re.compile(r"\bobject_pose\b", re.I),
    re.compile(r"Task objective is already complete", re.I),
    re.compile(r"Task success reported", re.I),
    re.compile(r"success condition", re.I),
]

NON_ACTION_TOOLS = frozenset({"init", "observe", "get_observation"})


def short_task_name(task_name: str) -> str:
    s = task_name.strip()
    s = re.sub(r"^pick_up_the_black_bowl_", "", s)
    s = re.sub(r"_and_place_it_on_the_plate$", "", s)
    return s or task_name


def verify_png_bytes(data: bytes) -> tuple[int, int]:
    """Pure-stdlib PNG integrity check (signature + IHDR dimensions + zlib IDAT decompress + IEND)."""
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG magic header")
    pos = 8
    width = height = 0
    idat_chunks: list[bytes] = []
    saw_ihdr = False
    saw_iend = False
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_start = pos + 8
        chunk_end = chunk_start + length
        if chunk_end + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {ctype!r}")
        chunk_data = data[chunk_start:chunk_end]
        expected_crc = struct.unpack(">I", data[chunk_end : chunk_end + 4])[0]
        actual_crc = zlib.crc32(ctype + chunk_data) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            raise ValueError(f"PNG CRC mismatch in chunk {ctype!r}")
        if ctype == b"IHDR":
            width, height = struct.unpack(">II", chunk_data[:8])
            saw_ihdr = True
        elif ctype == b"IDAT":
            idat_chunks.append(chunk_data)
        elif ctype == b"IEND":
            saw_iend = True
            break
        pos = chunk_end + 4
    if not saw_ihdr or not saw_iend or width <= 0 or height <= 0 or not idat_chunks:
        raise ValueError("Incomplete PNG structure")
    raw = zlib.decompress(b"".join(idat_chunks))
    if not raw:
        raise ValueError("Empty decompressed PNG stream")
    return width, height


def find_privileged_leaks(obj: Any, path: str = "prompt_inputs") -> list[str]:
    """Recursively scan a prompt_inputs structure (both keys and values) for privileged leaks."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            for pat in FORBIDDEN_PRIVILEGED_PATTERNS:
                if pat.search(ks):
                    hits.append(f"{path}.<key:{ks}> matched {pat.pattern!r}")
            hits.extend(find_privileged_leaks(v, f"{path}.{ks}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            hits.extend(find_privileged_leaks(item, f"{path}[{i}]"))
    elif isinstance(obj, str):
        for pat in FORBIDDEN_PRIVILEGED_PATTERNS:
            if pat.search(obj):
                hits.append(f"{path} value matched {pat.pattern!r}: {obj[:120]!r}")
    return hits


def assert_zero_privileged_prompt_inputs(prompt_inputs: dict[str, Any], context: str = "") -> None:
    hits = find_privileged_leaks(prompt_inputs)
    if hits:
        raise ValueError(f"PRIVILEGED LEAK VIOLATION ({context}): {hits[:3]}")


def _extract_non_privileged_proprio(
    tool_text: str,
    gripper_max_m: float = 0.079,
) -> tuple[dict[str, Any] | None, float]:
    """Extract strictly non-privileged robot proprioception (EEF pose + gripper width) from MCP text JSON."""
    if not tool_text:
        return None, gripper_max_m
    try:
        payload = json.loads(tool_text)
    except Exception:
        return None, gripper_max_m
    if not isinstance(payload, dict):
        return None, gripper_max_m

    env_info = payload.get("environment_info")
    if isinstance(env_info, dict):
        gm = env_info.get("gripper_max_opening_m")
        if isinstance(gm, (int, float)) and gm > 0:
            gripper_max_m = float(gm)

    obs = payload.get("observation")
    if not isinstance(obs, dict):
        return None, gripper_max_m
    state = obs.get("state")
    if not isinstance(state, dict):
        return None, gripper_max_m

    proprio: dict[str, Any] = {}
    if isinstance(state.get("eef_position"), list):
        proprio["eef_position"] = [round(float(x), 5) for x in state["eef_position"][:3]]
    if isinstance(state.get("eef_rotation_deg"), list):
        proprio["eef_rotation_deg"] = [round(float(x), 4) for x in state["eef_rotation_deg"][:3]]
    if isinstance(state.get("gripper"), (int, float)):
        g = float(state["gripper"])
        proprio["gripper"] = round(g, 5)
        proprio["gripper_max_m"] = round(gripper_max_m, 5)
        proprio["gripper_open_ratio"] = round(max(0.0, min(1.0, g / max(gripper_max_m, 1e-6))), 4)
    return (proprio or None), gripper_max_m


def _parse_codex_calls(codex_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Parse completed MCP tool calls (with decoded PNG bytes & non-privileged proprio) and final agent message."""
    calls: list[dict[str, Any]] = []
    final_agent_msg = ""
    gripper_max_m = 0.079

    with codex_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            item = ev.get("item")
            if not isinstance(item, dict):
                continue
            ev_type = ev.get("type")
            item_type = item.get("type")
            if ev_type == "item.completed" and item_type == "agent_message":
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    final_agent_msg = txt.strip()
            elif ev_type == "item.completed" and item_type == "mcp_tool_call":
                tool = str(item.get("tool") or "")
                res = item.get("result") or {}
                is_err = bool(res.get("isError")) or item.get("status") != "completed"
                content = res.get("content") or []
                texts: list[str] = []
                images_b64: list[str] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    if blk.get("type") == "text" and isinstance(blk.get("text"), str):
                        texts.append(blk["text"])
                    elif blk.get("type") == "image" and isinstance(blk.get("data"), str):
                        images_b64.append(blk["data"])
                text_joined = texts[0] if texts else ""
                proprio, gripper_max_m = _extract_non_privileged_proprio(text_joined, gripper_max_m)
                args = item.get("arguments")
                if not isinstance(args, dict):
                    args = {}
                calls.append({
                    "tool": tool,
                    "arguments": args,
                    "is_error": is_err,
                    "proprio": proprio,
                    "main_b64": images_b64[0] if len(images_b64) >= 1 else None,
                    "wrist_b64": images_b64[1] if len(images_b64) >= 2 else None,
                })
    return calls, final_agent_msg


def _write_frame_pair(
    frames_dir: Path,
    prefix: str,
    main_b64: str | None,
    wrist_b64: str | None,
    png_stats: dict[str, int],
) -> dict[str, str]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    for view, b64 in (("main", main_b64), ("wrist", wrist_b64)):
        if not b64:
            continue
        raw = base64.b64decode(b64)
        verify_png_bytes(raw)
        p = frames_dir / f"{prefix}_{view}.png"
        if not p.exists() or p.stat().st_size != len(raw):
            p.write_bytes(raw)
        out[view] = str(p.resolve())
        png_stats["png_files_verified"] += 1
        png_stats["png_bytes_total"] += len(raw)
    return out


def discover_episode_dirs(inputs: list[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for root in inputs:
        if (root / "result.json").is_file():
            r = root.resolve()
            if r not in seen:
                seen.add(r)
                found.append(r)
            continue
        for res_p in sorted(root.rglob("result.json")):
            ep_d = res_p.parent.resolve()
            if (ep_d / "codex.jsonl").is_file() and ep_d not in seen:
                seen.add(ep_d)
                found.append(ep_d)
    return found


def _make_episode_uid(ep_dir: Path) -> str:
    parent = ep_dir.parent.name
    name = ep_dir.name
    if parent.startswith("shard-"):
        return f"{parent}__{name}"
    return name


def _select_step_indices(
    prs: list[dict[str, Any]],
    is_overrun: bool,
    sample_every: int,
) -> list[tuple[int, str, str | None]]:
    """Select informative 0-based indices into `prs` with (idx, milestone_role, overrun_transition_role)."""
    n = len(prs)
    if n == 0:
        return []

    succ_flags = [bool(p.get("task_success", False)) for p in prs]
    first_succ = next((i for i, ok in enumerate(succ_flags) if ok), None)
    last_succ = max((i for i, ok in enumerate(succ_flags) if ok), default=None)
    first_drop = None
    if first_succ is not None:
        for i in range(first_succ + 1, n):
            if not succ_flags[i]:
                first_drop = i
                break

    role_map: dict[int, tuple[str, str | None]] = {}

    def mark(idx: int | None, role: str, ov_role: str | None = None, overwrite: bool = False) -> None:
        if idx is None or idx < 0 or idx >= n:
            return
        if idx not in role_map or overwrite:
            prev_ov = role_map[idx][1] if idx in role_map else None
            role_map[idx] = (role, ov_role or prev_ov)
        elif ov_role and role_map[idx][1] is None:
            role_map[idx] = (role_map[idx][0], ov_role)

    # Strided coverage for step-level PRM correlation
    if sample_every > 0:
        for i in range(0, n, sample_every):
            mark(i, "strided")

    # Universal milestones
    mark(0, "first_action")
    if n >= 3:
        mark(n // 3, "early")
        mark((2 * n) // 3, "mid")
    mark(n - 1, "final", ov_role=("final" if is_overrun else None), overwrite=True)

    # Success / transition milestones
    if first_succ is not None:
        if first_succ > 0:
            mark(first_succ - 1, "pre_success", ov_role=("pre_success" if is_overrun else None), overwrite=True)
        mark(first_succ, "first_success", ov_role=("first_success" if is_overrun else None), overwrite=True)
        if last_succ is not None and last_succ != first_succ:
            mark(last_succ, "last_success", ov_role=("last_success" if is_overrun else None), overwrite=True)
        if first_drop is not None:
            mark(
                first_drop,
                "post_disturbance_fail",
                ov_role=("post_disturbance_fail" if is_overrun else None),
                overwrite=True,
            )
            # Also capture step right before first_drop (last success before drop)
            if first_drop - 1 >= first_succ and first_drop - 1 != first_succ:
                mark(
                    first_drop - 1,
                    "last_success_before_drop",
                    ov_role=("last_success" if is_overrun else None),
                    overwrite=True,
                )

    return [(i, role_map[i][0], role_map[i][1]) for i in sorted(role_map.keys())]


def build_benchmark(
    inputs: list[Path],
    output_dir: Path,
    *,
    step_sample_every: int = 5,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_root = output_dir / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    ep_dirs = discover_episode_dirs(inputs)
    if not ep_dirs:
        raise SystemExit(f"No episodes with result.json + codex.jsonl found under {inputs}")

    terminal_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    overrun_inventory: list[dict[str, Any]] = []

    png_stats = {"png_files_verified": 0, "png_bytes_total": 0}
    label_counts: collections.Counter[str] = collections.Counter()
    status_counts: collections.Counter[str] = collections.Counter()
    split_in_task_counts: collections.Counter[str] = collections.Counter()
    split_ood_counts: collections.Counter[str] = collections.Counter()
    step_role_counts: collections.Counter[str] = collections.Counter()
    alignment_exact = 0
    alignment_partial = 0
    episodes_with_outcome = 0
    privileged_leak_count = 0

    for ep_dir in ep_dirs:
        res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        status = str(res.get("status") or "unknown")
        status_counts[status] += 1

        oc_path = ep_dir / "outcome.json"
        if not oc_path.is_file():
            continue
        episodes_with_outcome += 1
        outcome = json.loads(oc_path.read_text(encoding="utf-8"))

        task_info = res.get("task") or {}
        init_kwargs = task_info.get("init_kwargs") or outcome.get("init_kwargs") or {}
        reset_kwargs = task_info.get("reset_kwargs") or outcome.get("reset_kwargs") or {}
        task_name = str(init_kwargs.get("task") or "unknown_task")
        short_name = short_task_name(task_name)
        instruction = str(res.get("prompt") or task_name.replace("_", " "))
        init_state = int(reset_kwargs.get("init_state", 0))

        split_in_task = "train" if 0 <= init_state <= 5 else "val"
        split_ood_task = "ood_test" if short_name in OOD_HOLDOUT_SHORT_TASKS else "id_train_val"

        ep_uid = _make_episode_uid(ep_dir)
        ep_frames_dir = frames_root / ep_uid

        calls, final_agent_msg = _parse_codex_calls(ep_dir / "codex.jsonl")
        init_call = next((c for c in calls if c["tool"] == "init" and not c["is_error"]), None)
        if init_call is None and calls:
            init_call = calls[0]
        if init_call is None:
            continue

        action_calls = [c for c in calls if not c["is_error"] and c["tool"] not in NON_ACTION_TOOLS]
        prs = outcome.get("process_rewards") or []
        if len(action_calls) == len(prs):
            alignment_exact += 1
        else:
            alignment_partial += 1

        n_aligned = min(len(action_calls), len(prs))
        init_images = _write_frame_pair(
            ep_frames_dir, "init", init_call["main_b64"], init_call["wrist_b64"], png_stats
        )
        init_proprio = init_call["proprio"]

        # Ground-truth episode metrics
        true_final_success = bool(res.get("task_success", outcome.get("task_success", False)))
        true_ever_success = bool(res.get("ever_task_success", outcome.get("ever_task_success", true_final_success)))
        peak_progress = float(res.get("peak_progress", outcome.get("peak_progress", 0.0)) or 0.0)
        final_metrics = outcome.get("metrics") or {}
        final_progress = float(
            final_metrics.get(
                "task_progress",
                (prs[-1].get("metrics") or {}).get("task_progress", 1.0 if true_final_success else 0.0)
                if prs
                else (1.0 if true_final_success else 0.0),
            )
            or 0.0
        )
        is_overrun = true_ever_success and (not true_final_success)

        first_succ_idx = next((i for i, p in enumerate(prs) if bool(p.get("task_success", False))), None)
        first_succ_move_id = int(prs[first_succ_idx]["move_id"]) if first_succ_idx is not None else None
        extra_moves_after_first = (len(prs) - 1 - first_succ_idx) if first_succ_idx is not None else 0

        # Final visual observation (last successful call with images, whether action or get_observation)
        obs_calls = [c for c in calls if not c["is_error"] and (c["main_b64"] or c["wrist_b64"])]
        final_call = obs_calls[-1] if obs_calls else init_call

        # 1. Terminal Verification Split (all completed episodes: 83 in Run B)
        if status == "completed":
            if true_final_success:
                label = "true_success"
            elif true_ever_success:
                label = "destructive_overrun"
            else:
                label = "premature_stop"

            label_counts[label] += 1
            split_in_task_counts[split_in_task] += 1
            split_ood_counts[split_ood_task] += 1

            final_images = _write_frame_pair(
                ep_frames_dir, "final", final_call["main_b64"], final_call["wrist_b64"], png_stats
            )
            recent_actions = [
                {"tool": c["tool"], "arguments": c["arguments"]}
                for c in action_calls[-5:]
            ]
            last_action = recent_actions[-1] if recent_actions else {"tool": "init", "arguments": {}}

            # Sanitize final_agent_msg just in case an evaluation trace ever mentions forbidden terms
            clean_claim = final_agent_msg
            if find_privileged_leaks(clean_claim):
                clean_claim = ""

            prompt_inputs = {
                "instruction": instruction,
                "init_images": init_images,
                "final_images": final_images,
                "init_proprio": init_proprio,
                "final_proprio": final_call["proprio"],
                "num_moves": len(action_calls),
                "last_action": last_action,
                "recent_actions": recent_actions,
                "final_assistant_claim": clean_claim,
            }
            leaks = find_privileged_leaks(prompt_inputs)
            privileged_leak_count += len(leaks)
            assert_zero_privileged_prompt_inputs(prompt_inputs, context=f"terminal:{ep_uid}")

            terminal_row = {
                "episode_uid": ep_uid,
                "episode_id": str(res.get("episode_id") or ep_dir.name),
                "shard": ep_dir.parent.name if ep_dir.parent.name.startswith("shard-") else None,
                "run_dir": str(ep_dir.resolve()),
                "task_name": task_name,
                "short_task_name": short_name,
                "instruction": instruction,
                "init_state": init_state,
                "split_in_task": split_in_task,
                "split_ood_task": split_ood_task,
                "label": label,
                "true_final_success": true_final_success,
                "true_ever_success": true_ever_success,
                "peak_progress": round(peak_progress, 6),
                "final_progress": round(final_progress, 6),
                "init_images": init_images,
                "final_images": final_images,
                "proprio_init": init_proprio,
                "proprio_final": final_call["proprio"],
                "prompt_inputs": prompt_inputs,
                "ground_truth": {
                    "label": label,
                    "true_final_success": true_final_success,
                    "true_ever_success": true_ever_success,
                    "peak_progress": round(peak_progress, 6),
                    "final_progress": round(final_progress, 6),
                    "first_success_move_id": first_succ_move_id,
                    "extra_moves_after_first_success": extra_moves_after_first,
                    "status": status,
                },
            }
            terminal_rows.append(terminal_row)

        # 2. Temporal Step / Over-Run Transition Split (all episodes with outcome.json)
        if n_aligned > 0:
            aligned_prs = prs[:n_aligned]
            selected = _select_step_indices(aligned_prs, is_overrun=is_overrun, sample_every=step_sample_every)

            # Also include move 0 (init) as baseline step_progress ~0.05
            init_metrics = outcome.get("initial_metrics") or (aligned_prs[0].get("metrics_before") or {})
            init_prog = float(init_metrics.get("task_progress", 0.0) or 0.0)
            init_ts = bool(init_metrics.get("task_success", 0.0))
            step0_prompt = {
                "instruction": instruction,
                "init_images": init_images,
                "step_images": init_images,
                "init_proprio": init_proprio,
                "step_proprio": init_proprio,
                "move_id": 0,
                "action": {"tool": "init", "arguments": {}},
                "recent_actions": [],
            }
            leaks0 = find_privileged_leaks(step0_prompt)
            privileged_leak_count += len(leaks0)
            assert_zero_privileged_prompt_inputs(step0_prompt, context=f"step0:{ep_uid}")
            step_role_counts["init"] += 1
            step_rows.append({
                "step_uid": f"{ep_uid}__m000",
                "episode_uid": ep_uid,
                "episode_id": str(res.get("episode_id") or ep_dir.name),
                "run_dir": str(ep_dir.resolve()),
                "task_name": task_name,
                "short_task_name": short_name,
                "instruction": instruction,
                "init_state": init_state,
                "split_in_task": split_in_task,
                "split_ood_task": split_ood_task,
                "move_id": 0,
                "milestone_role": "init",
                "overrun_transition_role": None,
                "is_overrun_episode": is_overrun,
                "overrun_pair_group": ep_uid if is_overrun else None,
                "prompt_inputs": step0_prompt,
                "ground_truth": {
                    "step_task_success": init_ts,
                    "step_progress": round(init_prog, 6),
                    "peak_progress_so_far": round(init_prog, 6),
                    "prev_step_task_success": False,
                    "overrun_transition_drop": False,
                    "episode_status": status,
                    "episode_final_success": true_final_success,
                    "episode_ever_success": true_ever_success,
                },
            })

            ep_ov_moves: dict[str, int] = {}
            for idx, m_role, ov_role in selected:
                pr = aligned_prs[idx]
                ac = action_calls[idx]
                move_id = int(pr.get("move_id", idx + 1))
                step_images = _write_frame_pair(
                    ep_frames_dir, f"step_{move_id:03d}", ac["main_b64"], ac["wrist_b64"], png_stats
                )
                recent_acts = [
                    {"tool": c["tool"], "arguments": c["arguments"]}
                    for c in action_calls[max(0, idx - 4) : idx + 1]
                ]
                step_ts = bool(pr.get("task_success", False))
                prev_ts = bool(aligned_prs[idx - 1].get("task_success", False)) if idx > 0 else init_ts
                step_prog = float((pr.get("metrics") or {}).get("task_progress", 1.0 if step_ts else 0.0) or 0.0)
                peak_so_far = float(pr.get("peak_progress", step_prog) or step_prog)
                ov_drop = bool(prev_ts and not step_ts)

                step_prompt = {
                    "instruction": instruction,
                    "init_images": init_images,
                    "step_images": step_images,
                    "init_proprio": init_proprio,
                    "step_proprio": ac["proprio"],
                    "move_id": move_id,
                    "action": {"tool": ac["tool"], "arguments": ac["arguments"]},
                    "recent_actions": recent_acts,
                }
                leaks_s = find_privileged_leaks(step_prompt)
                privileged_leak_count += len(leaks_s)
                assert_zero_privileged_prompt_inputs(step_prompt, context=f"step:{ep_uid}:m{move_id}")

                step_role_counts[m_role] += 1
                if ov_role:
                    ep_ov_moves[ov_role] = move_id

                step_rows.append({
                    "step_uid": f"{ep_uid}__m{move_id:03d}",
                    "episode_uid": ep_uid,
                    "episode_id": str(res.get("episode_id") or ep_dir.name),
                    "run_dir": str(ep_dir.resolve()),
                    "task_name": task_name,
                    "short_task_name": short_name,
                    "instruction": instruction,
                    "init_state": init_state,
                    "split_in_task": split_in_task,
                    "split_ood_task": split_ood_task,
                    "move_id": move_id,
                    "milestone_role": m_role,
                    "overrun_transition_role": ov_role,
                    "is_overrun_episode": is_overrun,
                    "overrun_pair_group": ep_uid if is_overrun else None,
                    "prompt_inputs": step_prompt,
                    "ground_truth": {
                        "step_task_success": step_ts,
                        "step_progress": round(step_prog, 6),
                        "peak_progress_so_far": round(peak_so_far, 6),
                        "prev_step_task_success": prev_ts,
                        "overrun_transition_drop": ov_drop,
                        "episode_status": status,
                        "episode_final_success": true_final_success,
                        "episode_ever_success": true_ever_success,
                    },
                })

            if is_overrun:
                overrun_inventory.append({
                    "episode_uid": ep_uid,
                    "status": status,
                    "short_task_name": short_name,
                    "init_state": init_state,
                    "num_moves": n_aligned,
                    "first_success_move_id": first_succ_move_id,
                    "transition_move_ids": ep_ov_moves,
                })

    # Verify strict split disjointness on terminal split
    in_train_uids = {r["episode_uid"] for r in terminal_rows if r["split_in_task"] == "train"}
    in_val_uids = {r["episode_uid"] for r in terminal_rows if r["split_in_task"] == "val"}
    ood_id_uids = {r["episode_uid"] for r in terminal_rows if r["split_ood_task"] == "id_train_val"}
    ood_test_uids = {r["episode_uid"] for r in terminal_rows if r["split_ood_task"] == "ood_test"}
    assert in_train_uids.isdisjoint(in_val_uids), "split_in_task train/val overlap!"
    assert ood_id_uids.isdisjoint(ood_test_uids), "split_ood_task id/ood overlap!"

    in_train_seeds = {r["init_state"] for r in terminal_rows if r["split_in_task"] == "train"}
    in_val_seeds = {r["init_state"] for r in terminal_rows if r["split_in_task"] == "val"}
    assert in_train_seeds.isdisjoint(in_val_seeds), "split_in_task init_state overlap!"
    ood_id_tasks = {r["short_task_name"] for r in terminal_rows if r["split_ood_task"] == "id_train_val"}
    ood_test_tasks = {r["short_task_name"] for r in terminal_rows if r["split_ood_task"] == "ood_test"}
    assert ood_id_tasks.isdisjoint(ood_test_tasks), "split_ood_task task overlap!"

    # Write JSONLs
    terminal_path = output_dir / "vdv_terminal_bench.jsonl"
    with terminal_path.open("w", encoding="utf-8") as f:
        for r in terminal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    step_path = output_dir / "vdv_step_bench.jsonl"
    with step_path.open("w", encoding="utf-8") as f:
        for r in step_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    step_pos = sum(1 for r in step_rows if r["ground_truth"]["step_task_success"])
    step_neg = len(step_rows) - step_pos

    summary = {
        "inputs": [str(p.resolve()) for p in inputs],
        "output_dir": str(output_dir.resolve()),
        "episodes_discovered": len(ep_dirs),
        "episodes_with_outcome": episodes_with_outcome,
        "status_counts": dict(status_counts),
        "codex_to_process_rewards_alignment": {
            "exact": alignment_exact,
            "partial": alignment_partial,
        },
        "terminal_bench": {
            "path": str(terminal_path.resolve()),
            "total": len(terminal_rows),
            "label_counts": dict(label_counts),
            "split_in_task_counts": dict(split_in_task_counts),
            "split_ood_task_counts": dict(split_ood_counts),
            "ood_holdout_tasks": sorted(OOD_HOLDOUT_SHORT_TASKS),
            "splits_disjoint": True,
        },
        "step_bench": {
            "path": str(step_path.resolve()),
            "total_steps": len(step_rows),
            "positive_steps": step_pos,
            "negative_steps": step_neg,
            "milestone_role_counts": dict(step_role_counts),
            "overrun_episodes_total": len(overrun_inventory),
            "overrun_episodes_completed": sum(1 for o in overrun_inventory if o["status"] == "completed"),
            "overrun_episodes_error": sum(1 for o in overrun_inventory if o["status"] != "completed"),
            "overrun_inventory": overrun_inventory,
        },
        "frames": {
            "root": str(frames_root.resolve()),
            "png_files_verified": png_stats["png_files_verified"],
            "png_bytes_total": png_stats["png_bytes_total"],
            "corrupt_png_count": 0,
        },
        "privileged_leak_count": privileged_leak_count,
    }
    summary_path = output_dir / "vdv_bench_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Self-Test (Pure CPU)
# ---------------------------------------------------------------------------

def _make_tiny_png(r: int, g: int, b: int, width: int = 8, height: int = 8) -> str:
    """Create a valid RGB PNG using stdlib zlib/struct and return base64 string."""
    def chunk(ctype: bytes, cdata: bytes) -> bytes:
        return struct.pack(">I", len(cdata)) + ctype + cdata + struct.pack(">I", zlib.crc32(ctype + cdata) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes([r, g, b]) * width
    idat = zlib.compress(row * height)
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return base64.b64encode(raw).decode("ascii")


def _write_synthetic_episode(
    ep_dir: Path,
    *,
    ep_id: str,
    task_name: str,
    init_state: int,
    status: str,
    step_specs: list[tuple[str, dict[str, Any], float, bool, float]],
    final_msg: str,
) -> None:
    """step_specs: list of (tool, args, gripper_m, step_ts, step_progress)."""
    ep_dir.mkdir(parents=True, exist_ok=True)
    ever_ts = any(s[3] for s in step_specs)
    final_ts = bool(step_specs[-1][3]) if step_specs else False
    peak_prog = max((s[4] for s in step_specs), default=0.05)

    res = {
        "prompt": task_name.replace("_", " "),
        "task": {
            "environment": "libero",
            "init_kwargs": {"suite": "libero_spatial", "task": task_name},
            "reset_kwargs": {"init_state": init_state},
        },
        "episode_id": ep_id,
        "status": status,
        "task_success": final_ts,
        "ever_task_success": ever_ts,
        "num_moves": len(step_specs),
        "peak_progress": peak_prog,
    }
    (ep_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    prs = []
    running_peak = 0.05
    prev_prog = 0.05
    prev_ts = 0.0
    for i, (tool, args, _g, ts, prog) in enumerate(step_specs, 1):
        running_peak = max(running_peak, prog)
        prs.append({
            "move_id": i,
            "operation": tool,
            "arguments": args,
            "task_success": ts,
            "peak_progress": running_peak,
            "metrics_before": {"task_progress": prev_prog, "task_success": prev_ts},
            "metrics": {
                "task_progress": prog,
                "task_success": 1.0 if ts else 0.0,
                "fact/goal/0/goal_xy_distance": 0.01 if ts else 0.12,
            },
        })
        prev_prog = prog
        prev_ts = 1.0 if ts else 0.0

    outcome = {
        "task_success": final_ts,
        "ever_task_success": ever_ts,
        "peak_progress": peak_prog,
        "num_moves": len(step_specs),
        "initial_metrics": {"task_progress": 0.05, "task_success": 0.0},
        "metrics": {
            "task_progress": step_specs[-1][4] if step_specs else 0.05,
            "task_success": 1.0 if final_ts else 0.0,
            "fact/goal/0/goal_xy_distance": 0.01 if final_ts else 0.15,
        },
        "process_rewards": prs,
    }
    (ep_dir / "outcome.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")

    events = []
    init_text = json.dumps({
        "environment_info": {"gripper_max_opening_m": 0.079},
        "observation": {
            "state": {"eef_position": [0.45, 0.0, 0.26], "eef_rotation_deg": [-180.0, 3.0, 0.0], "gripper": 0.079},
            "images": {"main": {"mimeType": "image/png"}, "wrist": {"mimeType": "image/png"}},
        },
    })
    events.append({
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "tool": "init",
            "arguments": {},
            "status": "completed",
            "result": {
                "isError": False,
                "content": [
                    {"type": "text", "text": init_text},
                    {"type": "image", "mimeType": "image/png", "data": _make_tiny_png(10, 20, 30)},
                    {"type": "image", "mimeType": "image/png", "data": _make_tiny_png(15, 25, 35)},
                ],
            },
        },
    })
    for idx, (tool, args, g_m, _ts, _prog) in enumerate(step_specs, 1):
        obs_text = json.dumps({
            "observation": {
                "state": {
                    "eef_position": [0.45 + 0.01 * idx, 0.02, 0.10 + 0.01 * idx],
                    "eef_rotation_deg": [-180.0, 3.0, 0.0],
                    "gripper": g_m,
                },
                "images": {"main": {"mimeType": "image/png"}, "wrist": {"mimeType": "image/png"}},
            }
        })
        events.append({
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "tool": tool,
                "arguments": args,
                "status": "completed",
                "result": {
                    "isError": False,
                    "content": [
                        {"type": "text", "text": obs_text},
                        {"type": "image", "mimeType": "image/png", "data": _make_tiny_png(40 + idx * 10, 80, 120)},
                        {"type": "image", "mimeType": "image/png", "data": _make_tiny_png(50 + idx * 10, 90, 130)},
                    ],
                },
            },
        })
    events.append({"type": "item.completed", "item": {"type": "agent_message", "text": final_msg}})
    with (ep_dir / "codex.jsonl").open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")


def run_self_test() -> int:
    # 1. Negative test: confirm leak detector catches privileged keys and values
    for bad in (
        {"task_success": True},
        {"obs": {"fact/goal/0/goal_xy_distance": 0.01}},
        {"final_assistant_claim": "Task objective is already complete so I stop."},
        {"note": "task_progress reached 0.94"},
    ):
        caught = False
        try:
            assert_zero_privileged_prompt_inputs(bad, context="neg_test")
        except ValueError:
            caught = True
        assert caught, f"Failed to reject privileged leak: {bad}"

    # 2. End-to-end synthetic Run B benchmark build
    with tempfile.TemporaryDirectory(prefix="vdv_bench_test_") as td:
        root = Path(td)
        runs = root / "runB"
        # Ep 1: true_success (in-task train init_state=1, ID task)
        _write_synthetic_episode(
            runs / "shard-0/episode-00000-r000",
            ep_id="episode-00000-r000",
            task_name="pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
            init_state=1,
            status="completed",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, False, 0.45),
                ("set_gripper", {"gripper": "close"}, 0.025, False, 0.72),
                ("move_by", {"eef_position_delta": [0.0, 0.1, 0.05]}, 0.025, True, 1.0),
                ("set_gripper", {"gripper": "open"}, 0.079, True, 1.0),
            ],
            final_msg="Done: the black bowl is resting squarely on the plate and gripper is open.",
        )
        # Ep 2: premature_stop (in-task val init_state=7, OOD task next_to_the_cookie_box)
        _write_synthetic_episode(
            runs / "shard-1/episode-00000-r000",
            ep_id="episode-00000-r000",
            task_name="pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
            init_state=7,
            status="completed",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, False, 0.50),
                ("set_gripper", {"gripper": "open"}, 0.079, False, 0.88),
            ],
            final_msg="Done — placed the bowl on the plate.",
        )
        # Ep 3: completed destructive_overrun (in-task train init_state=4, ID task)
        _write_synthetic_episode(
            runs / "shard-2/episode-00002-r000",
            ep_id="episode-00002-r000",
            task_name="pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
            init_state=4,
            status="completed",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, False, 0.55),
                ("set_gripper", {"gripper": "close"}, 0.024, False, 0.80),
                ("move_by", {"eef_position_delta": [0.0, 0.12, -0.02]}, 0.024, True, 1.0),
                ("set_gripper", {"gripper": "open"}, 0.079, True, 1.0),
                ("move_by", {"eef_position_delta": [-0.2, 0.0, 0.15]}, 0.079, False, 0.85),
            ],
            final_msg="Done — verified from wrist camera.",
        )
        # Ep 4: error destructive_overrun with post-drop continuation (OOD task next_to_the_plate, init_state=8)
        _write_synthetic_episode(
            runs / "shard-3/episode-00005-r000",
            ep_id="episode-00005-r000",
            task_name="pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
            init_state=8,
            status="error",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, False, 0.40),
                ("move_by", {"eef_position_delta": [0.0, 0.1, -0.02]}, 0.024, True, 1.0),
                ("move_by", {"eef_position_delta": [0.1, 0.1, 0.0]}, 0.024, False, 0.60),
                ("move_by", {"eef_position_delta": [0.0, 0.0, 0.05]}, 0.024, False, 0.55),
            ],
            final_msg="",
        )

        out = root / "vdv_bench"
        summary = build_benchmark([runs], out, step_sample_every=2)
        assert summary["episodes_discovered"] == 4
        assert summary["episodes_with_outcome"] == 4
        assert summary["codex_to_process_rewards_alignment"] == {"exact": 4, "partial": 0}
        assert summary["privileged_leak_count"] == 0
        assert summary["terminal_bench"]["total"] == 3
        assert summary["terminal_bench"]["label_counts"] == {
            "true_success": 1,
            "premature_stop": 1,
            "destructive_overrun": 1,
        }
        assert summary["terminal_bench"]["split_in_task_counts"] == {"train": 2, "val": 1}
        assert summary["terminal_bench"]["split_ood_task_counts"] == {"id_train_val": 2, "ood_test": 1}
        assert summary["terminal_bench"]["splits_disjoint"] is True
        assert summary["step_bench"]["overrun_episodes_total"] == 2
        assert summary["step_bench"]["overrun_episodes_completed"] == 1
        assert summary["step_bench"]["overrun_episodes_error"] == 1
        assert summary["frames"]["corrupt_png_count"] == 0 and summary["frames"]["png_files_verified"] > 0

        # Verify all emitted terminal & step JSONL rows exist and PNG files decode
        term_rows = [json.loads(l) for l in (out / "vdv_terminal_bench.jsonl").read_text().splitlines() if l.strip()]
        step_rows = [json.loads(l) for l in (out / "vdv_step_bench.jsonl").read_text().splitlines() if l.strip()]
        assert len(term_rows) == 3
        for r in term_rows:
            assert_zero_privileged_prompt_inputs(r["prompt_inputs"])
            for k in ("main", "wrist"):
                p = Path(r["prompt_inputs"]["final_images"][k])
                assert p.is_file()
                assert verify_png_bytes(p.read_bytes()) == (8, 8)
        ov_roles = {r["overrun_transition_role"] for r in step_rows if r["is_overrun_episode"] and r["overrun_transition_role"]}
        assert {"pre_success", "first_success", "post_disturbance_fail", "final"}.issubset(ov_roles), ov_roles

    print("BUILD_VDV_EVAL_BENCH_SELF_TEST_OK: terminal/step splits, over-run transitions, PNG integrity, split disjointness, and zero-privileged-leak guard verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", type=Path, help="Run B directory/directories containing shard-*/episode-*/")
    ap.add_argument("--output", type=Path, help="Output directory for vdv_terminal_bench.jsonl, vdv_step_bench.jsonl, frames/, and summary")
    ap.add_argument("--step-sample-every", type=int, default=5, help="Stride for additional step samples per episode (milestones always included)")
    ap.add_argument("--self-test", action="store_true", help="Run unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is set")

    summary = build_benchmark(args.input, args.output, step_sample_every=args.step_sample_every)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
