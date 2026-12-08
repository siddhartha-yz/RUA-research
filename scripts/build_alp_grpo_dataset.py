#!/usr/bin/env python3
"""Phase 15B ALP (Adaptive Latency-Precision) Wall-Clock GRPO Dataset Builder.

Reads stochastic on-policy rollout directories (`--rollout-dirs r{k}_g0..g3`, e.g. 4 copies x 40
strictly disjoint `(task_id, init_state)` episodes = 160 episodes), enforces hard data-hygiene
invariants, computes group-normalized ALP difficulty-adaptive wall-clock advantages, and emits
Block-Periodic-Folded (`[init + last W=2]`, period `M=4`) multimodal turn-level JSONL rows for
`scripts/train_pear27b_alp_grpo.py`.

Hard Safety Assertions:
  1. ZERO overlap with held-out eval `init_states 0..4` (`init_state >= 5` on every episode!).
  2. ZERO oracle leaks (`task_success`, `Task objective is already complete`, etc. == 0).
  3. ZERO missing PNG images across all emitted turns (`missing_images == 0`).

Exact ALP Difficulty-Adaptive Wall-Clock Reward (grouped by `(task_id, init_state)`):
  - Fail (`not task_success`): `R_i = 0.0` (never reward fast failure!).
  - Success (`task_success`):
      `e_i = clip((ref_tokens - out_tokens_i) / ref_tokens, -0.25, +0.50)`
      `lam = lambda_max * group_sr`
      `R_i = 1.0 + lam * e_i`
  - Group-normalized advantage:
      `A_i = clip((R_i - mean(R_g)) / (std(R_g) + 1e-4), -2.0, +2.0)`
  - Turns with `abs(A_i) < 1e-3` (e.g. `0/4` all-fail groups) are dropped cleanly; `4/4` all-success
    groups still retain pure speed/chunking variance via `e_i`, while `1/4` hard groups receive small
    `lam = 0.25 * lambda_max` (accuracy-first, never rushed!).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from run_chunk_fold_sweep import (
    VisualFoldTracker,
    build_pear_prompts,
    format_pear_chunk_compact,
    format_pear_state_compact,
    validate_pear_action,
)

ORACLE_LEAK_RE = re.compile(
    r"task_success|Task objective is already complete|Task success reported",
    re.IGNORECASE,
)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def compute_alp_group_advantages(
    episodes: list[dict[str, Any]],
    *,
    ref_tokens: float = 4500.0,
    lambda_max: float = 0.40,
    eff_clip_lo: float = -0.25,
    eff_clip_hi: float = 0.50,
    adv_clip: float = 2.0,
    std_eps: float = 1e-4,
) -> list[dict[str, float]]:
    """Compute exact ALP rewards and group-normalized advantages for one `(task_id, init_state)` group."""
    if not episodes:
        return []
    n = len(episodes)
    n_succ = sum(1 for e in episodes if bool(e["task_success"]))
    group_sr = n_succ / float(n)
    lam = float(lambda_max) * group_sr

    rewards: list[float] = []
    effs: list[float] = []
    for e in episodes:
        if not bool(e["task_success"]):
            effs.append(0.0)
            rewards.append(0.0)
        else:
            out_tok = float(e["out_tokens"])
            e_i = _clip((float(ref_tokens) - out_tok) / max(1.0, float(ref_tokens)), eff_clip_lo, eff_clip_hi)
            effs.append(e_i)
            rewards.append(1.0 + lam * e_i)

    mean_r = sum(rewards) / float(n)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(n)
    std_r = math.sqrt(max(0.0, var_r))

    out: list[dict[str, float]] = []
    for r_i, e_i in zip(rewards, effs):
        adv_i = _clip((r_i - mean_r) / (std_r + std_eps), -adv_clip, adv_clip)
        out.append({
            "reward": round(r_i, 6),
            "efficiency": round(e_i, 6),
            "lambda_g": round(lam, 6),
            "group_sr": round(group_sr, 6),
            "group_mean_r": round(mean_r, 6),
            "group_std_r": round(std_r, 6),
            "advantage": round(adv_i, 6),
        })
    return out


def _resolve_rollout_dirs(raw_dirs: list[str]) -> list[Path]:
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


def _discover_episode_dirs(rollout_dirs: list[Path]) -> list[tuple[Path, Path]]:
    """Return sorted `(rollout_root, ep_dir)` pairs containing both `result.json` and `trace.jsonl`."""
    found: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for root in rollout_dirs:
        for res_p in sorted(root.rglob("result.json")):
            ep_dir = res_p.parent
            if ep_dir in seen:
                continue
            if (ep_dir / "trace.jsonl").is_file():
                seen.add(ep_dir)
                found.append((root, ep_dir))
    return found


def _resolve_turn_images(
    rollout_root: Path,
    ep_dir: Path,
    ep_id: str,
    turn_idx: int,
    row_images: list[str] | None,
    result_turns_map: dict[int, list[str]],
) -> tuple[list[str], int]:
    """Resolve turn RGB PNGs to verified non-empty absolute paths; returns `(abs_paths, missing_count)`."""
    raw_rels = list(row_images or []) or list(result_turns_map.get(turn_idx) or [])
    candidate_roots = [ep_dir.parent, rollout_root]
    if not raw_rels:
        for base_root in candidate_roots:
            cand = [
                base_root / "frames" / ep_id / f"t{turn_idx:03d}_agentview.png",
                base_root / "frames" / ep_id / f"t{turn_idx:03d}_wrist.png",
            ]
            if all(p.is_file() and p.stat().st_size > 0 for p in cand):
                return [str(p.resolve()) for p in cand], 0
        return [], 2

    abs_paths: list[str] = []
    missing = 0
    for rel in raw_rels:
        p_raw = Path(rel)
        found_p: Path | None = None
        if p_raw.is_absolute():
            if p_raw.is_file() and p_raw.stat().st_size > 0:
                found_p = p_raw.resolve()
        else:
            for base_root in candidate_roots:
                cand = base_root / rel
                if cand.is_file() and cand.stat().st_size > 0:
                    found_p = cand.resolve()
                    break
        if found_p is not None:
            abs_paths.append(str(found_p))
        else:
            missing += 1
    return abs_paths, missing


def _make_multimodal_user_msg(
    state: dict[str, Any] | None,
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


def _normalize_messages_for_vlm(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        c = m.get("content")
        entry: dict[str, Any] = {"role": m["role"]}
        if m.get("reasoning_content"):
            entry["reasoning_content"] = str(m["reasoning_content"])
        if isinstance(c, list):
            new_c: list[dict[str, Any]] = []
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") in ("image_url", "image"):
                    p = blk.get("image") or (blk.get("image_url") or {}).get("url")
                    new_c.append({"type": "image", "image": str(p)})
                else:
                    new_c.append(blk)
            entry["content"] = new_c
        else:
            entry["content"] = c
        out.append(entry)
    return out


def _collect_images_and_check_leaks(messages: list[dict[str, Any]]) -> tuple[list[str], int]:
    imgs: list[str] = []
    leaks = 0
    for m in messages:
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and ORACLE_LEAK_RE.search(rc):
            leaks += 1
        c = m.get("content")
        if isinstance(c, str):
            if ORACLE_LEAK_RE.search(c):
                leaks += 1
        elif isinstance(c, list):
            for blk in c:
                if not isinstance(blk, dict):
                    continue
                if blk.get("type") == "text":
                    if ORACLE_LEAK_RE.search(str(blk.get("text", ""))):
                        leaks += 1
                elif blk.get("type") in ("image_url", "image"):
                    p = blk.get("image") or (blk.get("image_url") or {}).get("url")
                    if p:
                        imgs.append(str(p))
    return imgs, leaks


def _format_on_policy_assistant_msg(row: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct exact on-policy assistant message (`reasoning_content` + action JSON block)."""
    raw_reason = str(row.get("reasoning_excerpt") or "")
    reasoning = raw_reason.replace("<think>", "").replace("</think>", "").strip()
    actions = [validate_pear_action(a) for a in (row.get("actions") or [])]
    payload_obj: Any = actions[0] if len(actions) == 1 else actions
    content = f"```json\n{json.dumps(payload_obj)}\n```"
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    return msg


def _extract_episode_turns(
    ep_rec: dict[str, Any],
    alp_stats: dict[str, float],
    *,
    max_chunk_k: int,
    visual_window: int,
    fold_mode: str,
    fold_period: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Build Block-Periodic-Folded multimodal turn-level GRPO samples from one episode."""
    res = ep_rec["result"]
    ep_dir: Path = ep_rec["ep_dir"]
    rollout_root: Path = ep_rec["rollout_root"]
    ep_id = ep_rec["episode_id"]
    rollout_tag = rollout_root.name

    result_turns_map: dict[int, list[str]] = {}
    for tm in (res.get("turns") or []):
        if isinstance(tm, dict) and tm.get("images"):
            result_turns_map[int(tm["turn"])] = list(tm["images"])

    tr_p = ep_dir / "trace.jsonl"
    trace_rows = [json.loads(ln) for ln in tr_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not trace_rows:
        return [], 0, 0

    instruction = str(res.get("instruction") or str(res.get("task_name", "")).replace("_", " "))
    sys_prompt, reminder = build_pear_prompts(instruction, chunk_mode="adaptive", chunk_k=max_chunk_k)
    raw_history: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    folder = VisualFoldTracker(visual_window=visual_window, fold_mode=fold_mode, fold_period=fold_period)

    samples: list[dict[str, Any]] = []
    missing_images = 0
    oracle_leaks = 0
    prev_summary = "init"

    for row in trace_rows:
        if row.get("parse_error") or not row.get("actions"):
            continue
        turn_idx = int(row.get("turn", len(samples)))
        imgs, miss = _resolve_turn_images(rollout_root, ep_dir, ep_id, turn_idx, row.get("images"), result_turns_map)
        missing_images += miss

        user_msg = _make_multimodal_user_msg(
            row.get("state_before"),
            imgs,
            reminder=reminder,
            turn_idx=turn_idx,
            prev_chunk_summary=prev_summary,
        )
        raw_history.append(user_msg)
        folded_prefix, _imgs_kept, prefix_mutated = folder.apply(raw_history)

        asst_msg = _format_on_policy_assistant_msg(row)
        raw_history.append(asst_msg)

        sub_res = row.get("subaction_results") or [{"action": a, "outcome": "reached"} for a in row["actions"]]
        prev_summary = format_pear_chunk_compact(sub_res)

        turn_msgs = _normalize_messages_for_vlm(folded_prefix + [asst_msg])
        img_list, leaks = _collect_images_and_check_leaks(turn_msgs)
        oracle_leaks += leaks

        samples.append({
            "sample_id": f"{rollout_tag}_{ep_id}_t{turn_idx:02d}",
            "rollout_tag": rollout_tag,
            "episode_id": ep_id,
            "suite": str(res.get("suite", "libero_spatial")),
            "task_id": int(ep_rec["task_id"]),
            "init_state": int(ep_rec["init_state"]),
            "trial_id": int(ep_rec["init_state"]),
            "task_name": str(res.get("task_name", "")),
            "instruction": instruction,
            "turn": turn_idx,
            "chunk_k": len(row["actions"]),
            "turn_completion_tokens": int(row.get("completion_tokens", 0)),
            "task_success": bool(ep_rec["task_success"]),
            "out_tokens": int(ep_rec["out_tokens"]),
            "reward": alp_stats["reward"],
            "efficiency": alp_stats["efficiency"],
            "lambda_g": alp_stats["lambda_g"],
            "group_sr": alp_stats["group_sr"],
            "advantage": alp_stats["advantage"],
            "visual_window": visual_window,
            "fold_mode": fold_mode,
            "fold_period": fold_period,
            "folded_cutoff": folder.folded_cutoff,
            "prefix_mutated": prefix_mutated,
            "num_images": len(img_list),
            "images": img_list,
            "messages": turn_msgs,
        })

    return samples, missing_images, oracle_leaks


def build_alp_grpo_dataset(
    rollout_dirs: list[Path],
    output_jsonl: Path,
    *,
    summary_json: Path | None = None,
    ref_tokens: float = 4500.0,
    lambda_max: float = 0.40,
    min_init_state: int = 5,
    min_abs_adv: float = 1e-3,
    positive_only: bool = False,
    max_chunk_k: int = 4,
    visual_window: int = 2,
    fold_mode: str = "periodic",
    fold_period: int = 4,
    require_images: bool = True,
) -> dict[str, Any]:
    """Build verified ALP Wall-Clock GRPO multimodal turn dataset across G rollout directories."""
    ep_pairs = _discover_episode_dirs(rollout_dirs)
    if not ep_pairs:
        raise ValueError(f"No episode directories with result.json + trace.jsonl found under: {rollout_dirs}")

    groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    seen_init_states: set[int] = set()

    for rollout_root, ep_dir in ep_pairs:
        res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        if res.get("task_id") is None:
            raise ValueError(f"Missing task_id in {ep_dir / 'result.json'}")
        task_id = int(res["task_id"])
        raw_init = res.get("init_state") if res.get("init_state") is not None else res.get("trial_id")
        if raw_init is None:
            raise ValueError(f"Missing init_state/trial_id in {ep_dir / 'result.json'}")
        init_state = int(raw_init)

        # HARD HELD-OUT EVAL ISOLATION GUARD: NEVER touch init_states 0..4!
        if init_state < min_init_state:
            raise ValueError(
                f"HELD-OUT EVAL CONTAMINATION VIOLATION: {ep_dir} has init_state={init_state} < {min_init_state} "
                f"(held-out eval uses init_states 0..{min_init_state - 1})!"
            )
        seen_init_states.add(init_state)

        ep_id = str(res.get("episode_id") or ep_dir.name)
        out_tokens = int(res.get("total_output_tokens") or 0)
        if out_tokens <= 0:
            # Fallback sum from trace.jsonl if summary field was 0
            tr_rows = [json.loads(ln) for ln in (ep_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            out_tokens = sum(int(r.get("completion_tokens", 0)) for r in tr_rows)

        groups[(task_id, init_state)].append({
            "rollout_root": rollout_root,
            "ep_dir": ep_dir,
            "episode_id": ep_id,
            "task_id": task_id,
            "init_state": init_state,
            "task_success": bool(res.get("task_success")),
            "out_tokens": out_tokens,
            "result": res,
        })

    all_samples: list[dict[str, Any]] = []
    group_sr_hist: Counter[str] = Counter()
    group_size_hist: Counter[int] = Counter()
    prunable_zero_sr_frame_dirs: list[str] = []
    dropped_low_adv_episodes = 0
    kept_episodes = 0
    total_episodes = 0
    total_successes = 0
    total_missing_images = 0
    total_oracle_leaks = 0
    pos_turns = 0
    neg_turns = 0
    chunk_k_hist: Counter[int] = Counter()
    adv_values: list[float] = []

    for (task_id, init_state) in sorted(groups.keys()):
        g_eps = groups[(task_id, init_state)]
        g_size = len(g_eps)
        g_succ = sum(1 for e in g_eps if e["task_success"])
        group_size_hist[g_size] += 1
        group_sr_hist[f"{g_succ}/{g_size}"] += 1
        total_episodes += g_size
        total_successes += g_succ

        if g_succ == 0:
            for e in g_eps:
                fdir = e["ep_dir"].parent / "frames" / e["episode_id"]
                if not fdir.is_dir():
                    fdir = e["rollout_root"] / "frames" / e["episode_id"]
                prunable_zero_sr_frame_dirs.append(str(fdir))

        alp_list = compute_alp_group_advantages(g_eps, ref_tokens=ref_tokens, lambda_max=lambda_max)
        for ep_rec, alp_stats in zip(g_eps, alp_list):
            adv = alp_stats["advantage"]
            if (positive_only and adv <= 0.0) or abs(adv) < min_abs_adv:
                dropped_low_adv_episodes += 1
                continue
            turns, miss_imgs, leaks = _extract_episode_turns(
                ep_rec,
                alp_stats,
                max_chunk_k=max_chunk_k,
                visual_window=visual_window,
                fold_mode=fold_mode,
                fold_period=fold_period,
            )
            total_missing_images += miss_imgs
            total_oracle_leaks += leaks
            if not turns:
                continue
            kept_episodes += 1
            for s in turns:
                all_samples.append(s)
                chunk_k_hist[int(s["chunk_k"])] += 1
                adv_values.append(float(s["advantage"]))
                if float(s["advantage"]) > 0:
                    pos_turns += 1
                else:
                    neg_turns += 1

    # HARD SAFETY ASSERTIONS BEFORE WRITING OUTPUT
    if total_oracle_leaks > 0:
        raise RuntimeError(f"ZERO-LEAK VIOLATION: detected {total_oracle_leaks} oracle leaks across ALP-GRPO dataset!")
    if require_images and total_missing_images > 0:
        raise RuntimeError(f"MISSING-IMAGES VIOLATION: {total_missing_images} referenced PNGs missing or empty!")
    if require_images and any(int(s["num_images"]) == 0 for s in all_samples):
        raise RuntimeError("MISSING-IMAGES VIOLATION: emitted turn sample has num_images == 0!")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in all_samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    mean_adv = round(sum(adv_values) / len(adv_values), 5) if adv_values else 0.0
    mean_abs_adv = round(sum(abs(a) for a in adv_values) / len(adv_values), 5) if adv_values else 0.0
    summary = {
        "rollout_dirs": [str(p) for p in rollout_dirs],
        "output_jsonl": str(output_jsonl),
        "ref_tokens": ref_tokens,
        "lambda_max": lambda_max,
        "min_init_state": min_init_state,
        "min_abs_adv": min_abs_adv,
        "positive_only": positive_only,
        "visual_window": visual_window,
        "fold_mode": fold_mode,
        "fold_period": fold_period,
        "max_chunk_k": max_chunk_k,
        "init_states_seen": sorted(seen_init_states),
        "held_out_eval_overlap": 0,
        "groups_total": len(groups),
        "group_size_histogram": {str(k): int(v) for k, v in sorted(group_size_hist.items())},
        "group_sr_histogram": dict(sorted(group_sr_hist.items())),
        "episodes_total": total_episodes,
        "episodes_succeeded": total_successes,
        "rollout_sr": round(total_successes / total_episodes, 4) if total_episodes else 0.0,
        "episodes_kept_for_grpo": kept_episodes,
        "episodes_dropped_zero_adv": dropped_low_adv_episodes,
        "samples_emitted": len(all_samples),
        "pos_turns": pos_turns,
        "neg_turns": neg_turns,
        "mean_advantage": mean_adv,
        "mean_abs_advantage": mean_abs_adv,
        "total_image_refs": sum(int(s["num_images"]) for s in all_samples),
        "missing_images": total_missing_images,
        "oracle_leaks": total_oracle_leaks,
        "chunk_k_histogram": {str(k): int(v) for k, v in sorted(chunk_k_hist.items())},
        "prunable_zero_sr_frame_dirs_count": len(prunable_zero_sr_frame_dirs),
        "prunable_zero_sr_frame_dirs": prunable_zero_sr_frame_dirs,
    }
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_self_test() -> int:
    # 1. Exact ALP group math verification across 0/4, 1/4, 2/4, 4/4 groups!
    # Case A: 0/4 all-fail -> all R=0, std=0, all A=0 (dropped cleanly!)
    g0 = [{"task_success": False, "out_tokens": t} for t in (2000, 4000, 6000, 8000)]
    a0 = compute_alp_group_advantages(g0, ref_tokens=4500.0, lambda_max=0.40)
    assert all(x["reward"] == 0.0 and abs(x["advantage"]) < 1e-6 for x in a0), f"0/4 failed: {a0}"

    # Case B: 1/4 hard group -> lam = 0.10 (accuracy-first!), 1 success strongly positive, 3 fails negative
    g1 = [
        {"task_success": True, "out_tokens": 5000},
        {"task_success": False, "out_tokens": 1500},
        {"task_success": False, "out_tokens": 3000},
        {"task_success": False, "out_tokens": 4500},
    ]
    a1 = compute_alp_group_advantages(g1, ref_tokens=4500.0, lambda_max=0.40)
    assert abs(a1[0]["lambda_g"] - 0.10) < 1e-6, f"Expected lam=0.10 on 1/4: {a1[0]}"
    assert a1[0]["reward"] > 0.95 and a1[0]["advantage"] > 1.5, f"1/4 success must dominate: {a1}"
    assert all(x["reward"] == 0.0 and x["advantage"] < -0.5 for x in a1[1:]), f"1/4 fails must be negative: {a1}"

    # Case C: 2/4 mixed group -> lam = 0.20, faster success > slower success > fails (never reward fast fail!)
    g2 = [
        {"task_success": True, "out_tokens": 2250},  # e = +0.50 -> R = 1.10
        {"task_success": True, "out_tokens": 5625},  # e = -0.25 -> R = 0.95
        {"task_success": False, "out_tokens": 500},  # R = 0.0
        {"task_success": False, "out_tokens": 7000}, # R = 0.0
    ]
    a2 = compute_alp_group_advantages(g2, ref_tokens=4500.0, lambda_max=0.40)
    assert abs(a2[0]["reward"] - 1.10) < 1e-6 and abs(a2[1]["reward"] - 0.95) < 1e-6
    assert a2[0]["advantage"] > a2[1]["advantage"] > 0.0 > a2[2]["advantage"]
    assert abs(a2[2]["advantage"] - a2[3]["advantage"]) < 1e-6, "Fast fail must equal slow fail!"

    # Case D: 4/4 all-success group -> lam = 0.40, NON-ZERO variance via e_i (pure speed/chunking compression!)
    g4 = [
        {"task_success": True, "out_tokens": 2250},  # fastest -> A > 0
        {"task_success": True, "out_tokens": 3600},  # medium-fast
        {"task_success": True, "out_tokens": 4500},  # ref -> R=1.0
        {"task_success": True, "out_tokens": 6500},  # slowest (clipped at -0.25) -> A < 0
    ]
    a4 = compute_alp_group_advantages(g4, ref_tokens=4500.0, lambda_max=0.40)
    assert abs(a4[0]["lambda_g"] - 0.40) < 1e-6
    assert abs(a4[0]["reward"] - 1.20) < 1e-6 and abs(a4[3]["reward"] - 0.90) < 1e-6
    assert a4[0]["advantage"] > 1.0 and a4[3]["advantage"] < -1.0, f"4/4 speed gradient missing: {a4}"

    # 2. End-to-end synthetic rollout build + Block-Periodic folding + init 0..4 guard + oracle leak guard
    tiny_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    act_a = {"arm": {"x": 8.0, "y": -5.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
    act_b = {"arm": {"x": 0.0, "y": 0.0, "z": -6.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": -1.0}}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rdirs = [root / f"r1_g{i}" for i in range(4)]
        for gi, rdir in enumerate(rdirs):
            # Group (0, 5): 2/4 mixed; Group (0, 6): 0/4 all-fail; Group (0, 7): 4/4 all-success
            specs = [
                (0, 5, gi < 2, 2400 + gi * 900),
                (0, 6, False, 3000 + gi * 500),
                (0, 7, True, 2250 + gi * 1100),
            ]
            for tid, sid, succ, toks in specs:
                ep_id = f"t{tid:02d}_s{sid:02d}"
                ep_dir = rdir / ep_id
                fdir = rdir / "frames" / ep_id
                ep_dir.mkdir(parents=True)
                fdir.mkdir(parents=True)
                trace_rows = []
                res_turns = []
                for ti in range(2):
                    p_av = fdir / f"t{ti:03d}_agentview.png"
                    p_wr = fdir / f"t{ti:03d}_wrist.png"
                    p_av.write_bytes(tiny_png)
                    p_wr.write_bytes(tiny_png)
                    rels = [f"frames/{ep_id}/t{ti:03d}_agentview.png", f"frames/{ep_id}/t{ti:03d}_wrist.png"]
                    acts = [act_a, act_b] if (ti == 0 and succ) else [act_b]
                    trace_rows.append({
                        "turn": ti,
                        "images": rels,
                        "state_before": {
                            "arm": {"x": 0.0, "y": 0.0, "z": 20.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                            "gripper": {"width": 8.0},
                        },
                        "state_after": {
                            "arm": {"x": 8.0, "y": -5.0, "z": 14.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                            "gripper": {"width": 0.0},
                        },
                        "actions": acts,
                        "subaction_results": [{"action": a, "outcome": "reached"} for a in acts],
                        "reasoning_excerpt": "Bowl at (220, 140), x_offset=+8cm, y_offset=-5cm. Plan: approach and grasp.",
                        "completion_tokens": toks // 2,
                    })
                    res_turns.append({"turn": ti, "images": rels})
                (ep_dir / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in trace_rows) + "\n", encoding="utf-8")
                (ep_dir / "result.json").write_text(
                    json.dumps({
                        "episode_id": ep_id,
                        "suite": "libero_spatial",
                        "task_id": tid,
                        "trial_id": sid,
                        "task_name": "pick_up_black_bowl",
                        "instruction": "pick up the black bowl and place it on the plate",
                        "task_success": succ,
                        "total_output_tokens": toks,
                        "turns": res_turns,
                    }),
                    encoding="utf-8",
                )

        out_jsonl = root / "grpo_data.jsonl"
        out_sum = root / "grpo_summary.json"
        summ = build_alp_grpo_dataset(rdirs, out_jsonl, summary_json=out_sum)
        assert summ["groups_total"] == 3
        assert summ["group_sr_histogram"] == {"0/4": 1, "2/4": 1, "4/4": 1}, f"Bad hist: {summ['group_sr_histogram']}"
        assert summ["episodes_dropped_zero_adv"] == 4, "All 4 eps of 0/4 group must be dropped!"
        assert summ["episodes_kept_for_grpo"] == 8, f"Expected 8 kept eps (2/4 + 4/4): {summ}"
        assert summ["samples_emitted"] == 16 and summ["pos_turns"] > 0 and summ["neg_turns"] > 0
        assert summ["missing_images"] == 0 and summ["oracle_leaks"] == 0 and summ["held_out_eval_overlap"] == 0
        assert summ["prunable_zero_sr_frame_dirs_count"] == 4

        # 3. Verify HARD held-out eval init_state 0..4 guard raises ValueError!
        bad_dir = root / "bad_r1"
        bad_ep = bad_dir / "t00_s03"
        bad_ep.mkdir(parents=True)
        (bad_ep / "trace.jsonl").write_text("{}\n", encoding="utf-8")
        (bad_ep / "result.json").write_text(json.dumps({"task_id": 0, "trial_id": 3, "task_success": True}), encoding="utf-8")
        try:
            build_alp_grpo_dataset([bad_dir], root / "bad.jsonl")
            raise AssertionError("init_state=3 should have triggered held-out eval guard!")
        except ValueError as exc:
            assert "CONTAMINATION" in str(exc)

    print(
        "BUILD_ALP_GRPO_DATASET_SELF_TEST_OK: 0/4, 1/4, 2/4, 4/4 ALP difficulty-adaptive rewards & advantages, "
        "zero init 0..4 overlap guard, Block-Periodic multimodal turn emission, zero-leak & missing-images guards verified."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollout-dirs", nargs="+", default=[], help="Rollout dirs or globs (e.g. r1/rollouts/g0 ... g3)")
    ap.add_argument("--output-jsonl", type=Path, default=None, help="Output multimodal ALP-GRPO turn JSONL")
    ap.add_argument("--summary-json", type=Path, default=None, help="Output dataset summary JSON")
    ap.add_argument("--ref-tokens", type=float, default=4500.0, help="Reference episode output tokens for speed bonus")
    ap.add_argument("--lambda-max", type=float, default=0.40, help="Max speed weight (scaled by group_sr)")
    ap.add_argument("--min-init-state", type=int, default=5, help="Hard floor to forbid held-out init_states 0..4")
    ap.add_argument("--min-abs-adv", type=float, default=1e-3, help="Drop turns with |advantage| < min_abs_adv")
    ap.add_argument(
        "--positive-only",
        action="store_true",
        help="ALP-ReST mode: keep only advantage > 0 episodes (compatible with --prune-failed-frames rollouts)",
    )
    ap.add_argument("--max-chunk-k", type=int, default=4)
    ap.add_argument("--visual-window", type=int, default=2)
    ap.add_argument("--fold-mode", choices=("periodic", "sliding"), default="periodic")
    ap.add_argument("--fold-period", type=int, default=4)
    ap.add_argument("--allow-missing-images", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not args.rollout_dirs or args.output_jsonl is None:
        ap.error("--rollout-dirs and --output-jsonl are required unless --self-test is set")

    rdirs = _resolve_rollout_dirs(args.rollout_dirs)
    if not rdirs:
        ap.error(f"No existing directories matched --rollout-dirs={args.rollout_dirs}")
    summary = build_alp_grpo_dataset(
        rdirs,
        args.output_jsonl,
        summary_json=args.summary_json,
        ref_tokens=args.ref_tokens,
        lambda_max=args.lambda_max,
        min_init_state=args.min_init_state,
        min_abs_adv=args.min_abs_adv,
        positive_only=args.positive_only,
        max_chunk_k=args.max_chunk_k,
        visual_window=args.visual_window,
        fold_mode=args.fold_mode,
        fold_period=args.fold_period,
        require_images=not args.allow_missing_images,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "prunable_zero_sr_frame_dirs"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
