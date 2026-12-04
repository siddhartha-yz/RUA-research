#!/usr/bin/env python3
"""Convert Neso-masked LIBERO rollout episodes into RoboHarness-RL (veRL) replay rows.

Produces the exact directory layout and Parquet/JSON contract consumed by
`aim-uofa/RoboHarness-RL`'s `ReplayAgentLoop` (`roboharness_rl/rl/replay_agent_loop.py`)
and `roboharness_grpo` (`roboharness_rl/rl/grpo.py`) under `veRL@8718ca30`:

  <out>/
    replay_root/<task>__s<seed>/<episode_id>.json   # per-episode replay descriptor
    requests/<episode_id>_turn<idx>.json            # canonical OpenAI messages + base64 PNGs + tools
    replay_pool.parquet                             # veRL data.train_files
    val_dummy.parquet                               # veRL data.val_files
    replay_manifest.json                            # audit metrics, rewards, group advantages, leak_count=0

Reward definition:
  R = z + alpha_progress * peak_progress - overrun_penalty * I(ever_task_success and not task_success)
  where z = 1.0 if task_success else 0.0.
  Group-normalized GRPO advantage: A_i = SUCCESS_SCALE * (R_i - mean_group(R)).

Safety invariants:
  - Hard zero-leak guard: refuses to emit ANY request JSON containing `task_success`,
    `Task objective is already complete`, `Task success reported`, or `success condition`.
  - Exact multi-image alignment: every MCP image block in `codex.jsonl` becomes an inline
    `image_url` data URL in exact message order.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

# Reuse canonical oracle-free 6-tool schema & forbidden regex from sanitize_neso18k.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sanitize_neso18k import FORBIDDEN_PATTERNS, oracle_free_robot_tools

SUCCESS_SCALE = 10.0  # matches roboharness_rl/rl/grpo.py SUCCESS_REWARD = 10.0
SYSTEM_PROMPT_ORACLE_FREE = (
    "You are Neso, a robot assistant. Use the robot MCP tools to observe the environment, "
    "perform the requested task, verify task completion visually from the returned camera "
    "observations, and stop calling tools when finished."
)


def _short_task_name(task_name: str) -> str:
    """Compact filesystem-safe task identifier without losing uniqueness."""
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", task_name).strip("_")
    return clean


def _format_assistant_qwen_response(text: str, tool_calls: list[dict[str, Any]]) -> str:
    """Render an assistant turn in Qwen3.5 / qwen3_coder tool-call text format for tokenization."""
    parts: list[str] = []
    if text:
        parts.append(text.strip())
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"raw": args}
        lines = [f"<tool_call>", f"<function={name}>"]
        if isinstance(args, dict):
            for k, v in args.items():
                v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                lines.append(f"<parameter={k}>\n{v_str}\n</parameter>")
        lines.extend(["</function>", "</tool_call>"])
        parts.append("\n".join(lines))
    return "\n".join(parts)


class _SimpleTokenEncoder:
    """Real HF tokenizer when --tokenizer is provided, or deterministic fallback for CPU --self-test."""

    def __init__(self, tokenizer_path: Path | None = None):
        self._hf_tok = None
        if tokenizer_path is not None:
            from transformers import AutoTokenizer

            self._hf_tok = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)

    def encode(self, text: str) -> list[int]:
        if self._hf_tok is not None:
            ids = self._hf_tok.encode(text, add_special_tokens=False)
            eos = self._hf_tok.eos_token_id
            if isinstance(eos, int) and (not ids or ids[-1] != eos):
                ids.append(eos)
            return ids
        # Deterministic lightweight fallback for unit tests (1..30000 token range)
        tokens = re.findall(r"\S+", text) or ["<empty>"]
        return [100 + (abs(hash(t)) % 29000) for t in tokens] + [2]


def parse_neso_episode(
    ep_dir: Path,
    *,
    tools: list[dict[str, Any]],
    encoder: _SimpleTokenEncoder,
    requests_dir: Path,
    episode_uid: str,
    max_turns: int = 0,
    max_images_per_prompt: int = 64,
    alpha_progress: float = 0.25,
    overrun_penalty: float = 0.0,
) -> dict[str, Any] | None:
    """Parse one Neso rollout episode dir (`result.json`, optional `outcome.json`, `codex.jsonl`)."""
    res_path = ep_dir / "result.json"
    codex_path = ep_dir / "codex.jsonl"
    if not res_path.is_file() or not codex_path.is_file():
        return None

    res = json.loads(res_path.read_text(encoding="utf-8"))
    outcome_path = ep_dir / "outcome.json"
    outcome = json.loads(outcome_path.read_text(encoding="utf-8")) if outcome_path.is_file() else {}

    task_info = res.get("task") or {}
    init_kw = task_info.get("init_kwargs") or {}
    reset_kw = task_info.get("reset_kwargs") or {}
    task_name = str(init_kw.get("task") or "unknown_task")
    seed = int(reset_kw.get("init_state", 0))
    prompt_text = str(res.get("prompt") or "").strip()
    if not prompt_text:
        return None

    task_success = bool(res.get("task_success", outcome.get("task_success", False)))
    ever_success = bool(res.get("ever_task_success", outcome.get("ever_task_success", task_success)))
    peak_progress = res.get("peak_progress")
    if peak_progress is None:
        peak_progress = outcome.get("peak_progress")
    if peak_progress is None or not isinstance(peak_progress, (int, float)) or not math.isfinite(peak_progress):
        peak_progress = 1.0 if task_success else 0.0
    peak_progress = max(0.0, min(1.0, float(peak_progress)))

    # Verifiable progress + binary outcome reward
    z = 1.0 if task_success else 0.0
    overran = ever_success and (not task_success)
    reward = z + alpha_progress * peak_progress - (overrun_penalty if overran else 0.0)

    # Reconstruct multi-turn conversation from codex.jsonl
    history: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_ORACLE_FREE},
        {
            "role": "user",
            "content": (
                f"You are assigned this robot task:\n{prompt_text}\n\n"
                "Use the tools provided by the configured MCP server `robot` to access and control "
                "the robot and complete this task."
            ),
        },
    ]

    pending_agent_text: list[str] = []
    rows: list[dict[str, Any]] = []
    call_counter = 0
    total_images_seen = 0

    def _window_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep system + user + most recent tool images within max_images_per_prompt to bound VRAM."""
        if max_images_per_prompt <= 0:
            return msgs
        # Count images from the end; drop older image_url parts (replacing with text placeholder) if over budget
        img_positions: list[tuple[int, int]] = []
        for mi, m in enumerate(msgs):
            if isinstance(m.get("content"), list):
                for pi, p in enumerate(m["content"]):
                    if isinstance(p, dict) and p.get("type") == "image_url":
                        img_positions.append((mi, pi))
        if len(img_positions) <= max_images_per_prompt:
            return msgs
        keep_set = set(img_positions[-max_images_per_prompt:])
        windowed = []
        for mi, m in enumerate(msgs):
            if not isinstance(m.get("content"), list):
                windowed.append(m)
                continue
            new_parts = []
            for pi, p in enumerate(m["content"]):
                if isinstance(p, dict) and p.get("type") == "image_url" and (mi, pi) not in keep_set:
                    new_parts.append({"type": "text", "text": "[earlier observation image omitted]"})
                else:
                    new_parts.append(p)
            windowed.append({**m, "content": new_parts})
        return windowed

    def _emit_turn(asst_text: str, tool_calls: list[dict[str, Any]], *, invalid: bool = False) -> None:
        idx = len(rows)
        req_messages = _window_messages(history)
        req_payload = {"messages": req_messages, "tools": tools}

        # HARD ZERO-LEAK GUARD across prompt messages, tools, AND assistant response!
        resp_rendered = _format_assistant_qwen_response(asst_text, tool_calls)
        for label, blob in (("request", json.dumps(req_payload, ensure_ascii=False)), ("response", resp_rendered)):
            # Strip base64 image payload before regex check so check is fast and exact
            blob_no_b64 = re.sub(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]+", "data:image/png;base64,...", blob)
            m = FORBIDDEN_PATTERNS.search(blob_no_b64)
            if m:
                raise ValueError(
                    f"ZERO-LEAK VIOLATION in {ep_dir} turn {idx} ({label}): matched {m.group(0)!r}"
                )

        req_path = requests_dir / f"{episode_uid}_turn{idx:03d}.json"
        req_path.write_text(json.dumps(req_payload, ensure_ascii=False), encoding="utf-8")

        resp_ids = encoder.encode(resp_rendered)
        # Approximate prompt_token_ids (used only when ROBOHARNESS_REPLAY_STRICT_PROMPT=0; ReplayAgentLoop rebuilds exact ids)
        prompt_text_only = "\n".join(
            m["content"] if isinstance(m.get("content"), str)
            else " ".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
            for m in req_messages
        )
        prompt_ids = encoder.encode(prompt_text_only)

        rows.append({
            "idx": idx,
            "request_path": str(req_path.resolve()),
            "prompt_token_ids": prompt_ids,
            "response_token_ids": resp_ids,
            "response_logprobs": None,
            "finish_reason": "stop",
            "truncated": False,
            "invalid": invalid,
            "n_prompt_tokens": len(prompt_ids),
            "n_response_tokens": len(resp_ids),
        })

    with codex_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("type") != "item.completed":
                continue
            item = ev.get("item") or {}
            itype = item.get("type")
            if itype == "agent_message":
                txt = str(item.get("text") or "").strip()
                if txt:
                    pending_agent_text.append(txt)
            elif itype == "mcp_tool_call":
                server = item.get("server") or "robot"
                tool = item.get("tool") or ""
                full_name = f"mcp__{server}.{tool}" if not tool.startswith("mcp__") else tool
                args = item.get("arguments") or {}
                call_id = f"call_{call_counter}"
                call_counter += 1
                tool_calls = [{"id": call_id, "type": "function", "function": {"name": full_name, "arguments": args}}]
                asst_text = "\n".join(pending_agent_text).strip()
                pending_agent_text.clear()

                is_invalid = item.get("status") == "failed" or bool(item.get("error"))
                _emit_turn(asst_text, tool_calls, invalid=is_invalid)

                # Append assistant + tool messages to conversation history
                history.append({"role": "assistant", "content": asst_text, "tool_calls": tool_calls})
                tool_parts: list[dict[str, Any]] = []
                if item.get("error"):
                    err_obj = item["error"]
                    err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                    tool_parts.append({"type": "text", "text": f"Error: {err_msg}"})
                else:
                    raw_content = (item.get("result") or {}).get("content") or []
                    for blk in raw_content:
                        btype = blk.get("type")
                        if btype == "text":
                            tool_parts.append({"type": "text", "text": str(blk.get("text", ""))})
                        elif btype == "image" and blk.get("data"):
                            mime = blk.get("mimeType") or "image/png"
                            tool_parts.append({
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{blk['data']}"},
                            })
                            total_images_seen += 1
                if not tool_parts:
                    tool_parts.append({"type": "text", "text": "{}"})
                history.append({"role": "tool", "tool_call_id": call_id, "content": tool_parts})

    # Final assistant termination message (no tool call)
    if pending_agent_text:
        final_text = "\n".join(pending_agent_text).strip()
        _emit_turn(final_text, [], invalid=False)
        history.append({"role": "assistant", "content": final_text})

    if not rows:
        return None

    if max_turns > 0 and len(rows) > max_turns:
        # Keep evenly spaced turns + final turn so terminal verification behavior is always preserved
        step = (len(rows) - 1) / max(1, max_turns - 1)
        picked = sorted({min(len(rows) - 1, round(i * step)) for i in range(max_turns - 1)} | {len(rows) - 1})
        rows = [{**rows[i], "idx": j} for j, i in enumerate(picked)]

    return {
        "task": _short_task_name(task_name),
        "raw_task": task_name,
        "seed": seed,
        "episode_uid": episode_uid,
        "run_dir": str(ep_dir.resolve()),
        "status": str(res.get("status") or "unknown"),
        "reward": round(reward, 6),
        "success": task_success,
        "ever_task_success": ever_success,
        "peak_progress": round(peak_progress, 6),
        "n_calls": len(rows),
        "total_images_seen": total_images_seen,
        "rows": rows,
    }


def compute_group_advantages(episodes: list[dict[str, Any]], *, group_by: str) -> dict[str, dict[str, Any]]:
    """Compute exact GRPO group-relative advantages matching RoboHarness-RL (`grpo.py`)."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    if group_by == "task":
        min_seed: dict[str, int] = {}
        for ep in episodes:
            t = ep["task"]
            min_seed[t] = min(min_seed.get(t, ep["seed"]), ep["seed"])
        for ep in episodes:
            ep["group_seed"] = min_seed[ep["task"]]
            groups[(ep["task"], ep["group_seed"])].append(ep)
    else:
        for ep in episodes:
            ep["group_seed"] = ep["seed"]
            groups[(ep["task"], ep["group_seed"])].append(ep)

    group_stats: dict[str, dict[str, Any]] = {}
    for (task, gseed), eps in sorted(groups.items()):
        rewards = [float(e["reward"]) for e in eps]
        mean_r = sum(rewards) / len(rewards)
        spread = max(rewards) - min(rewards)
        for e in eps:
            adv = SUCCESS_SCALE * (float(e["reward"]) - mean_r) if len(eps) > 1 else 0.0
            e["group_mean_reward"] = round(mean_r, 6)
            e["group_advantage"] = round(adv, 6)
        group_stats[f"{task}__s{gseed}"] = {
            "task": task,
            "seed": gseed,
            "n_episodes": len(eps),
            "n_success": sum(1 for e in eps if e["success"]),
            "mean_reward": round(mean_r, 4),
            "reward_spread": round(spread, 4),
            "mean_advantage": round(sum(e["group_advantage"] for e in eps) / len(eps), 6),
        }
    return group_stats


def write_verl_replay_dataset(
    episodes: list[dict[str, Any]],
    out_dir: Path,
    *,
    group_by: str,
    min_group_size: int = 2,
    min_spread: float = 0.05,
) -> dict[str, Any]:
    """Write RoboHarness-RL replay JSON files + veRL Parquet pool files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    group_stats = compute_group_advantages(episodes, group_by=group_by)
    replay_root = out_dir / "replay_root"
    replay_root.mkdir(parents=True, exist_ok=True)

    by_group: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for ep in episodes:
        by_group[(ep["task"], ep["group_seed"])].append(ep)

    pool_rows = []
    written_eps = 0
    written_turns = 0
    skipped_small = 0
    skipped_uniform = 0

    for (task, gseed), eps in sorted(by_group.items()):
        if len(eps) < min_group_size:
            skipped_small += 1
            continue
        rewards = [float(e["reward"]) for e in eps]
        if (max(rewards) - min(rewards)) < min_spread:
            skipped_uniform += 1
            continue
        gdir = replay_root / f"{task}__s{gseed}"
        gdir.mkdir(parents=True, exist_ok=True)
        for ep in eps:
            ep_file = gdir / f"{ep['episode_uid']}.json"
            ep_file.write_text(json.dumps(ep, ensure_ascii=False), encoding="utf-8")
            written_eps += 1
            written_turns += len(ep["rows"])
        pool_rows.append({
            "data_source": "neso_libero_oracle_free",
            "prompt": [{"role": "user", "content": "(replayed Neso oracle-free episode)"}],
            "ability": "robot",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {"task": task, "seed_index": int(gseed), "resume": ""},
        })

    if not pool_rows:
        raise RuntimeError(
            f"No eligible GRPO groups (min_group_size={min_group_size}, min_spread={min_spread}). "
            f"Groups seen={len(by_group)}, skipped_small={skipped_small}, skipped_uniform={skipped_uniform}"
        )

    def _write_parquet(rows_list: list[dict[str, Any]], path: Path) -> None:
        table = pa.Table.from_pylist(rows_list)
        pq.write_table(table, path)

    _write_parquet(pool_rows, out_dir / "replay_pool.parquet")
    _write_parquet(
        [{
            "data_source": "neso_libero_oracle_free",
            "prompt": [{"role": "user", "content": "(dummy val)"}],
            "ability": "robot",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {"task": "none", "seed_index": 0, "resume": ""},
        }],
        out_dir / "val_dummy.parquet",
    )

    manifest = {
        "group_by": group_by,
        "eligible_groups": len(pool_rows),
        "episodes_written": written_eps,
        "turns_written": written_turns,
        "min_episodes_per_eligible_group": min(len(by_group[(r["extra_info"]["task"], r["extra_info"]["seed_index"])]) for r in pool_rows),
        "skipped_small_groups": skipped_small,
        "skipped_uniform_groups": skipped_uniform,
        "leak_count": 0,
        "replay_root": str(replay_root.resolve()),
        "replay_pool_parquet": str((out_dir / "replay_pool.parquet").resolve()),
        "groups": group_stats,
    }
    (out_dir / "replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _discover_episode_dirs(roots: list[Path]) -> list[Path]:
    eps: list[Path] = []
    for root in roots:
        if (root / "result.json").is_file() and (root / "codex.jsonl").is_file():
            eps.append(root)
            continue
        for res in sorted(root.rglob("result.json")):
            if (res.parent / "codex.jsonl").is_file():
                eps.append(res.parent)
    return eps


def _run_self_test() -> int:
    """Verify Parquet schema, advantage math, multi-image alignment, and zero-leak guard."""
    import base64
    import pyarrow.parquet as pq

    tiny_png_b64 = base64.b64encode(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
        b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    ).decode("ascii")

    def _make_ep(ep_dir: Path, *, seed: int, success: bool, peak: float, leak: bool = False) -> None:
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / "result.json").write_text(json.dumps({
            "prompt": "pick up the black bowl and place it on the plate",
            "task": {"environment": "libero", "init_kwargs": {"suite": "libero_spatial", "task": "bowl_task"}, "reset_kwargs": {"init_state": seed}},
            "status": "completed",
            "task_success": success,
            "ever_task_success": success,
            "peak_progress": peak,
        }))
        obs_json = json.dumps({"task_success": success, "observation": {"state": {"gripper": 0.08}}} if leak else {"observation": {"state": {"gripper": 0.08}}})
        events = [
            {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "robot", "tool": "init", "arguments": {}, "status": "completed", "error": None, "result": {
                "content": [
                    {"type": "text", "text": json.dumps({"environment_info": {}, "observation": {"state": {"gripper": 0.08}}})},
                    {"type": "image", "data": tiny_png_b64, "mimeType": "image/png"},
                    {"type": "image", "data": tiny_png_b64, "mimeType": "image/png"},
                ]
            }}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Moving to bowl."}},
            {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "robot", "tool": "move_by", "arguments": {"eef_position_delta": [0.0, 0.0, -0.05]}, "status": "completed", "error": None, "result": {
                "content": [
                    {"type": "text", "text": obs_json},
                    {"type": "image", "data": tiny_png_b64, "mimeType": "image/png"},
                ]
            }}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Done — bowl placed on plate."}},
        ]
        (ep_dir / "codex.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ep_ok = root / "runs" / "ep0"
        ep_fail = root / "runs" / "ep1"
        ep_leak = root / "runs" / "ep_leak"
        _make_ep(ep_ok, seed=0, success=True, peak=1.0, leak=False)
        _make_ep(ep_fail, seed=1, success=False, peak=0.4, leak=False)
        _make_ep(ep_leak, seed=2, success=True, peak=1.0, leak=True)

        tools = oracle_free_robot_tools()
        enc = _SimpleTokenEncoder(None)
        req_dir = root / "out" / "requests"
        req_dir.mkdir(parents=True)

        # 1. Verify hard zero-leak guard rejects leaked episode
        leak_rejected = False
        try:
            parse_neso_episode(ep_leak, tools=tools, encoder=enc, requests_dir=req_dir, episode_uid="ep_leak")
        except ValueError as exc:
            leak_rejected = "ZERO-LEAK VIOLATION" in str(exc)
        assert leak_rejected, "Zero-leak guard FAILED to reject task_success leak!"

        # 2. Parse 2 clean episodes & build veRL replay dataset
        e0 = parse_neso_episode(ep_ok, tools=tools, encoder=enc, requests_dir=req_dir, episode_uid="ep0", alpha_progress=0.25)
        e1 = parse_neso_episode(ep_fail, tools=tools, encoder=enc, requests_dir=req_dir, episode_uid="ep1", alpha_progress=0.25)
        assert e0 is not None and e1 is not None
        assert abs(e0["reward"] - 1.25) < 1e-6 and abs(e1["reward"] - 0.10) < 1e-6
        assert e0["n_calls"] == 3 and e0["total_images_seen"] == 3  # init(2 imgs) + move_by(1 img) + final text

        # Verify request JSON multi-image alignment on final turn (turn 2 should see all 3 image_url blocks)
        req2 = json.loads(Path(e0["rows"][2]["request_path"]).read_text())
        n_img_urls = sum(
            1 for m in req2["messages"] if isinstance(m.get("content"), list)
            for p in m["content"] if p.get("type") == "image_url"
        )
        assert n_img_urls == 3, f"Expected 3 image_url blocks in turn 2 prompt, got {n_img_urls}"

        manifest = write_verl_replay_dataset([e0, e1], root / "out", group_by="task", min_group_size=2)
        assert manifest["eligible_groups"] == 1 and manifest["episodes_written"] == 2 and manifest["leak_count"] == 0
        # Zero-mean GRPO advantage check: +5.75 and -5.75
        assert abs(e0["group_advantage"] + e1["group_advantage"]) < 1e-5
        assert abs(e0["group_advantage"] - 5.75) < 1e-4

        # Verify Parquet columns match RoboHarness-RL train_rl_replay.sh contract
        tbl = pq.read_table(root / "out" / "replay_pool.parquet")
        assert set(tbl.column_names) == {"data_source", "prompt", "ability", "reward_model", "extra_info"}
        assert tbl.num_rows == 1

    print("BUILD_VERL_REPLAY_SELF_TEST_OK: schema, GRPO advantages, 3-image alignment, and zero-leak guard verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", type=Path, help="Neso rollout run dir(s) containing episode directories")
    ap.add_argument("--output", type=Path, help="Output directory for replay_root, requests, and veRL Parquet files")
    ap.add_argument("--tokenizer", type=Path, default=None, help="HF model/tokenizer dir (e.g. Qwen3.5-4B)")
    ap.add_argument("--group", choices=("seed", "task"), default="task",
                    help="'seed' for production G-rollouts per (task,init_state); 'task' for single-pass eval replay")
    ap.add_argument("--alpha-progress", type=float, default=0.25, help="Weight on peak_progress in R = z + alpha*peak_progress")
    ap.add_argument("--overrun-penalty", type=float, default=0.0, help="Optional penalty when ever_task_success=True but final=False")
    ap.add_argument("--max-turns", type=int, default=0, help="Optional cap on turns per episode (0 = keep all)")
    ap.add_argument("--max-images-per-prompt", type=int, default=24, help="Keep at most N most-recent images per request prompt")
    ap.add_argument("--min-group-size", type=int, default=2)
    ap.add_argument("--min-spread", type=float, default=0.05)
    ap.add_argument("--include-errors", action="store_true", help="Include non-completed (timeout) episodes if codex.jsonl has turns")
    ap.add_argument("--self-test", action="store_true", help="Run unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is set")

    args.output.mkdir(parents=True, exist_ok=True)
    req_dir = args.output / "requests"
    req_dir.mkdir(parents=True, exist_ok=True)

    tools = oracle_free_robot_tools()
    encoder = _SimpleTokenEncoder(args.tokenizer)
    ep_dirs = _discover_episode_dirs(args.input)
    if not ep_dirs:
        raise SystemExit(f"No episode directories with result.json + codex.jsonl found under {args.input}")

    episodes = []
    skipped_status = 0
    for idx, ep_dir in enumerate(ep_dirs):
        res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        if not args.include_errors and res.get("status") != "completed":
            skipped_status += 1
            continue
        uid = f"{ep_dir.parent.name}_{ep_dir.name}_{idx:04d}"
        ep = parse_neso_episode(
            ep_dir,
            tools=tools,
            encoder=encoder,
            requests_dir=req_dir,
            episode_uid=uid,
            max_turns=args.max_turns,
            max_images_per_prompt=args.max_images_per_prompt,
            alpha_progress=args.alpha_progress,
            overrun_penalty=args.overrun_penalty,
        )
        if ep is not None:
            episodes.append(ep)

    manifest = write_verl_replay_dataset(
        episodes,
        args.output,
        group_by=args.group,
        min_group_size=args.min_group_size,
        min_spread=args.min_spread,
    )
    manifest["discovered_episode_dirs"] = len(ep_dirs)
    manifest["skipped_non_completed"] = skipped_status
    (args.output / "replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
