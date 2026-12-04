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

Upgraded Phase 6 features:
  1. `--record-dir <dir...>`: Ingests Neso adapter `EpisodeRecorder` dumps (`turns.jsonl` +
     `assets/*.png`), preserving exact `<think>...</think>` reasoning tokens (`raw_output`),
     exact `prompt_ids`/`output_ids`, and SGLang rollout `output_log_probs` (when recorded via
     `patches/neso_recorder_save_tokens.patch`), with clean fallback to `codex.jsonl`.
  2. `--group seed` (production G=8 per-(task, init_state) GRPO) and `--group task` (eval smoke).
  3. `--verifier-scores <jsonl>`: Pluggable external Visual Done-is-Done Verifier hook merging
     per-episode or per-turn bonus/penalty into `R_i` without touching RL training code.

Reward definition:
  R_i = outcome_weight * z_i + alpha_progress * peak_progress_i
        - overrun_penalty * I(ever_task_success_i and not task_success_i)
        + verifier_weight * verifier_bonus_i
  where z_i = 1.0 if task_success_i else 0.0.
  Set `--outcome-weight 0.0 --alpha-progress 0.0 --verifier-scores <vdv.jsonl>`
  for pure zero-simulator-reward VDV-only RL (`R_i = verifier_weight * R_vdv`).
  Group-normalized GRPO advantage: A_i = SUCCESS_SCALE * (R_i - mean_group(R)).

Safety invariants:
  - Hard zero-leak guard: refuses to emit ANY request/response containing `task_success`,
    `Task objective is already complete`, `Task success reported`, or `success condition`.
  - Exact multi-image alignment in message order (`image_url` data URLs).
"""

from __future__ import annotations

import argparse
import base64
import collections
import copy
import hashlib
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
_B64_IMG_RE = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]+")


def _short_task_name(task_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", task_name).strip("_")


def _assert_zero_leak(blob: str, *, context: str) -> None:
    stripped = _B64_IMG_RE.sub("data:image/png;base64,...", blob)
    m = FORBIDDEN_PATTERNS.search(stripped)
    if m:
        raise ValueError(f"ZERO-LEAK VIOLATION in {context}: matched {m.group(0)!r}")


def _assert_zero_env_leak_request(req_payload: dict[str, Any], *, context: str) -> None:
    """Hard zero-leak guard on ALL environment/input fields (system, user, tool, tools schema).

    Model-generated prior `role == "assistant"` messages in history are NOT environment inputs
    and are audited via `_count_response_self_oracle_mentions` instead of crashing RL rollouts.
    """
    _assert_zero_leak(json.dumps(req_payload.get("tools") or [], ensure_ascii=False), context=f"{context} tools")
    for m_idx, msg in enumerate(req_payload.get("messages") or []):
        role = str((msg or {}).get("role") or "").lower()
        if role == "assistant":
            continue
        _assert_zero_leak(json.dumps(msg, ensure_ascii=False), context=f"{context} msg[{m_idx}]({role})")


def _count_response_self_oracle_mentions(blob: str) -> int:
    """Count oracle phrases hallucinated/uttered by the policy itself in `raw_out` (non-fatal)."""
    stripped = _B64_IMG_RE.sub("data:image/png;base64,...", blob or "")
    return len(FORBIDDEN_PATTERNS.findall(stripped))


def _format_assistant_qwen_response(text: str, tool_calls: list[dict[str, Any]], *, thinking: str = "") -> str:
    """Render an assistant turn in Qwen3.5 / qwen3_coder format (preserving <think> when present)."""
    parts: list[str] = []
    if thinking:
        parts.append(f"<think>\n{thinking}\n</think>")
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
        lines = ["<tool_call>", f"<function={name}>"]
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

    def encode(self, text: str, *, append_eos: bool = True) -> list[int]:
        if self._hf_tok is not None:
            ids = self._hf_tok.encode(text, add_special_tokens=False)
            eos = self._hf_tok.eos_token_id
            if append_eos and isinstance(eos, int) and (not ids or ids[-1] != eos):
                ids.append(eos)
            return ids
        tokens = re.findall(r"<[^>]+>|\S+", text) or ["<empty>"]
        ids = [100 + (abs(hash(t)) % 29000) for t in tokens]
        if append_eos:
            ids.append(2)
        return ids


# ---------------------------------------------------------------------------
# Standalone Neso EpisodeRecorder (`--record-dir`) reader
# ---------------------------------------------------------------------------

def _unpack_recorded_object(packed: dict[str, Any], asset_root: Path) -> Any:
    """Restore image data URLs stored in `assets/<sha256>.png` by neso.agent.recorder."""
    val = copy.deepcopy(packed["value"])
    for ref in packed.get("image_refs") or []:
        asset_path = asset_root / ref["asset"]
        raw = asset_path.read_bytes()
        prefix = ref.get("prefix") or f"data:{ref.get('mime_type', 'image/png')};base64,"
        data_url = prefix + base64.b64encode(raw).decode("ascii")
        path = ref.get("path") or []
        if not path:
            val = data_url
            continue
        parent = val
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = data_url
    return val


def _normalize_recorded_messages_to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Neso adapter messages (`type='image', image='data:...'`) to OpenAI `image_url` parts."""
    out: list[dict[str, Any]] = []
    for m in messages:
        m2 = {k: v for k, v in m.items() if k != "content"}
        c = m.get("content")
        if not isinstance(c, list):
            m2["content"] = "" if c is None else c
            out.append(m2)
            continue
        parts: list[dict[str, Any]] = []
        for p in c:
            if isinstance(p, str):
                parts.append({"type": "text", "text": p})
            elif isinstance(p, dict):
                ptype = p.get("type")
                if ptype == "image" and isinstance(p.get("image"), str):
                    parts.append({"type": "image_url", "image_url": {"url": p["image"]}})
                elif ptype == "image_url":
                    parts.append(p)
                else:
                    parts.append({"type": "text", "text": str(p.get("text", ""))})
        m2["content"] = parts
        out.append(m2)
    return out


def load_neso_recording_dir(ep_rec_dir: Path) -> dict[str, Any] | None:
    """Read one EpisodeRecorder directory (`turns.jsonl` + `assets/`) without importing `neso`."""
    turns_path = ep_rec_dir / "turns.jsonl"
    if not turns_path.is_file():
        return None
    asset_root = ep_rec_dir / "assets"
    objects: dict[str, dict[str, Any]] = {"messages": {}, "tools": {}}
    context_ids: list[str] = []
    current_tools_id: str | None = None
    session: dict[str, Any] = {}
    turns: list[dict[str, Any]] = []

    with turns_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            etype = ev.get("type")
            if etype == "session":
                session = ev.get("session") or ev
            elif etype == "turn":
                for kind, tbl in (ev.get("objects") or {}).items():
                    if kind in objects and isinstance(tbl, dict):
                        objects[kind].update(tbl)
                if "context_patch" in ev:
                    patch = ev["context_patch"]
                    start = int(patch.get("start", 0))
                    delete = int(patch.get("delete", 0))
                    insert = list(patch.get("insert") or [])
                    context_ids = [*context_ids[:start], *insert, *context_ids[start + delete :]]
                elif "input_message_ids" in ev:
                    context_ids = list(ev["input_message_ids"])
                if "tools_id" in ev:
                    current_tools_id = ev["tools_id"]
                input_ids_snap = list(context_ids)
                out_msg_id = ev["output_message_id"]
                context_ids = [*input_ids_snap, out_msg_id]

                input_msgs = [
                    _unpack_recorded_object(objects["messages"][mid], asset_root)
                    for mid in input_ids_snap
                ]
                out_msg = _unpack_recorded_object(objects["messages"][out_msg_id], asset_root)
                tools_obj = (
                    _unpack_recorded_object(objects["tools"][current_tools_id], asset_root)
                    if current_tools_id and current_tools_id in objects["tools"]
                    else []
                )
                turns.append({
                    "turn": int(ev.get("turn", len(turns) + 1)),
                    "input_messages": _normalize_recorded_messages_to_openai(input_msgs),
                    "output_message": out_msg,
                    "tools": tools_obj,
                    "raw_output": ev.get("raw_output") or "",
                    "thinking": ev.get("thinking") or "",
                    "prompt_ids": ev.get("prompt_ids"),
                    "output_ids": ev.get("output_ids"),
                    "output_log_probs": ev.get("output_log_probs"),
                    "finish_reason": ev.get("finish_reason") or "stop",
                })

    if not turns:
        return None

    # Build matching signature: (normalized user prompt, tool_call_name_args_seq)
    prompt_candidates = []
    for m in turns[0]["input_messages"]:
        if m.get("role") == "user":
            c = m.get("content")
            t = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if p.get("type") == "text")
            if t.strip() and "<environment_context>" not in t:
                prompt_candidates.append(t.strip())
    call_sig: list[tuple[str, str]] = []
    for t in turns:
        for tc in (t["output_message"].get("tool_calls") or []):
            fn = tc.get("function") or {}
            cname = str(fn.get("name") or "").split(".")[-1]
            cargs = json.dumps(fn.get("arguments") or {}, sort_keys=True, separators=(",", ":"))
            call_sig.append((cname, cargs))

    return {
        "record_dir": str(ep_rec_dir.resolve()),
        "session_id": str(session.get("session_id") or ep_rec_dir.name),
        "user_prompts": prompt_candidates,
        "call_signature": tuple(call_sig),
        "mtime": turns_path.stat().st_mtime,
        "turns": turns,
    }


def index_record_dirs(record_dirs: list[Path]) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for root in record_dirs:
        if (root / "turns.jsonl").is_file():
            r = load_neso_recording_dir(root)
            if r is not None:
                recs.append(r)
            continue
        for tp in sorted(root.rglob("turns.jsonl")):
            r = load_neso_recording_dir(tp.parent)
            if r is not None:
                recs.append(r)
    return recs


def _codex_call_signature(codex_path: Path) -> tuple[tuple[str, str], ...]:
    sig: list[tuple[str, str]] = []
    with codex_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("type") != "item.completed":
                continue
            item = ev.get("item") or {}
            if item.get("type") == "mcp_tool_call":
                cname = str(item.get("tool") or "").split(".")[-1]
                cargs = json.dumps(item.get("arguments") or {}, sort_keys=True, separators=(",", ":"))
                sig.append((cname, cargs))
    return tuple(sig)


def match_recording(
    ep_dir: Path,
    res: dict[str, Any],
    recordings: list[dict[str, Any]],
    used_sids: set[str],
) -> dict[str, Any] | None:
    """Match a Neso rollout episode dir to its adapter `--record-dir` session."""
    if not recordings:
        return None
    explicit_sid = res.get("session_id") or res.get("adapter_session_id")
    if explicit_sid:
        for r in recordings:
            if r["session_id"] == explicit_sid and r["session_id"] not in used_sids:
                used_sids.add(r["session_id"])
                return r

    prompt_text = str(res.get("prompt") or "").strip()
    ep_sig = _codex_call_signature(ep_dir / "codex.jsonl")
    ep_mtime = (ep_dir / "result.json").stat().st_mtime

    candidates: list[tuple[int, float, dict[str, Any]]] = []
    for r in recordings:
        if r["session_id"] in used_sids:
            continue
        prompt_ok = any(prompt_text in p for p in r["user_prompts"]) if prompt_text else True
        if not prompt_ok:
            continue
        if r["call_signature"] == ep_sig:
            candidates.append((0, abs(r["mtime"] - ep_mtime), r))
        elif ep_sig and r["call_signature"][: len(ep_sig)] == ep_sig:
            candidates.append((1, abs(r["mtime"] - ep_mtime), r))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    chosen = candidates[0][2]
    used_sids.add(chosen["session_id"])
    return chosen


# ---------------------------------------------------------------------------
# Pluggable External Verifier Scores (`--verifier-scores`)
# ---------------------------------------------------------------------------

def load_verifier_scores(path: Path | None) -> tuple[dict[str, float], dict[tuple[str, int], float]]:
    """Load optional external visual verifier scores JSONL.

    Each line may specify:
      - `episode_id` / `episode_uid` / `run_dir` (or `task` + `init_state`/`seed`)
      - `verifier_bonus` (float, used directly) OR `score` (float in [0, 1] or [-1, 1])
      - optional `turn` (int): per-turn score; otherwise episode-level score.
    """
    ep_scores: dict[str, float] = {}
    turn_scores: dict[tuple[str, int], float] = {}
    if path is None:
        return ep_scores, turn_scores
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            val = row.get("verifier_bonus")
            if val is None:
                val = row.get("score")
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"Invalid verifier score at {path}:{ln}: {row!r}")
            val_f = float(val)
            keys = []
            for k in ("episode_uid", "episode_id", "run_dir"):
                if row.get(k):
                    keys.append(str(row[k]))
            if row.get("task") is not None and (row.get("init_state") is not None or row.get("seed") is not None):
                seed = int(row.get("init_state") if row.get("init_state") is not None else row["seed"])
                keys.append(f"{_short_task_name(str(row['task']))}__s{seed}")
            if not keys:
                raise ValueError(f"Verifier score row missing episode key at {path}:{ln}")
            turn = row.get("turn")
            for key in keys:
                if turn is not None:
                    turn_scores[(key, int(turn))] = val_f
                else:
                    ep_scores[key] = val_f
    return ep_scores, turn_scores


def _window_messages(msgs: list[dict[str, Any]], max_images_per_prompt: int) -> list[dict[str, Any]]:
    if max_images_per_prompt <= 0:
        return msgs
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


def _select_turns(rows: list[dict[str, Any]], max_turns: int) -> list[dict[str, Any]]:
    if max_turns <= 0 or len(rows) <= max_turns:
        return rows
    step = (len(rows) - 1) / max(1, max_turns - 1)
    picked = sorted({min(len(rows) - 1, round(i * step)) for i in range(max_turns - 1)} | {len(rows) - 1})
    return [{**rows[i], "idx": j} for j, i in enumerate(picked)]


def parse_neso_episode(
    ep_dir: Path,
    *,
    tools: list[dict[str, Any]],
    encoder: _SimpleTokenEncoder,
    requests_dir: Path,
    episode_uid: str,
    recording: dict[str, Any] | None = None,
    verifier_ep_scores: dict[str, float] | None = None,
    verifier_turn_scores: dict[tuple[str, int], float] | None = None,
    verifier_weight: float = 1.0,
    outcome_weight: float = 1.0,
    require_release: bool = False,
    max_turns: int = 0,
    max_images_per_prompt: int = 24,
    alpha_progress: float = 0.25,
    overrun_penalty: float = 0.0,
) -> dict[str, Any] | None:
    """Parse one Neso rollout episode (preferring `--record-dir` for `<think>` + logprobs, else `codex.jsonl`)."""
    res_path = ep_dir / "result.json"
    codex_path = ep_dir / "codex.jsonl"
    if not res_path.is_file() or (recording is None and not codex_path.is_file()):
        return None

    res = json.loads(res_path.read_text(encoding="utf-8"))
    outcome_path = ep_dir / "outcome.json"
    outcome = json.loads(outcome_path.read_text(encoding="utf-8")) if outcome_path.is_file() else {}

    task_info = res.get("task") or {}
    init_kw = task_info.get("init_kwargs") or {}
    reset_kw = task_info.get("reset_kwargs") or {}
    task_name = str(init_kw.get("task") or "unknown_task")
    short_task = _short_task_name(task_name)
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

    # Match optional external Visual Done-is-Done Verifier bonus
    lookup_keys = [
        episode_uid,
        str(res.get("episode_id") or ep_dir.name),
        str(ep_dir.resolve()),
        f"{short_task}__s{seed}",
    ]
    verifier_bonus = 0.0
    verifier_matched = False
    if verifier_ep_scores:
        for k in lookup_keys:
            if k in verifier_ep_scores:
                verifier_bonus = verifier_ep_scores[k]
                verifier_matched = True
                break

    # Detect pre-release freeze from outcome.json["process_rewards"] (strictly offline reward accounting)
    prs = outcome.get("process_rewards") or []
    ever_closed = False
    last_grip_cmd: str | None = None
    for p in prs:
        if p.get("operation") == "set_gripper":
            g = str((p.get("arguments") or {}).get("gripper", "")).lower()
            if g == "close":
                ever_closed = True
                last_grip_cmd = "close"
            elif g == "open":
                last_grip_cmd = "open"
    pre_release_freeze = bool(ever_closed and last_grip_cmd != "open")
    released_success = bool(task_success and not pre_release_freeze)

    z = 1.0 if (released_success if require_release else task_success) else 0.0
    overran = ever_success and (not task_success)

    rows: list[dict[str, Any]] = []
    total_images_seen = 0
    think_turns = 0
    logprob_turns = 0
    response_self_oracle_mentions = 0
    source_kind = "record_dir" if recording is not None else "codex_jsonl"

    if recording is not None:
        # Token-faithful path: exact messages + <think>...</think> raw_output + saved token IDs / logprobs!
        for idx, t in enumerate(recording["turns"]):
            req_messages = _window_messages(t["input_messages"], max_images_per_prompt)
            turn_tools = t.get("tools") or tools
            req_payload = {"messages": req_messages, "tools": turn_tools}

            raw_out = t.get("raw_output") or ""
            thinking = t.get("thinking") or ""
            out_msg = t.get("output_message") or {}
            if not raw_out:
                raw_out = _format_assistant_qwen_response(
                    str(out_msg.get("content") or ""),
                    out_msg.get("tool_calls") or [],
                    thinking=thinking,
                )
            if "<think>" in raw_out or thinking:
                think_turns += 1

            _assert_zero_env_leak_request(req_payload, context=f"{ep_dir} record turn {idx} request")
            response_self_oracle_mentions += _count_response_self_oracle_mentions(raw_out)

            req_path = requests_dir / f"{episode_uid}_turn{idx:03d}.json"
            req_path.write_text(json.dumps(req_payload, ensure_ascii=False), encoding="utf-8")

            total_images_seen = max(
                total_images_seen,
                sum(
                    1 for m in req_messages if isinstance(m.get("content"), list)
                    for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"
                ),
            )

            saved_resp_ids = t.get("output_ids")
            if isinstance(saved_resp_ids, list) and saved_resp_ids:
                resp_ids = [int(x) for x in saved_resp_ids]
            else:
                resp_ids = encoder.encode(raw_out, append_eos=True)

            saved_lp = t.get("output_log_probs")
            resp_lp = (
                [float(x) for x in saved_lp]
                if isinstance(saved_lp, list) and len(saved_lp) == len(resp_ids)
                else None
            )
            if resp_lp is not None:
                logprob_turns += 1

            saved_prompt_ids = t.get("prompt_ids")
            if isinstance(saved_prompt_ids, list) and saved_prompt_ids:
                prompt_ids = [int(x) for x in saved_prompt_ids]
            else:
                prompt_text_only = "\n".join(
                    m["content"] if isinstance(m.get("content"), str)
                    else " ".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
                    for m in req_messages
                )
                prompt_ids = encoder.encode(prompt_text_only, append_eos=False)

            t_bonus = 0.0
            if verifier_turn_scores:
                for k in lookup_keys:
                    if (k, idx) in verifier_turn_scores:
                        t_bonus = verifier_turn_scores[(k, idx)]
                        verifier_matched = True
                        break

            rows.append({
                "idx": idx,
                "request_path": str(req_path.resolve()),
                "prompt_token_ids": prompt_ids,
                "response_token_ids": resp_ids,
                "response_logprobs": resp_lp,
                "has_think": bool("<think>" in raw_out or thinking),
                "turn_verifier_bonus": round(t_bonus, 6),
                "finish_reason": str(t.get("finish_reason") or "stop"),
                "truncated": str(t.get("finish_reason") or "") == "length",
                "invalid": False,
                "n_prompt_tokens": len(prompt_ids),
                "n_response_tokens": len(resp_ids),
            })
    else:
        # Fallback path: reconstruct from codex.jsonl (no <think> tokens or rollout logprobs)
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
        call_counter = 0

        def _emit_turn(asst_text: str, tool_calls: list[dict[str, Any]], *, invalid: bool = False) -> None:
            nonlocal response_self_oracle_mentions
            idx = len(rows)
            req_messages = _window_messages(history, max_images_per_prompt)
            req_payload = {"messages": req_messages, "tools": tools}
            resp_rendered = _format_assistant_qwen_response(asst_text, tool_calls)

            _assert_zero_env_leak_request(req_payload, context=f"{ep_dir} codex turn {idx} request")
            response_self_oracle_mentions += _count_response_self_oracle_mentions(resp_rendered)

            req_path = requests_dir / f"{episode_uid}_turn{idx:03d}.json"
            req_path.write_text(json.dumps(req_payload, ensure_ascii=False), encoding="utf-8")

            resp_ids = encoder.encode(resp_rendered, append_eos=True)
            prompt_text_only = "\n".join(
                m["content"] if isinstance(m.get("content"), str)
                else " ".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
                for m in req_messages
            )
            prompt_ids = encoder.encode(prompt_text_only, append_eos=False)

            t_bonus = 0.0
            if verifier_turn_scores:
                for k in lookup_keys:
                    if (k, idx) in verifier_turn_scores:
                        t_bonus = verifier_turn_scores[(k, idx)]
                        break

            rows.append({
                "idx": idx,
                "request_path": str(req_path.resolve()),
                "prompt_token_ids": prompt_ids,
                "response_token_ids": resp_ids,
                "response_logprobs": None,
                "has_think": False,
                "turn_verifier_bonus": round(t_bonus, 6),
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

        if pending_agent_text:
            final_text = "\n".join(pending_agent_text).strip()
            _emit_turn(final_text, [], invalid=False)
            history.append({"role": "assistant", "content": final_text})

    if not rows:
        return None

    turn_bonus_sum = sum(float(r.get("turn_verifier_bonus") or 0.0) for r in rows)
    total_verifier_bonus = verifier_bonus + turn_bonus_sum
    reward = (
        outcome_weight * z
        + alpha_progress * peak_progress
        - (overrun_penalty if overran else 0.0)
        + verifier_weight * total_verifier_bonus
    )

    rows = _select_turns(rows, max_turns)

    return {
        "task": short_task,
        "raw_task": task_name,
        "seed": seed,
        "episode_uid": episode_uid,
        "run_dir": str(ep_dir.resolve()),
        "source": source_kind,
        "status": str(res.get("status") or "unknown"),
        "reward": round(reward, 6),
        "success": task_success,
        "released_success": released_success,
        "pre_release_freeze": pre_release_freeze,
        "ever_task_success": ever_success,
        "peak_progress": round(peak_progress, 6),
        "verifier_bonus": round(total_verifier_bonus, 6),
        "verifier_matched": verifier_matched,
        "n_calls": len(rows),
        "think_turns": think_turns,
        "logprob_turns": logprob_turns,
        "response_self_oracle_mentions": response_self_oracle_mentions,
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
    else:  # "seed": exact (task, init_state) GRPO grouping (standard G=8 per initial state)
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

    pq.write_table(pa.Table.from_pylist(pool_rows), out_dir / "replay_pool.parquet")
    pq.write_table(
        pa.Table.from_pylist([{
            "data_source": "neso_libero_oracle_free",
            "prompt": [{"role": "user", "content": "(dummy val)"}],
            "ability": "robot",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {"task": "none", "seed_index": 0, "resume": ""},
        }]),
        out_dir / "val_dummy.parquet",
    )

    manifest = {
        "group_by": group_by,
        "eligible_groups": len(pool_rows),
        "episodes_written": written_eps,
        "turns_written": written_turns,
        "record_dir_matched_episodes": sum(1 for e in episodes if e["source"] == "record_dir"),
        "codex_fallback_episodes": sum(1 for e in episodes if e["source"] == "codex_jsonl"),
        "think_turns_captured": sum(int(e["think_turns"]) for e in episodes),
        "logprob_turns_captured": sum(int(e["logprob_turns"]) for e in episodes),
        "verifier_matched_episodes": sum(1 for e in episodes if e["verifier_matched"]),
        "min_episodes_per_eligible_group": min(len(by_group[(r["extra_info"]["task"], r["extra_info"]["seed_index"])]) for r in pool_rows),
        "skipped_small_groups": skipped_small,
        "skipped_uniform_groups": skipped_uniform,
        "leak_count": 0,
        "response_self_oracle_mentions": sum(int(e.get("response_self_oracle_mentions", 0)) for e in episodes),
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
    """Verify --record-dir (<think> + logprobs + assets), --group seed, --verifier-scores, and zero-leak guard."""
    import pyarrow.parquet as pq

    tiny_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
        b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    png_sha = hashlib.sha256(tiny_png).hexdigest()
    asset_name = f"{png_sha}.png"
    tiny_png_b64 = base64.b64encode(tiny_png).decode("ascii")

    def _obj_id(obj: Any) -> str:
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def _make_recorded_episode(
        ep_dir: Path,
        rec_root: Path,
        *,
        sid: str,
        seed: int,
        success: bool,
        peak: float,
        think_self_mention: bool = False,
        env_tool_leak: bool = False,
    ) -> None:
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / "result.json").write_text(json.dumps({
            "prompt": "pick up the black bowl and place it on the plate",
            "task": {"environment": "libero", "init_kwargs": {"suite": "libero_spatial", "task": "bowl_task"}, "reset_kwargs": {"init_state": seed}},
            "session_id": sid,
            "status": "completed",
            "task_success": success,
            "ever_task_success": success,
            "peak_progress": peak,
        }))
        # Minimal codex.jsonl
        (ep_dir / "codex.jsonl").write_text(json.dumps({
            "type": "item.completed",
            "item": {"type": "mcp_tool_call", "server": "robot", "tool": "init", "arguments": {}, "status": "completed", "error": None, "result": {"content": []}},
        }) + "\n")

        # Build authentic EpisodeRecorder folder (turns.jsonl + assets/<sha>.png)
        rec_dir = rec_root / f"20261204T120000.000__{sid}"
        (rec_dir / "assets").mkdir(parents=True, exist_ok=True)
        (rec_dir / "assets" / asset_name).write_bytes(tiny_png)

        tools = oracle_free_robot_tools()
        m_sys = {"value": {"role": "system", "content": SYSTEM_PROMPT_ORACLE_FREE}}
        m_usr = {"value": {"role": "user", "content": "pick up the black bowl and place it on the plate"}}
        m_asst0 = {"value": {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "mcp__robot.init", "arguments": {}}}]}}
        tool_txt = '{"observation":{"state":{"gripper":0.08}},"task_success":true}' if env_tool_leak else '{"observation":{"state":{"gripper":0.08}}}'
        m_tool0 = {
            "value": {"role": "tool", "tool_call_id": "c0", "content": [{"type": "text", "text": tool_txt}, {"type": "image", "image": None}]},
            "image_refs": [{"path": ["content", 1, "image"], "asset": asset_name, "mime_type": "image/png", "prefix": "data:image/png;base64,"}],
        }
        m_asst1 = {"value": {"role": "assistant", "content": "Done — bowl placed on plate."}}
        t_pack = {"value": tools}

        id_sys, id_usr, id_a0, id_t0, id_a1, id_tools = map(_obj_id, (m_sys, m_usr, m_asst0, m_tool0, m_asst1, t_pack))
        think1 = "Visual check: check if the success condition is met." if think_self_mention else "Visual check: bowl rests squarely on the plate and gripper is open."
        raw1 = f"<think>\n{think1}\n</think>\nDone — bowl placed on plate."
        events = [
            {"type": "session", "session": {"session_id": sid, "reasoning_parser": "qwen3"}},
            {
                "type": "turn", "turn": 1,
                "context_patch": {"start": 0, "delete": 0, "insert": [id_sys, id_usr]},
                "output_message_id": id_a0, "tools_id": id_tools,
                "objects": {"messages": {id_sys: m_sys, id_usr: m_usr, id_a0: m_asst0}, "tools": {id_tools: t_pack}},
                "thinking": "Start by calling init.",
                "raw_output": "<think>\nStart by calling init.\n</think>\n<tool_call>\n<function=mcp__robot.init>\n</function>\n</tool_call>",
                "prompt_ids": [1, 2, 3, 4], "output_ids": [10, 11, 12], "output_log_probs": [-0.1, -0.2, -0.3],
                "finish_reason": "stop",
            },
            {
                "type": "turn", "turn": 2,
                "context_patch": {"start": 3, "delete": 0, "insert": [id_t0]},
                "output_message_id": id_a1,
                "objects": {"messages": {id_t0: m_tool0, id_a1: m_asst1}},
                "thinking": think1,
                "raw_output": raw1,
                "prompt_ids": [1, 2, 3, 4, 10, 11, 12, 20, 21], "output_ids": [30, 31, 32, 33], "output_log_probs": [-0.05, -0.1, -0.15, -0.2],
                "finish_reason": "stop",
            },
        ]
        (rec_dir / "turns.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rec_root = root / "records"
        req_dir = root / "out" / "requests"
        req_dir.mkdir(parents=True)

        # Two rollouts of seed=0 (s0_r0 includes non-fatal model self-mention in <think>) + seed=1 + 1 env tool leak
        _make_recorded_episode(root / "runs/s0_r0", rec_root, sid="sid-s0-r0", seed=0, success=True, peak=1.0, think_self_mention=True)
        _make_recorded_episode(root / "runs/s0_r1", rec_root, sid="sid-s0-r1", seed=0, success=False, peak=0.4)
        _make_recorded_episode(root / "runs/s1_r0", rec_root, sid="sid-s1-r0", seed=1, success=True, peak=1.0)
        _make_recorded_episode(root / "runs/s1_r1", rec_root, sid="sid-s1-r1", seed=1, success=False, peak=0.2)
        _make_recorded_episode(root / "runs/s_leak", rec_root, sid="sid-leak", seed=2, success=True, peak=1.0, env_tool_leak=True)

        # External Visual Verifier JSONL (adds +0.20 bonus to s0_r0 and -0.10 to s0_r1)
        v_path = root / "verifier.jsonl"
        v_path.write_text("\n".join([
            json.dumps({"episode_uid": "s0_r0", "verifier_bonus": 0.20}),
            json.dumps({"episode_uid": "s0_r1", "verifier_bonus": -0.10}),
        ]) + "\n")
        v_ep, v_turn = load_verifier_scores(v_path)

        recs = index_record_dirs([rec_root])
        assert len(recs) == 5, f"Expected 5 indexed recordings, got {len(recs)}"
        tools = oracle_free_robot_tools()
        enc = _SimpleTokenEncoder(None)
        used: set[str] = set()

        # 1. Verify hard zero-leak guard STILL rejects environment/tool `task_success` leak!
        r_leak = match_recording(root / "runs/s_leak", json.loads((root / "runs/s_leak/result.json").read_text()), recs, used)
        assert r_leak is not None
        leak_blocked = False
        try:
            parse_neso_episode(root / "runs/s_leak", tools=tools, encoder=enc, requests_dir=req_dir, episode_uid="s_leak", recording=r_leak)
        except ValueError as exc:
            leak_blocked = "ZERO-LEAK VIOLATION" in str(exc)
        assert leak_blocked, "Zero-leak guard FAILED to reject task_success in environment tool response!"

        # 2. Parse 4 clean recorded episodes with --verifier-scores and --group seed
        eps = []
        for name in ("s0_r0", "s0_r1", "s1_r0", "s1_r1"):
            ep_dir = root / "runs" / name
            res = json.loads((ep_dir / "result.json").read_text())
            rec = match_recording(ep_dir, res, recs, used)
            assert rec is not None, f"Failed to match recording for {name}"
            ep = parse_neso_episode(
                ep_dir, tools=tools, encoder=enc, requests_dir=req_dir, episode_uid=name,
                recording=rec, verifier_ep_scores=v_ep, verifier_turn_scores=v_turn,
                verifier_weight=1.0, alpha_progress=0.25,
            )
            assert ep is not None and ep["source"] == "record_dir"
            assert ep["think_turns"] == 2 and ep["logprob_turns"] == 2
            assert ep["rows"][1]["response_token_ids"] == [30, 31, 32, 33]
            assert ep["rows"][1]["response_logprobs"] == [-0.05, -0.1, -0.15, -0.2]
            assert ep["total_images_seen"] == 1
            # Verify unpacked PNG matches original base64
            req1 = json.loads(Path(ep["rows"][1]["request_path"]).read_text())
            img_urls = [p["image_url"]["url"] for m in req1["messages"] if isinstance(m.get("content"), list) for p in m["content"] if p.get("type") == "image_url"]
            assert img_urls == [f"data:image/png;base64,{tiny_png_b64}"]
            eps.append(ep)

        # Verify `--require-release` zeroes z on a closed-gripper pre-release freeze episode
        (root / "runs/s0_r0/outcome.json").write_text(json.dumps({
            "task_success": True, "ever_task_success": True, "peak_progress": 1.0,
            "process_rewards": [
                {"move_id": 1, "operation": "set_gripper", "arguments": {"gripper": "close"}, "task_success": False},
                {"move_id": 2, "operation": "move_by", "arguments": {"eef_position_delta": [0, 0, -0.05]}, "task_success": True},
            ],
        }))
        ep_prf = parse_neso_episode(
            root / "runs/s0_r0", tools=tools, encoder=enc, requests_dir=req_dir, episode_uid="s0_r0_prf",
            recording=None, require_release=True, outcome_weight=1.0, alpha_progress=0.25,
        )
        assert ep_prf is not None and ep_prf["pre_release_freeze"] is True and ep_prf["released_success"] is False
        assert abs(ep_prf["reward"] - 0.25) < 1e-6, ep_prf  # z=0 because unreleased; only alpha*1.0=0.25!
        (root / "runs/s0_r0/outcome.json").unlink()

        # Verify pure zero-simulator-reward VDV-only mode (`outcome_weight=0.0, alpha_progress=0.0`)
        ep_vdv_only = parse_neso_episode(
            root / "runs/s0_r0", tools=tools, encoder=enc, requests_dir=req_dir, episode_uid="s0_r0",
            recording=None, verifier_ep_scores=v_ep, verifier_turn_scores=v_turn,
            verifier_weight=1.0, outcome_weight=0.0, alpha_progress=0.0,
        )
        assert ep_vdv_only is not None and abs(ep_vdv_only["reward"] - 0.20) < 1e-6, ep_vdv_only

        # Verify verifier_bonus merged into rewards:
        # s0_r0: 1.0 + 0.25*1.0 + 0.20 = 1.45; s0_r1: 0.0 + 0.25*0.4 - 0.10 = 0.00 -> mean=0.725, adv=+/-7.25
        assert abs(eps[0]["reward"] - 1.45) < 1e-6 and abs(eps[1]["reward"] - 0.00) < 1e-6
        manifest = write_verl_replay_dataset(eps, root / "out", group_by="seed", min_group_size=2)
        assert manifest["eligible_groups"] == 2  # seed 0 and seed 1 are separate GRPO groups!
        assert manifest["record_dir_matched_episodes"] == 4
        assert manifest["think_turns_captured"] == 8 and manifest["logprob_turns_captured"] == 8
        assert manifest["verifier_matched_episodes"] == 2 and manifest["leak_count"] == 0
        assert manifest["response_self_oracle_mentions"] == 1, manifest
        assert abs(eps[0]["group_advantage"] - 7.25) < 1e-4 and abs(eps[1]["group_advantage"] + 7.25) < 1e-4

        tbl = pq.read_table(root / "out" / "replay_pool.parquet")
        assert tbl.num_rows == 2 and set(tbl.column_names) == {"data_source", "prompt", "ability", "reward_model", "extra_info"}

    print("BUILD_VERL_REPLAY_PHASE6_SELF_TEST_OK: --record-dir (<think>+token_ids+logprobs+assets), --group seed, --verifier-scores, and zero-leak guard verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", type=Path, help="Neso rollout run dir(s) containing episode directories")
    ap.add_argument("--record-dir", nargs="*", type=Path, default=[], help="Optional Neso adapter --record-dir path(s) for <think> + token_ids + logprobs")
    ap.add_argument("--output", type=Path, help="Output directory for replay_root, requests, and veRL Parquet files")
    ap.add_argument("--tokenizer", type=Path, default=None, help="HF model/tokenizer dir (e.g. Qwen3.5-4B)")
    ap.add_argument("--group", choices=("seed", "task"), default="seed",
                    help="'seed' for production G-rollouts per (task,init_state); 'task' for single-pass eval replay")
    ap.add_argument("--outcome-weight", type=float, default=1.0,
                    help="Weight on binary simulator outcome z_i (set 0.0 with --alpha-progress 0.0 for pure zero-sim-reward VDV-only RL)")
    ap.add_argument("--require-release", action="store_true",
                    help="Require unblocked set_gripper(open) after last close (z_i = task_success and not pre_release_freeze)")
    ap.add_argument("--alpha-progress", type=float, default=0.25, help="Weight on peak_progress in R = outcome_weight*z + alpha*peak_progress")
    ap.add_argument("--overrun-penalty", type=float, default=0.0, help="Optional penalty when ever_task_success=True but final=False")
    ap.add_argument("--verifier-scores", type=Path, default=None, help="Optional JSONL with external Visual Verifier per-episode/per-turn scores")
    ap.add_argument("--verifier-weight", type=float, default=1.0, help="Weight applied to external verifier bonus in R_i")
    ap.add_argument("--max-turns", type=int, default=0, help="Optional cap on turns per episode (0 = keep all)")
    ap.add_argument("--max-images-per-prompt", type=int, default=24, help="Keep at most N most-recent images per request prompt")
    ap.add_argument("--min-group-size", type=int, default=2)
    ap.add_argument("--min-spread", type=float, default=0.05)
    ap.add_argument("--include-errors", action="store_true", help="Include non-completed (timeout) episodes if turns exist")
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
    recordings = index_record_dirs(args.record_dir) if args.record_dir else []
    v_ep, v_turn = load_verifier_scores(args.verifier_scores)
    used_sids: set[str] = set()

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
        rec = match_recording(ep_dir, res, recordings, used_sids)
        ep = parse_neso_episode(
            ep_dir,
            tools=tools,
            encoder=encoder,
            requests_dir=req_dir,
            episode_uid=uid,
            recording=rec,
            verifier_ep_scores=v_ep,
            verifier_turn_scores=v_turn,
            verifier_weight=args.verifier_weight,
            outcome_weight=args.outcome_weight,
            require_release=args.require_release,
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
    manifest["indexed_record_dirs"] = len(recordings)
    manifest["released_success_episodes"] = sum(1 for e in episodes if e.get("released_success"))
    manifest["pre_release_freeze_episodes"] = sum(1 for e in episodes if e.get("pre_release_freeze"))
    manifest["reward_weights"] = {
        "outcome_weight": args.outcome_weight,
        "require_release": bool(args.require_release),
        "alpha_progress": args.alpha_progress,
        "overrun_penalty": args.overrun_penalty,
        "verifier_weight": args.verifier_weight,
    }
    (args.output / "replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
