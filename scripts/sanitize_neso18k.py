#!/usr/bin/env python3
"""Sanitize molinx-ai/Neso-18K Parquet shards for oracle-free RUA SFT (Run C).

Removes simulator `task_success` oracle leakage from tool outputs and assistant
reasoning/text so SFT matches the schema-safe oracle-masked MCP harness
(`patches/mask_task_success.patch`).

Modes:
  --mode strict-filter  Drop any trajectory whose assistant reasoning/text
                        references oracle signals, contains a blocked
                        post-success error turn, or ends in a pre-release
                        touchdown freeze (full/placing tasks without an
                        unblocked final `set_gripper(open)`).
  --mode rewrite-clean  Strip `task_success` from all tool outputs, prune
                        blocked post-success turns, strip literal `<|im_end|>`,
                        and scrub oracle-referencing clauses from assistant
                        turns. Optionally `--drop-mid-oracle` drops rows with
                        mid-episode (pre-success) oracle reliance, and
                        `--require-release` keeps only full/placing rows that
                        physically release the gripper.

Outputs CaPtain-SFT-compatible JSONL (with extracted PNGs under `--image-dir`
when reading Parquet shards) and prints exact yield + diff statistics.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

# Hard-banned oracle patterns that must NEVER survive sanitization.
FORBIDDEN_PATTERNS = re.compile(
    r"task_success"
    r"|Task objective is already complete"
    r"|Task success reported"
    r"|success condition",
    re.IGNORECASE,
)

# Broader oracle-reference phrases scrubbed in rewrite-clean mode.
BROAD_ORACLE_RE = re.compile(
    r"task_success"
    r"|Task objective is already complete"
    r"|Task success reported"
    r"|success condition\w*"
    r"|already been completed"
    r"|already complete"
    r"|action was rejected"
    r"|further action will (?:result|return|be rejected|fail)"
    r"|reported (?:task )?success"
    r"|confirmed (?:as )?true",
    re.IGNORECASE,
)

BLOCKED_ERR_MARKER = "Task objective is already complete"
ACTION_TOOLS = frozenset({
    "mcp__robot.move_by",
    "mcp__robot.move_to",
    "mcp__robot.set_gripper",
    "move_by",
    "move_to",
    "set_gripper",
})
GRIPPER_TOOLS = frozenset({"mcp__robot.set_gripper", "set_gripper"})


def oracle_free_robot_tools() -> list[dict[str, Any]]:
    """6-tool MCP contract matching `patches/mask_task_success.patch` (zero `task_success`)."""
    vec3 = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
    return [
        {
            "type": "function",
            "function": {
                "name": "mcp__robot.init",
                "description": (
                    "Initializes the actor-assigned episode by resetting the environment and returns "
                    "{environment_info, observation} with initial measured EEF state and RGB images."
                ),
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp__robot.get_observation",
                "description": (
                    "Requires an initialized episode. Returns {state, images}: measured EEF state "
                    "and RGB camera images without advancing physics."
                ),
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp__robot.get_environment_info",
                "description": (
                    "Requires an initialized episode. Returns environment metadata, coordinate "
                    "frames, units, and available RGB camera views."
                ),
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp__robot.move_by",
                "description": (
                    "Requires an initialized episode. Move relative to the measured entry EEF pose "
                    "in the arm base_link frame. Returns {observation}; verify task completion "
                    "visually from the returned observation and stop calling tools when finished."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "eef_position_delta": {**vec3, "description": "Relative [dx, dy, dz] in metres."},
                        "eef_rotation_delta_deg": {**vec3, "description": "Relative [rx, ry, rz] Euler degrees."},
                    },
                    "minProperties": 1,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp__robot.move_to",
                "description": (
                    "Requires an initialized episode. Move to an absolute EEF pose in the arm "
                    "base_link frame. Returns {observation}; verify task completion visually from "
                    "the returned observation and stop calling tools when finished."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "eef_position": {**vec3, "description": "Absolute [x, y, z] in metres."},
                        "eef_rotation_deg": {**vec3, "description": "Absolute [rx, ry, rz] Euler degrees."},
                    },
                    "minProperties": 1,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp__robot.set_gripper",
                "description": (
                    "Requires an initialized episode. Open or close the gripper while holding the "
                    "current end-effector pose. Returns {observation}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"gripper": {"enum": ["close", "open"]}},
                    "required": ["gripper"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def msg_text(msg: dict[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def count_msg_images(msg: dict[str, Any]) -> int:
    c = msg.get("content")
    if not isinstance(c, list):
        return 0
    return sum(1 for b in c if isinstance(b, dict) and b.get("type") == "image")


def classify_task_kind(messages: list[dict[str, Any]]) -> str:
    users = [
        msg_text(m)
        for m in messages
        if m.get("role") == "user" and "<environment_context>" not in msg_text(m)
    ]
    blob = " ".join(users).lower()
    has_place = ("place it on" in blob) or ("place the black bowl" in blob)
    has_pick = ("pick up" in blob) or ("pick the" in blob) or ("grasp" in blob) or ("lift" in blob)
    if has_place and has_pick:
        return "full_task"
    if has_place:
        return "placing_subtask"
    if has_pick:
        return "picking_subtask"
    return "other"


def _strip_task_success_from_text(text: str) -> tuple[str, bool, bool | None]:
    """Remove `"task_success": bool` from a Codex-wrapped or raw JSON MCP tool text block.

    Falls back to regex scrubbing for non-JSON tool outputs (e.g., shell dumps or error strings).
    Returns (cleaned_text, had_task_success, original_task_success_value).
    """
    idx = text.find("{")
    if idx >= 0:
        prefix, body = text[:idx], text[idx:]
        try:
            obj = json.loads(body)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and "task_success" in obj:
            orig_val = obj.pop("task_success")
            cleaned = prefix + json.dumps(obj, ensure_ascii=False)
            if not FORBIDDEN_PATTERNS.search(cleaned):
                return cleaned, True, orig_val if isinstance(orig_val, bool) else None
            text = cleaned
    if not FORBIDDEN_PATTERNS.search(text):
        return text, False, None
    # Regex fallback for non-JSON tool outputs (e.g., bash stdout or capture-failure error strings)
    cleaned = re.sub(r'"task_success"\s*:\s*(?:true|false|null)\s*,\s*', "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r',\s*"task_success"\s*:\s*(?:true|false|null)', "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\s*\(task_success=(?:True|False)\)', "", cleaned)
    cleaned = FORBIDDEN_PATTERNS.sub("[redacted]", cleaned)
    return cleaned, True, None


def _extract_gripper_from_tool_text(text: str) -> float | None:
    idx = text.find("{")
    if idx < 0:
        return None
    try:
        obj = json.loads(text[idx:])
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    obs = obj.get("observation") if "observation" in obj else (obj if "state" in obj else None)
    if not isinstance(obs, dict):
        return None
    val = (obs.get("state") or {}).get("gripper")
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None


def _scrub_oracle_sentences(text: str, *, fallback: str = "") -> tuple[str, int]:
    """Remove sentences/lines referencing oracle signals while preserving visual/spatial reasoning."""
    if not text:
        return text, 0
    if not BROAD_ORACLE_RE.search(text):
        return text, 0
    removed = 0
    kept_paragraphs: list[str] = []
    for para in text.split("\n"):
        if not para.strip():
            kept_paragraphs.append("")
            continue
        # Split on sentence boundaries (. ! ? or em-dash clauses)
        sentences = re.split(r"(?<=[.!?])\s+", para)
        kept_sents: list[str] = []
        for sent in sentences:
            if BROAD_ORACLE_RE.search(sent):
                # Try salvaging clean clause before a trailing ", and the success condition..." / "— the success condition..."
                clause = re.split(
                    r"\s*(?:,|;|—|--)\s*(?:and\s+|with\s+|but\s+|since\s+|however\s+)?(?:the\s+)?(?:`?task_success`?|success condition|Task objective|already complete)",
                    sent,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip()
                if clause and len(clause) >= 12 and not BROAD_ORACLE_RE.search(clause):
                    if clause[-1] not in ".!?":
                        clause += "."
                    kept_sents.append(clause)
                removed += 1
            else:
                kept_sents.append(sent)
        if kept_sents:
            kept_paragraphs.append(" ".join(kept_sents))
    cleaned = "\n".join(kept_paragraphs).strip()
    # Collapse excessive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # Final safety pass: if any residual forbidden phrase remained, fall back cleanly
    if FORBIDDEN_PATTERNS.search(cleaned):
        cleaned = ""
        removed += 1
    if not cleaned and fallback:
        cleaned = fallback
    return cleaned, removed


def analyze_and_sanitize_trajectory(
    messages: list[dict[str, Any]],
    images: list[Any] | None,
    *,
    mode: str,
    drop_mid_oracle: bool = False,
    require_release: bool = False,
    strip_literal_im_end: bool = True,
) -> tuple[list[dict[str, Any]] | None, list[Any] | None, dict[str, Any]]:
    """Inspect and sanitize one trajectory.

    Returns `(sanitized_messages, sanitized_images, report)`.
    If dropped by filter rules, returns `(None, None, report)`.
    """
    msgs = copy.deepcopy(messages)
    imgs = list(images) if images is not None else None
    task_kind = classify_task_kind(msgs)

    # First pass: locate first task_success=true, blocked turns, assistant oracle refs, and gripper release state.
    first_ts_true_idx = len(msgs)
    blocked_tool_indices: set[int] = set()
    tool_ts_count = 0
    action_history: list[tuple[str, Any, bool, float | None]] = []
    pending_calls: list[tuple[str, Any]] = []

    for i, m in enumerate(msgs):
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                pending_calls.append((fn.get("name", ""), fn.get("arguments", {})))
        elif role == "tool":
            txt = msg_text(m)
            blocked = BLOCKED_ERR_MARKER in txt
            if blocked:
                blocked_tool_indices.add(i)
            else:
                _, had_ts, ts_val = _strip_task_success_from_text(txt)
                if had_ts:
                    tool_ts_count += 1
                if ts_val is True and first_ts_true_idx == len(msgs):
                    first_ts_true_idx = i
            grip = _extract_gripper_from_tool_text(txt)
            cname, cargs = pending_calls.pop(0) if pending_calls else ("unknown", {})
            if cname in ACTION_TOOLS:
                action_history.append((cname, cargs, blocked, grip))

    asst_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    last_asst_idx = asst_indices[-1] if asst_indices else -1

    asst_any_oracle = False
    asst_mid_oracle = False
    for i in asst_indices:
        rc = msgs[i].get("reasoning_content") or ""
        ct = msg_text(msgs[i])
        if FORBIDDEN_PATTERNS.search(rc) or FORBIDDEN_PATTERNS.search(ct) or BROAD_ORACLE_RE.search(rc) or BROAD_ORACLE_RE.search(ct):
            asst_any_oracle = True
            if i < first_ts_true_idx and i != last_asst_idx:
                asst_mid_oracle = True

    last_action = action_history[-1] if action_history else None
    last_unblocked = next((a for a in reversed(action_history) if not a[2]), None)
    last_unblocked_is_open = bool(
        last_unblocked is not None
        and last_unblocked[0] in GRIPPER_TOOLS
        and isinstance(last_unblocked[1], dict)
        and last_unblocked[1].get("gripper") == "open"
    )
    final_grip = last_unblocked[3] if last_unblocked is not None else None
    is_place_or_full = task_kind in ("full_task", "placing_subtask")
    ended_blocked = bool(last_action and last_action[2])
    unreleased_gripper = is_place_or_full and (not last_unblocked_is_open) and (final_grip is None or final_grip < 0.05)
    pre_release_freeze = ended_blocked or unreleased_gripper

    report: dict[str, Any] = {
        "task_kind": task_kind,
        "tool_ts_stripped": tool_ts_count,
        "blocked_turns_removed": 0,
        "oracle_sentences_scrubbed": 0,
        "had_asst_oracle": asst_any_oracle,
        "had_mid_oracle": asst_mid_oracle,
        "ended_blocked": ended_blocked,
        "unreleased_gripper": unreleased_gripper,
        "pre_release_freeze": pre_release_freeze,
        "kept": False,
        "drop_reason": None,
    }

    if mode == "strict-filter":
        reasons = []
        if asst_any_oracle:
            reasons.append("assistant_oracle_mention")
        if blocked_tool_indices:
            reasons.append("blocked_post_success_turn")
        if pre_release_freeze:
            reasons.append("pre_release_touchdown_freeze")
        if reasons:
            report["drop_reason"] = "+".join(reasons)
            return None, None, report
    elif mode == "rewrite-clean":
        if drop_mid_oracle and asst_mid_oracle:
            report["drop_reason"] = "mid_episode_oracle_mention"
            return None, None, report
        if require_release and unreleased_gripper:
            report["drop_reason"] = "unreleased_gripper"
            return None, None, report
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    # Determine which messages to drop (blocked tool turns + their triggering assistant tool-call turns)
    drop_indices: set[int] = set()
    for ti in sorted(blocked_tool_indices):
        drop_indices.add(ti)
        # Drop the immediately preceding assistant turn if it only issued the blocked call
        if ti - 1 >= 0 and msgs[ti - 1].get("role") == "assistant" and msgs[ti - 1].get("tool_calls"):
            if len(msgs[ti - 1]["tool_calls"]) == 1:
                drop_indices.add(ti - 1)
    report["blocked_turns_removed"] = len(blocked_tool_indices)

    # Walk messages in order while keeping image list perfectly aligned.
    new_msgs: list[dict[str, Any]] = []
    new_imgs: list[Any] | None = [] if imgs is not None else None
    img_cursor = 0

    for i, m in enumerate(msgs):
        n_im = count_msg_images(m)
        msg_imgs = imgs[img_cursor : img_cursor + n_im] if imgs is not None else []
        img_cursor += n_im

        if i in drop_indices:
            continue

        role = m.get("role")
        if role == "tool":
            c = m.get("content")
            if isinstance(c, str):
                m["content"], _, _ = _strip_task_success_from_text(c)
            elif isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
                        b["text"], _, _ = _strip_task_success_from_text(b["text"])
        elif role == "assistant":
            is_final = (i == last_asst_idx)
            # Strip literal <|im_end|> from content (Neso-18K artifact)
            if strip_literal_im_end and isinstance(m.get("content"), str):
                m["content"] = m["content"].replace("<|im_end|>", "").rstrip()
            if mode == "rewrite-clean":
                if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                    fb_rc = (
                        "Based on the current camera observations, the target object is in place and the task is complete."
                        if is_final
                        else "Inspecting the current camera observations to plan the next adjustment."
                    )
                    m["reasoning_content"], n_rm = _scrub_oracle_sentences(m["reasoning_content"], fallback=fb_rc)
                    report["oracle_sentences_scrubbed"] += n_rm
                if isinstance(m.get("content"), str) and m["content"]:
                    fb_ct = "Task complete." if is_final else ""
                    m["content"], n_rm = _scrub_oracle_sentences(m["content"], fallback=fb_ct)
                    report["oracle_sentences_scrubbed"] += n_rm
                elif isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
                            fb_ct = "Task complete." if is_final else ""
                            b["text"], n_rm = _scrub_oracle_sentences(b["text"], fallback=fb_ct)
                            report["oracle_sentences_scrubbed"] += n_rm

        new_msgs.append(m)
        if new_imgs is not None:
            new_imgs.extend(msg_imgs)

    # Hard verification: zero forbidden oracle strings anywhere & exact image alignment
    serialized = json.dumps(new_msgs, ensure_ascii=False)
    match = FORBIDDEN_PATTERNS.search(serialized)
    if match:
        raise AssertionError(f"Sanitization leak detected ({match.group(0)!r}) in sanitized messages")
    if new_imgs is not None:
        expected_imgs = sum(count_msg_images(m) for m in new_msgs)
        if len(new_imgs) != expected_imgs:
            raise AssertionError(f"Image count mismatch: {len(new_imgs)} vs {expected_imgs} image blocks")

    report["kept"] = True
    return new_msgs, new_imgs, report


def _run_self_test() -> int:
    """Unit-test both strict-filter and rewrite-clean modes on realistic synthetic fixtures."""
    tools = oracle_free_robot_tools()
    assert not FORBIDDEN_PATTERNS.search(json.dumps(tools)), "Oracle-free tool schema leaked forbidden string!"

    # Fixture 1: Contaminated trajectory with mid-episode retry + blocked set_gripper + oracle terminal turn
    contaminated_msgs = [
        {"role": "system", "content": "You are a robot assistant."},
        {"role": "user", "content": "pick up the black bowl on the ramekin and place it on the plate"},
        {
            "role": "assistant",
            "reasoning_content": "Init robot.",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "mcp__robot.init", "arguments": {}}}],
        },
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": 'Wall time: 0.1s\nOutput:\n{"environment_info": {}, "observation": {"state": {"gripper": 0.08}, "images": {"main": {}}}}'},
                {"type": "image", "detail": "auto"},
            ],
        },
        {
            "role": "assistant",
            "reasoning_content": "Move to plate. However, task_success is still false. Let me adjust.",
            "content": "Adjusting position.",
            "tool_calls": [{"type": "function", "function": {"name": "mcp__robot.move_by", "arguments": {"eef_position_delta": [0.0, 0.0, -0.03]}}}],
        },
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": 'Wall time: 1.0s\nOutput:\n{"task_success": true, "observation": {"state": {"gripper": 0.004}, "images": {"main": {}}}}'},
                {"type": "image", "detail": "auto"},
            ],
        },
        {
            "role": "assistant",
            "reasoning_content": "task_success is now true. Opening gripper.",
            "content": "Task success reported. Opening the gripper.",
            "tool_calls": [{"type": "function", "function": {"name": "mcp__robot.set_gripper", "arguments": {"gripper": "open"}}}],
        },
        {
            "role": "tool",
            "content": [{"type": "text", "text": "Wall time: 0.01s\nOutput:\nRuntimeError: Task objective is already complete"}],
        },
        {
            "role": "assistant",
            "reasoning_content": "The reason the final gripper-opening action was rejected is that the task had already been completed. The bowl is on the plate.",
            "content": "Task complete. The black bowl is on the plate, and the success condition is satisfied.<|im_end|>",
        },
    ]
    imgs1 = [b"png0", b"png1"]

    # strict-filter MUST drop Fixture 1
    out_m, out_i, rep = analyze_and_sanitize_trajectory(contaminated_msgs, imgs1, mode="strict-filter")
    assert out_m is None and out_i is None and not rep["kept"], f"strict-filter should drop contaminated row: {rep}"

    # rewrite-clean (default) MUST keep Fixture 1, drop blocked turn + pair, strip task_success & <|im_end|>, preserve 2 images
    out_m, out_i, rep = analyze_and_sanitize_trajectory(contaminated_msgs, imgs1, mode="rewrite-clean")
    assert out_m is not None and out_i == imgs1 and rep["kept"], f"rewrite-clean failed: {rep}"
    assert rep["blocked_turns_removed"] == 1
    assert rep["tool_ts_stripped"] == 1
    blob = json.dumps(out_m)
    assert not FORBIDDEN_PATTERNS.search(blob), f"Forbidden string leaked: {blob}"
    assert "<|im_end|>" not in blob, "Literal <|im_end|> survived"
    assert len(out_m) == len(contaminated_msgs) - 2, f"Expected 2 blocked-pair turns pruned, got {len(out_m)}"

    # rewrite-clean + drop_mid_oracle MUST drop Fixture 1
    out_m2, _, rep2 = analyze_and_sanitize_trajectory(contaminated_msgs, imgs1, mode="rewrite-clean", drop_mid_oracle=True)
    assert out_m2 is None and rep2["drop_reason"] == "mid_episode_oracle_mention"

    # Fixture 2: Truly clean trajectory (tool JSON still had task_success, but assistant never mentions it & cleanly opens gripper)
    clean_msgs = [
        {"role": "system", "content": "You are a robot assistant."},
        {"role": "user", "content": "pick up the black bowl and place it on the plate"},
        {
            "role": "assistant",
            "reasoning_content": "Opening the gripper to release the bowl onto the plate.",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "mcp__robot.set_gripper", "arguments": {"gripper": "open"}}}],
        },
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": 'Wall time: 0.5s\nOutput:\n{"task_success": true, "observation": {"state": {"gripper": 0.078}, "images": {"main": {}}}}'},
                {"type": "image", "detail": "auto"},
            ],
        },
        {
            "role": "assistant",
            "reasoning_content": "In the main camera view, the black bowl is resting squarely on the plate and the gripper is open.",
            "content": "Done — the black bowl is placed on the plate.<|im_end|>",
        },
    ]
    out_cm, out_ci, rep_c = analyze_and_sanitize_trajectory(clean_msgs, [b"pngA"], mode="strict-filter")
    assert out_cm is not None and out_ci == [b"pngA"] and rep_c["kept"], f"strict-filter rejected clean row: {rep_c}"
    assert not FORBIDDEN_PATTERNS.search(json.dumps(out_cm))
    assert "<|im_end|>" not in json.dumps(out_cm)

    print("SELF_TEST_OK: strict-filter and rewrite-clean verified with zero task_success leakage and exact image alignment.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", type=Path, help="Input Neso-18K Parquet shard(s) or JSONL file(s)")
    ap.add_argument("--output", type=Path, help="Output JSONL path (CaPtain-SFT compatible)")
    ap.add_argument("--image-dir", type=Path, default=None, help="Directory to write extracted PNG images (for Parquet inputs)")
    ap.add_argument("--mode", choices=("strict-filter", "rewrite-clean"), default="rewrite-clean")
    ap.add_argument("--drop-mid-oracle", action="store_true", help="In rewrite-clean mode, drop trajectories with pre-success oracle mentions")
    ap.add_argument("--require-release", action="store_true", help="In rewrite-clean mode, require physical gripper release on full/placing tasks")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of input rows to process")
    ap.add_argument("--show-diffs", type=int, default=2, help="Print up to N before/after terminal turn examples")
    ap.add_argument("--self-test", action="store_true", help="Run unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is set")

    tools = oracle_free_robot_tools()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.image_dir is not None:
        args.image_dir.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    drop_reasons = Counter()
    diff_examples: list[dict[str, Any]] = []
    processed = 0

    def iter_rows():
        for path in args.input:
            if path.suffix == ".parquet":
                import pyarrow.parquet as pq

                pf = pq.ParquetFile(path)
                cols = ["id", "messages", "images"] if args.image_dir is not None else ["id", "messages"]
                for batch in pf.iter_batches(batch_size=32, columns=cols):
                    d = batch.to_pydict()
                    for idx in range(len(d["id"])):
                        yield d["id"][idx], json.loads(d["messages"][idx]), (d["images"][idx] if "images" in d else None)
            else:
                with path.open() as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
                        yield row.get("id", f"row-{processed}"), msgs, row.get("images")

    with args.output.open("w", encoding="utf-8") as wf:
        for rid, orig_msgs, raw_imgs in iter_rows():
            if args.limit and processed >= args.limit:
                break
            processed += 1
            counts["total"] += 1

            san_msgs, san_imgs, rep = analyze_and_sanitize_trajectory(
                orig_msgs,
                raw_imgs,
                mode=args.mode,
                drop_mid_oracle=args.drop_mid_oracle,
                require_release=args.require_release,
            )
            if san_msgs is None:
                counts["dropped"] += 1
                drop_reasons[rep["drop_reason"]] += 1
                continue

            counts["kept"] += 1
            counts["tool_ts_stripped"] += rep["tool_ts_stripped"]
            counts["blocked_turns_removed"] += rep["blocked_turns_removed"]
            counts["oracle_sentences_scrubbed"] += rep["oracle_sentences_scrubbed"]

            image_paths: list[str] = []
            if args.image_dir is not None and san_imgs is not None:
                ep_dir = args.image_dir / rid
                ep_dir.mkdir(parents=True, exist_ok=True)
                for j, im in enumerate(san_imgs):
                    raw_bytes = im["bytes"] if isinstance(im, dict) else im
                    rel = f"{rid}/{j:04d}.png"
                    (args.image_dir / rel).write_bytes(raw_bytes)
                    image_paths.append(rel)

            out_row = {
                "id": rid,
                "tools": tools,
                "messages": san_msgs,
                **({"images": image_paths} if args.image_dir is not None else {}),
                "meta": {
                    "source": "neso18k_sanitized",
                    "mode": args.mode,
                    "task_kind": rep["task_kind"],
                    "blocked_turns_removed": rep["blocked_turns_removed"],
                    "oracle_sentences_scrubbed": rep["oracle_sentences_scrubbed"],
                    "pre_release_freeze": rep["pre_release_freeze"],
                },
            }
            line_out = json.dumps(out_row, ensure_ascii=False)
            if FORBIDDEN_PATTERNS.search(line_out):
                raise AssertionError(f"Post-write verification failed on {rid}")
            wf.write(line_out + "\n")

            if len(diff_examples) < args.show_diffs and (rep["blocked_turns_removed"] or rep["oracle_sentences_scrubbed"]):
                diff_examples.append({
                    "id": rid,
                    "before_last_rc": (orig_msgs[-1].get("reasoning_content") or "")[:240],
                    "after_last_rc": (san_msgs[-1].get("reasoning_content") or "")[:240],
                    "before_last_ct": msg_text(orig_msgs[-1])[:200],
                    "after_last_ct": msg_text(san_msgs[-1])[:200],
                    "blocked_removed": rep["blocked_turns_removed"],
                    "sentences_scrubbed": rep["oracle_sentences_scrubbed"],
                })

    summary = {
        "mode": args.mode,
        "drop_mid_oracle": args.drop_mid_oracle,
        "require_release": args.require_release,
        "total": counts["total"],
        "kept": counts["kept"],
        "dropped": counts["dropped"],
        "yield_pct": round(100.0 * counts["kept"] / max(1, counts["total"]), 2),
        "tool_ts_stripped": counts["tool_ts_stripped"],
        "blocked_turns_removed": counts["blocked_turns_removed"],
        "oracle_sentences_scrubbed": counts["oracle_sentences_scrubbed"],
        "drop_reasons": dict(drop_reasons),
    }
    print(json.dumps(summary, indent=2))
    if diff_examples:
        print("\n--- Diff Examples ---")
        for ex in diff_examples:
            print(json.dumps(ex, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
