#!/usr/bin/env python3
"""Phase 12 Controlled Sweep Harness: Multi-Pose Action Chunking + Bounded Visual State Folding.

Supports BOTH backbones under strictly fair, zero-oracle conditions:
  1. `--backend pear`: `mit-han-lab/Qwen3.8-27B-PEAR` exact native `PROMPT=plain` protocol
     (verbatim `system_prompt.md` + `libero/environment_prompt.md`, ZERO privileged `asset_cards`,
     512x512 180-deg rotated `[agentview]`/`[wrist]` frames, `left<->right` mirrored task instruction,
     and PEAR's verbatim closed-loop `MotionController` via persistent CPU-only `pear_libero_worker.py`).
  2. `--backend neso`: `molinx-ai/Neso-4B` via `Neso-masked`'s oracle-masked `EnvironmentWorker` MCP
     with hard `saw_ts_in_resp == 0` runtime assertion.

Controlled Factors:
  - Visual History Folding (`--visual-window W`, W in {0(=full/inf), 4, 2, 1}):
    Keeps [Turn 0 init frames + last W observation turns' frames] and folds older turns' PNGs into
    compact 1-line kinematic summaries (`[Folded Turn t: executed ..., resulting eef=..., grip=...]`).
  - Multi-Pose Action Chunking (`--chunk-mode {fixed, adaptive}`, `--chunk-k K` in {1, 2, 3, 4}):
    K=1 uses the 100% unmodified native prompt. K>1 / adaptive allows a JSON list of 1..K sequential
    actions executed back-to-back in the simulator with zero-parameter physical interrupt (aborting
    remaining queued sub-actions on simulator `outcome != "reached"`, contact/stall/error, gripper
    state transition, or episode `done=True`).

End-to-End Wall-Clock Telemetry (per-episode `result.json` + aggregate `sweep_summary.json`):
  - `final_sr`, `decision_calls`, `physical_actions_executed`, `avg_chunk_size`, `interrupts_triggered`
  - `total_wall_sec`, `effective_robot_time_sec` (`llm_thinking_sec + sim_physical_motion_sec`)
  - `llm_thinking_sec` (`prefill_ttft_sec` + `decode_sec`), `sim_physical_motion_sec` (`native_steps / 20.0`),
    `sim_wall_sec`, `wait_stall_ratio = llm_thinking_sec / (llm_thinking_sec + sim_physical_motion_sec)`
  - `sr_at_wall_clock` and `sr_at_effective_time` at T in {10, 20, 30, 45, 60, 90, 120, "inf"}
  - `total_output_tokens`, `total_prefill_tokens`, `total_images_sent`, `parse_error_rate`
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def parse_int_spec(spec: str) -> list[int]:
    """Parse comma-separated ints and inclusive ranges (e.g., '5-29', '0,1,2', '0-2,5-7')."""
    out: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid descending int range: {tok!r}")
            vals = range(lo, hi + 1)
        else:
            vals = (int(tok),)
        for v in vals:
            if v not in seen:
                seen.add(v)
                out.append(v)
    return out


def _save_turn_frames(
    out_dir: Path,
    ep_id: str,
    turn_idx: int,
    cam_names: tuple[str, ...],
    images_b64: list[str],
) -> list[str]:
    """Save turn RGB PNGs under `<out_dir>/frames/<ep_id>/t{turn:03d}_{cam}.png` and return relative paths."""
    frame_dir = out_dir / "frames" / ep_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    rel_paths: list[str] = []
    for cam, b64 in zip(cam_names, images_b64):
        fname = f"t{turn_idx:03d}_{cam}.png"
        fpath = frame_dir / fname
        fpath.write_bytes(base64.b64decode(b64))
        rel_paths.append(f"frames/{ep_id}/{fname}")
    return rel_paths

# ---------------------------------------------------------------------------
# Verbatim PEAR Native Prompts (`PROMPT=plain`, ZERO privileged asset_cards)
# ---------------------------------------------------------------------------

PEAR_SYSTEM_PROMPT_TEMPLATE = """You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

{environment}## TASK

{instruction}"""

PEAR_LIBERO_ENV_PROMPT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, +x points toward the bottom of its image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, +x points toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet."
)

PEAR_REMINDER_K1 = "The current camera frames follow. End your response with one json block containing the next action."

PEAR_SCHEMA: dict[str, tuple[str, ...]] = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
}

NESO_SYSTEM_PROMPT_K1 = (
    "You are a precise, safe robot manipulation agent controlling a 7-DoF Franka arm via the configured "
    "MCP server `robot` (`mcp__robot.init`, `mcp__robot.move_by`, `mcp__robot.move_to`, `mcp__robot.set_gripper`, "
    "`mcp__robot.get_observation`, `mcp__robot.get_environment_info`). "
    "Start by calling `mcp__robot.init` to reset the scene and inspect the `main` and `wrist` RGB views. "
    "Use exact parameter names: `mcp__robot.move_by` takes `eef_position_delta: [dx, dy, dz]` (metres) and/or "
    "`eef_rotation_delta_deg: [rx, ry, rz]`; `mcp__robot.move_to` takes `eef_position: [x, y, z]` and/or "
    "`eef_rotation_deg: [rx, ry, rz]`; `mcp__robot.set_gripper` takes `gripper: 'open' | 'close'`. "
    "Verify visually from BOTH cameras that the target object rests stably on the goal AND that the gripper "
    "is opened and lifted clear before stopping. When finished, reply with a short final confirmation WITHOUT calling any tool."
)

LIBERO_SPATIAL_10_TASKS = [
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
]

WALL_CLOCK_BUDGETS: tuple[float | None, ...] = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, 300.0, None)
LIBERO_CONTROL_HZ = 20.0


# ---------------------------------------------------------------------------
# Prompt Builders (K=1 verbatim; K>1 / adaptive minimal chunking addendum)
# ---------------------------------------------------------------------------


def build_pear_prompts(instruction: str, *, chunk_mode: str, chunk_k: int) -> tuple[str, str]:
    section = f"## ENVIRONMENT\n\n{PEAR_LIBERO_ENV_PROMPT}\n\n"
    base_sys = PEAR_SYSTEM_PROMPT_TEMPLATE.replace("{environment}", section).replace("{instruction}", instruction)
    if chunk_k <= 1 and chunk_mode == "fixed":
        return base_sys, PEAR_REMINDER_K1

    if chunk_mode == "adaptive":
        addendum = (
            f"\n\n## MULTI-STEP ACTION CHUNKING (ADAPTIVE, UP TO {chunk_k} STEPS)\n\n"
            f"You may output EITHER a single action object `{{...}}` OR a JSON list of 1 to {chunk_k} sequential "
            f"action objects `[action_1, ..., action_k]` inside your single fenced ```json block. "
            f"Sequential actions execute back-to-back without waiting for new images, and automatically stop early "
            f"if contact/obstruction halts the arm, the gripper opens/closes, or the task finishes. "
            f"Use 2 to {chunk_k} chained actions during unobstructed open-space approach, lift, or transport; "
            f"use 1 careful single action during fine alignment, grasping, insertion, or placement."
        )
        reminder = (
            f"The current camera frames follow. End your response with one json block containing 1 to {chunk_k} "
            f"sequential actions (a single action object for precision steps, or a JSON list of 2-{chunk_k} actions "
            f"for unobstructed motion)."
        )
    else:
        addendum = (
            f"\n\n## MULTI-STEP ACTION CHUNKING (UP TO {chunk_k} STEPS)\n\n"
            f"You may output a JSON list of 1 to {chunk_k} sequential action objects `[action_1, ..., action_k]` "
            f"(or a single action object `{{...}}`) inside your single fenced ```json block. "
            f"Each action uses the exact same `{{\"arm\": ..., \"gripper\": ...}}` relative-delta schema and executes "
            f"back-to-back without waiting for new images; execution automatically stops early if contact/obstruction "
            f"halts the arm, the gripper opens/closes, or the task finishes. Prefer planning {chunk_k} sequential "
            f"actions when the path is clear."
        )
        reminder = (
            f"The current camera frames follow. End your response with one json block containing a JSON list of "
            f"1 to {chunk_k} sequential actions."
        )
    return base_sys + addendum, reminder


def build_neso_system_prompt(*, chunk_mode: str, chunk_k: int) -> str:
    if chunk_k <= 1 and chunk_mode == "fixed":
        return NESO_SYSTEM_PROMPT_K1
    if chunk_mode == "adaptive":
        return (
            NESO_SYSTEM_PROMPT_K1
            + f" MULTI-STEP CHUNKING: After `init`, you may emit 1 to {chunk_k} sequential tool calls in a single "
            f"response (executed back-to-back, stopping early on any contact/error or gripper transition). "
            f"Chain 2 to {chunk_k} calls during unobstructed approach/lift/transport, and use 1 careful call during "
            f"fine alignment, grasping, or placement."
        )
    return (
        NESO_SYSTEM_PROMPT_K1
        + f" MULTI-STEP CHUNKING: After `init`, prefer emitting up to {chunk_k} sequential tool calls in a single "
        f"response when the motion path is clear (executed back-to-back, stopping early on any contact/error or "
        f"gripper transition)."
    )


# ---------------------------------------------------------------------------
# Controlled Visual History Folding: keep [Turn 0 init + last W turns]
# ---------------------------------------------------------------------------


def format_pear_state_compact(state: dict[str, dict[str, float]] | None) -> str:
    if not state:
        return "state=unknown"
    arm = state.get("arm") or {}
    grip = state.get("gripper") or {}
    return (
        f"eef=({arm.get('x', 0):.1f},{arm.get('y', 0):.1f},{arm.get('z', 0):.1f})cm "
        f"rpy=({arm.get('roll', 0):.2f},{arm.get('pitch', 0):.2f},{arm.get('yaw', 0):.2f})rad "
        f"grip={grip.get('width', 0):.1f}cm"
    )


def format_pear_chunk_compact(sub_results: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for sr in sub_results:
        act = sr.get("action") or {}
        arm = act.get("arm") or {}
        grip = act.get("gripper") or {}
        out = sr.get("outcome", "ok")
        parts.append(
            f"d=({arm.get('x', 0):+.1f},{arm.get('y', 0):+.1f},{arm.get('z', 0):+.1f},"
            f"g={grip.get('width', 0):+.1f})[{out}]"
        )
    return "; ".join(parts) if parts else "none"


class VisualFoldTracker:
    """Stateful visual-history folder supporting `sliding` and KV-friendly `periodic` modes.

    - `visual_window == 0`: keep ALL images (full unmodified visual history, 0 prefix mutations).
    - `fold_mode == "sliding"`: keeps Turn 0 (`obs_idx == 0`) + last `W` turns (`obs_idx > current - W`),
      advancing `folded_cutoff` every turn once `current_obs_idx > W` (mutates prompt prefix every turn).
    - `fold_mode == "periodic"` (Block-Periodic KV-Friendly Folding, window `W`, period `M`):
      Maintains `folded_cutoff` (starts at `0`, meaning turns `1..folded_cutoff` are folded and all turns
      `> folded_cutoff` plus Turn 0 keep their RGB images).
      While `num_unfolded_turns = current_obs_idx - folded_cutoff <= W + M - 1`, `folded_cutoff` stays
      FROZEN so the entire prior prompt prefix is byte-for-byte identical (Radix KV cache HIT!).
      Only when `num_unfolded_turns >= W + M` does `folded_cutoff` jump in one batch to
      `current_obs_idx - W`, folding the block `[old_cutoff + 1 .. new_cutoff]` down to compact text
      summaries and staying frozen for the next `M` turns.
    """

    def __init__(self, visual_window: int, fold_mode: str = "sliding", fold_period: int = 4) -> None:
        self.visual_window = int(visual_window)
        self.fold_mode = str(fold_mode)
        self.fold_period = max(1, int(fold_period))
        self.folded_cutoff: int = 0
        self.calls: int = 0
        self.prefix_mutated_turns: int = 0
        self.prefix_preserved_turns: int = 0
        self.fold_events: int = 0

    def apply(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, bool]:
        obs_indices: list[int] = [i for i, m in enumerate(messages) if m.get("_is_visual_obs")]
        current_obs_idx = len(obs_indices) - 1  # 0 for init obs, 1 for turn 1 obs, ...
        prev_cutoff = self.folded_cutoff

        if self.visual_window > 0 and current_obs_idx > 0:
            if self.fold_mode == "periodic":
                num_unfolded = current_obs_idx - self.folded_cutoff
                if num_unfolded >= self.visual_window + self.fold_period:
                    self.folded_cutoff = max(0, current_obs_idx - self.visual_window)
            else:
                if current_obs_idx > self.visual_window:
                    self.folded_cutoff = current_obs_idx - self.visual_window

        mutated = self.folded_cutoff != prev_cutoff
        if self.calls > 0:
            if mutated:
                self.prefix_mutated_turns += 1
                self.fold_events += 1
            else:
                self.prefix_preserved_turns += 1
        self.calls += 1

        # Keep Turn 0 (obs position 0) and any obs position > folded_cutoff
        folded_msg_indices = {
            obs_indices[pos] for pos in range(1, min(self.folded_cutoff + 1, len(obs_indices)))
        }

        cleaned: list[dict[str, Any]] = []
        images_sent = 0
        for idx, msg in enumerate(messages):
            base = {k: v for k, v in msg.items() if not k.startswith("_")}
            if idx in folded_msg_indices:
                summary = str(msg.get("_fold_summary") or "[Folded earlier observation]")
                cleaned.append({"role": base["role"], "content": summary})
                continue

            content = base.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "image_url":
                        images_sent += 1
            cleaned.append(base)
        return cleaned, images_sent, mutated


def fold_visual_history(
    messages: list[dict[str, Any]],
    visual_window: int,
) -> tuple[list[dict[str, Any]], int]:
    """Stateless sliding-window helper (backwards-compatible wrapper around VisualFoldTracker)."""
    tracker = VisualFoldTracker(visual_window=visual_window, fold_mode="sliding")
    cleaned, imgs, _ = tracker.apply(messages)
    return cleaned, imgs


# ---------------------------------------------------------------------------
# Schema-Safe Parsers (PEAR JSON block chunk & Neso OpenAI / Qwen XML tools)
# ---------------------------------------------------------------------------

FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
QWEN_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
QWEN_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
QWEN_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def validate_pear_action(action: Any) -> dict[str, dict[str, float]]:
    if not isinstance(action, dict) or set(action) != set(PEAR_SCHEMA):
        raise ValueError(f"Action must contain exact top-level keys {sorted(PEAR_SCHEMA)}")
    clean: dict[str, dict[str, float]] = {}
    for part, quantities in PEAR_SCHEMA.items():
        sub = action.get(part)
        if not isinstance(sub, dict) or set(sub) != set(quantities):
            raise ValueError(f"Action[{part!r}] must contain exact keys {list(quantities)}")
        clean[part] = {}
        for q in quantities:
            v = sub[q]
            if type(v) not in (int, float) or not math.isfinite(float(v)):
                raise ValueError(f"{part}.{q} must be a finite number, got {v!r}")
            clean[part][q] = float(v)
    return clean


def parse_pear_action_chunk(raw_content: str, *, max_k: int) -> list[dict[str, dict[str, float]]]:
    """Parse PEAR's final ```json block after </think> into 1..max_k validated actions."""
    answer = raw_content.rpartition("</think>")[2] if "</think>" in raw_content else raw_content
    blocks = FENCED_JSON_RE.findall(answer)
    if not blocks:
        raise ValueError("no ```json block found")

    last_exc: Exception | None = None
    for block in reversed(blocks):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError as exc:
            last_exc = ValueError(f"invalid JSON in ```json block: {exc.msg}")
            continue

        if isinstance(obj, dict):
            return [validate_pear_action(obj)]
        if isinstance(obj, list):
            if not obj:
                raise ValueError("empty action list in ```json block")
            actions = [validate_pear_action(item) for item in obj[: max(1, max_k)]]
            return actions
        last_exc = ValueError(f"expected JSON object or list, got {type(obj).__name__}")

    raise last_exc or ValueError("no valid action block found")


def parse_qwen_xml_tool_calls(text: str) -> list[dict[str, Any]]:
    """Fallback parser for Qwen3.5/3.8 `<tool_call>` blocks when server tool-parser is off."""
    answer = text.rpartition("</think>")[2] if "</think>" in text else text
    calls: list[dict[str, Any]] = []
    for idx, inner in enumerate(QWEN_TOOL_CALL_RE.findall(answer)):
        inner_s = inner.strip()
        if inner_s.startswith("{"):
            try:
                obj = json.loads(inner_s)
                name = str(obj.get("name") or "")
                args = obj.get("arguments") or {}
                if name:
                    calls.append({
                        "id": f"xml_call_{idx}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args) if isinstance(args, dict) else str(args)},
                    })
                continue
            except Exception:
                pass
        m = QWEN_FUNC_RE.search(inner_s)
        if not m:
            continue
        fname, body = m.group(1).strip(), m.group(2)
        params: dict[str, Any] = {}
        for pk, pv in QWEN_PARAM_RE.findall(body):
            pv_s = pv.strip()
            try:
                params[pk.strip()] = json.loads(pv_s)
            except Exception:
                params[pk.strip()] = pv_s
        calls.append({
            "id": f"xml_call_{idx}",
            "type": "function",
            "function": {"name": fname, "arguments": json.dumps(params)},
        })
    return calls


# ---------------------------------------------------------------------------
# Streaming OpenAI / SGLang Chat Completions Client (Exact TTFT + Decode)
# ---------------------------------------------------------------------------


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 4096,
    temperature: float = 1.0,
    top_p: float = 0.95,
    enable_thinking: bool = True,
    reasoning_effort: str | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Stream `/v1/chat/completions` and measure exact TTFT, decode duration, and token counts."""
    url = base_url.rstrip("/")
    url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"

    ct_kwargs: dict[str, Any] = {
        "enable_thinking": enable_thinking,
        "preserve_thinking": True,
    }
    if reasoning_effort is not None:
        ct_kwargs["reasoning_effort"] = reasoning_effort

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": ct_kwargs,
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )

    t0 = time.monotonic()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    stream_chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            if not body:
                continue
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            if choices[0].get("finish_reason"):
                finish_reason = str(choices[0]["finish_reason"])
            delta = choices[0].get("delta") or {}

            r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c_tok = delta.get("content") or ""
            tc_deltas = delta.get("tool_calls") or []

            if r_tok or c_tok or tc_deltas:
                if t_first is None:
                    t_first = time.monotonic()
                stream_chunks += 1
            if r_tok:
                reasoning_parts.append(str(r_tok))
            if c_tok:
                content_parts.append(str(c_tok))
            for tcd in tc_deltas:
                idx = int(tcd.get("index", 0))
                slot = tool_acc.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tcd.get("id"):
                    slot["id"] = str(tcd["id"])
                fn = tcd.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])

    t_end = time.monotonic()
    ttft_sec = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_sec = max(0.0, t_end - t_first) if t_first is not None else 0.0
    total_sec = t_end - t0

    tool_calls = [tool_acc[i] for i in sorted(tool_acc)]
    comp_toks = int(usage.get("completion_tokens") or stream_chunks)
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "truncated": (finish_reason == "length") or (comp_toks >= max_tokens),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": comp_toks,
        "prefill_ttft_sec": round(ttft_sec, 4),
        "decode_sec": round(decode_sec, 4),
        "llm_thinking_sec": round(total_sec, 4),
    }


# ---------------------------------------------------------------------------
# Persistent PEAR Subprocess Client (runs `pear_libero_worker.py` on CPU)
# ---------------------------------------------------------------------------


class PearWorkerClient:
    def __init__(self, python_exe: str, worker_script: Path) -> None:
        self.python_exe = python_exe
        self.worker_script = worker_script
        self.proc: subprocess.Popen[str] | None = None

    def start(self) -> None:
        env = os.environ.copy()
        env["MUJOCO_GL"] = "osmesa"
        env["PYOPENGL_PLATFORM"] = "osmesa"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        self.proc = subprocess.Popen(
            [self.python_exe, str(self.worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("PearWorkerClient not started")
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = ""
            if self.proc.stderr is not None:
                try:
                    err = self.proc.stderr.read()[-1000:]
                except Exception:
                    pass
            raise RuntimeError(f"pear_libero_worker exited unexpectedly (rc={self.proc.poll()}): {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"pear_libero_worker RPC error: {resp.get('error')}")
        return resp

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None


# ---------------------------------------------------------------------------
# Episode Runners (`pear` and `neso`)
# ---------------------------------------------------------------------------


def _make_pear_obs_message(
    state: dict[str, dict[str, float]],
    images_b64: list[str],
    *,
    reminder: str,
    turn_idx: int,
    prev_chunk_summary: str,
) -> dict[str, Any]:
    text = json.dumps(state) + "\n\n" + reminder
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for cam, b64 in zip(("agentview", "wrist"), images_b64):
        blocks.append({"type": "text", "text": f"[{cam}]"})
        blocks.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    fold_summary = (
        f"[Folded Turn {turn_idx}: executed {prev_chunk_summary}, "
        f"resulting {format_pear_state_compact(state)}]"
    )
    return {
        "role": "user",
        "content": blocks,
        "_is_visual_obs": True,
        "_obs_turn": turn_idx,
        "_fold_summary": fold_summary,
    }


def _finalize_episode_metrics(ep: dict[str, Any], wall_start: float) -> dict[str, Any]:
    total_wall = round(time.monotonic() - wall_start, 4)
    llm_sec = float(ep["llm_thinking_sec"])
    sim_phys = round(float(ep["total_native_steps"]) / LIBERO_CONTROL_HZ, 4)
    eff_robot = round(llm_sec + sim_phys, 4)
    denom = llm_sec + sim_phys
    wait_ratio = round(llm_sec / denom, 4) if denom > 1e-9 else 0.0
    dcalls = int(ep["decision_calls"])
    pacts = int(ep["physical_actions_executed"])
    ep["total_wall_sec"] = total_wall
    ep["sim_physical_motion_sec"] = sim_phys
    ep["effective_robot_time_sec"] = eff_robot
    ep["total_eff_tts_sec"] = eff_robot
    ep["wait_stall_ratio"] = wait_ratio
    ep["avg_chunk_size"] = round(pacts / dcalls, 4) if dcalls > 0 else 0.0
    ep["time_to_success_wall_sec"] = total_wall if ep["task_success"] else None
    ep["time_to_success_effective_sec"] = eff_robot if ep["task_success"] else None
    return ep


async def run_pear_episode(
    spec: dict[str, Any],
    ep_dir: Path,
    *,
    base_url: str,
    model: str,
    simulator_python: str,
    worker_script: Path,
    visual_window: int,
    fold_mode: str,
    fold_period: int,
    chunk_mode: str,
    chunk_k: int,
    interrupt_on_gripper: bool,
    save_frames: bool = False,
    prune_failed_frames: bool = False,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool,
    reasoning_effort: str | None = None,
    timeout: float,
) -> dict[str, Any]:
    ep_dir.mkdir(parents=True, exist_ok=True)
    out_root = ep_dir.parent
    ep_id = ep_dir.name
    ep: dict[str, Any] = {
        "episode_id": ep_id,
        "backend": "pear",
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "trial_id": spec["trial_id"],
        "task_name": spec.get("task_name", ""),
        "visual_window": visual_window,
        "fold_mode": fold_mode,
        "fold_period": fold_period,
        "chunk_mode": chunk_mode,
        "chunk_k": chunk_k,
        "max_tokens": max_tokens,
        "save_frames": save_frames,
        "status": "error",
        "end_reason": "error",
        "task_success": False,
        "decision_calls": 0,
        "physical_actions_executed": 0,
        "avg_chunk_size": 0.0,
        "interrupts_triggered": 0,
        "total_native_steps": 0,
        "sim_physical_motion_sec": 0.0,
        "sim_wall_sec": 0.0,
        "llm_thinking_sec": 0.0,
        "prefill_ttft_sec": 0.0,
        "decode_sec": 0.0,
        "total_wall_sec": 0.0,
        "effective_robot_time_sec": 0.0,
        "total_eff_tts_sec": 0.0,
        "wait_stall_ratio": 0.0,
        "total_output_tokens": 0,
        "total_prefill_tokens": 0,
        "total_images_sent": 0,
        "prefix_mutated_turns": 0,
        "prefix_preserved_turns": 0,
        "fold_events": 0,
        "truncated_4096_or_max_turns": 0,
        "parse_errors": 0,
        "saw_ts_in_resp": 0,
        "turns": [],
    }
    trace: list[dict[str, Any]] = []
    wall_start = time.monotonic()
    worker = PearWorkerClient(simulator_python, worker_script)
    folder = VisualFoldTracker(visual_window=visual_window, fold_mode=fold_mode, fold_period=fold_period)

    try:
        await asyncio.to_thread(worker.start)
        open_resp = await asyncio.to_thread(
            worker.rpc,
            {"cmd": "open", "suite": spec["suite"], "task_id": spec["task_id"], "trial_id": spec["trial_id"]},
        )
        ep["task_name"] = open_resp.get("task_name", ep["task_name"])
        ep["instruction"] = open_resp["instruction"]
        ep["sim_wall_sec"] = round(ep["sim_wall_sec"] + float(open_resp["sim_wall_sec"]), 4)
        cur_state = open_resp["state"]
        cur_frame_rels: list[str] = (
            _save_turn_frames(out_root, ep_id, 0, ("agentview", "wrist"), open_resp["images_b64"])
            if save_frames and open_resp.get("images_b64")
            else []
        )

        sys_prompt, reminder = build_pear_prompts(
            open_resp["instruction"], chunk_mode=chunk_mode, chunk_k=chunk_k
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            _make_pear_obs_message(
                open_resp["state"],
                open_resp["images_b64"],
                reminder=reminder,
                turn_idx=0,
                prev_chunk_summary="init",
            ),
        ]

        for turn in range(max_turns):
            elapsed = time.monotonic() - wall_start
            if elapsed >= timeout:
                ep["end_reason"] = "timeout"
                ep["status"] = "completed"
                break

            req_msgs, imgs_sent, prefix_mutated = folder.apply(messages)
            ep["total_images_sent"] += imgs_sent

            rem_timeout = max(15.0, timeout - elapsed)
            llm_resp = await asyncio.to_thread(
                stream_chat_completion,
                base_url,
                model,
                req_msgs,
                tools=None,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                timeout=rem_timeout,
            )
            ep["decision_calls"] += 1
            ep["llm_thinking_sec"] = round(ep["llm_thinking_sec"] + llm_resp["llm_thinking_sec"], 4)
            ep["prefill_ttft_sec"] = round(ep["prefill_ttft_sec"] + llm_resp["prefill_ttft_sec"], 4)
            ep["decode_sec"] = round(ep["decode_sec"] + llm_resp["decode_sec"], 4)
            ep["total_output_tokens"] += llm_resp["completion_tokens"]
            ep["total_prefill_tokens"] += llm_resp["prompt_tokens"]
            if llm_resp.get("truncated"):
                ep["truncated_4096_or_max_turns"] += 1

            asst_msg: dict[str, Any] = {"role": "assistant", "content": llm_resp["content"]}
            if llm_resp["reasoning_content"]:
                asst_msg["reasoning_content"] = llm_resp["reasoning_content"]
            messages.append(asst_msg)

            try:
                actions = parse_pear_action_chunk(llm_resp["content"], max_k=max(1, chunk_k))
            except ValueError as exc:
                ep["parse_errors"] += 1
                ep["end_reason"] = "parse_error"
                ep["status"] = "completed"
                ep["parse_error_detail"] = str(exc)
                ep["turns"].append({"turn": turn, "images": list(cur_frame_rels), "parse_error": str(exc)})
                trace.append({
                    "turn": turn,
                    "images": list(cur_frame_rels),
                    "images_sent": imgs_sent,
                    "prefix_mutated": prefix_mutated,
                    "folded_cutoff": folder.folded_cutoff,
                    "finish_reason": llm_resp.get("finish_reason"),
                    "truncated": bool(llm_resp.get("truncated")),
                    "llm_thinking_sec": llm_resp["llm_thinking_sec"],
                    "prefill_ttft_sec": llm_resp["prefill_ttft_sec"],
                    "decode_sec": llm_resp["decode_sec"],
                    "prompt_tokens": llm_resp["prompt_tokens"],
                    "completion_tokens": llm_resp["completion_tokens"],
                    "state_before": cur_state,
                    "parse_error": str(exc),
                    "content_tail": llm_resp["content"][-400:],
                })
                break

            step_resp = await asyncio.to_thread(
                worker.rpc,
                {"cmd": "step_chunk", "actions": actions, "interrupt_on_gripper": interrupt_on_gripper},
            )
            ep["physical_actions_executed"] += int(step_resp["actions_executed"])
            ep["total_native_steps"] = int(step_resp["total_native_steps"])
            ep["sim_wall_sec"] = round(ep["sim_wall_sec"] + float(step_resp["sim_wall_sec"]), 4)
            if step_resp.get("interrupted"):
                ep["interrupts_triggered"] += 1

            ep["turns"].append({
                "turn": turn,
                "images": list(cur_frame_rels),
                "actions_executed": int(step_resp["actions_executed"]),
                "done": bool(step_resp["done"]),
                "success": bool(step_resp["success"]),
            })
            trace.append({
                "turn": turn,
                "images": list(cur_frame_rels),
                "images_sent": imgs_sent,
                "prefix_mutated": prefix_mutated,
                "folded_cutoff": folder.folded_cutoff,
                "finish_reason": llm_resp.get("finish_reason"),
                "truncated": bool(llm_resp.get("truncated")),
                "llm_thinking_sec": llm_resp["llm_thinking_sec"],
                "prefill_ttft_sec": llm_resp["prefill_ttft_sec"],
                "decode_sec": llm_resp["decode_sec"],
                "prompt_tokens": llm_resp["prompt_tokens"],
                "completion_tokens": llm_resp["completion_tokens"],
                "state_before": cur_state,
                "state_after": step_resp["state"],
                "actions": actions,
                "subaction_results": step_resp["subaction_results"],
                "reasoning_excerpt": llm_resp["reasoning_content"][:3000],
                "chunk_requested": len(actions),
                "actions_executed": step_resp["actions_executed"],
                "chunk_native_steps": step_resp["chunk_native_steps"],
                "sim_wall_sec": step_resp["sim_wall_sec"],
                "interrupted": bool(step_resp.get("interrupted")),
                "interrupt_reason": step_resp.get("interrupt_reason"),
                "done": bool(step_resp["done"]),
                "success": bool(step_resp["success"]),
            })
            cur_state = step_resp["state"]

            if step_resp["done"]:
                ep["task_success"] = bool(step_resp["success"])
                ep["end_reason"] = "env_success" if ep["task_success"] else "env_budget"
                ep["status"] = "completed"
                break

            cur_frame_rels = (
                _save_turn_frames(out_root, ep_id, turn + 1, ("agentview", "wrist"), step_resp["images_b64"])
                if save_frames and step_resp.get("images_b64")
                else []
            )
            messages.append(
                _make_pear_obs_message(
                    step_resp["state"],
                    step_resp["images_b64"],
                    reminder=reminder,
                    turn_idx=turn + 1,
                    prev_chunk_summary=format_pear_chunk_compact(step_resp["subaction_results"]),
                )
            )
        else:
            ep["end_reason"] = "max_turns"
            ep["status"] = "completed"
    except Exception as exc:
        ep["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        ep["prefix_mutated_turns"] = folder.prefix_mutated_turns
        ep["prefix_preserved_turns"] = folder.prefix_preserved_turns
        ep["fold_events"] = folder.fold_events
        if save_frames and prune_failed_frames and not ep.get("task_success"):
            shutil.rmtree(out_root / "frames" / ep_id, ignore_errors=True)
            ep["frames_pruned"] = True
        await asyncio.to_thread(worker.close)
        _finalize_episode_metrics(ep, wall_start)
        (ep_dir / "trace.jsonl").write_text("\n".join(json.dumps(x) for x in trace) + "\n", encoding="utf-8")
        (ep_dir / "result.json").write_text(json.dumps(ep, indent=2) + "\n", encoding="utf-8")
    return ep


def _mcp_tool_to_openai_checked(t: Any) -> dict[str, Any]:
    schema = getattr(t, "inputSchema", None) or {"type": "object", "properties": {}}
    if "task_success" in json.dumps(schema).lower():
        raise ValueError(f"ZERO-LEAK VIOLATION in MCP tool schema {t.name}: contains task_success!")
    return {
        "type": "function",
        "function": {
            "name": str(t.name),
            "description": str(getattr(t, "description", "") or ""),
            "parameters": schema,
        },
    }


def _extract_mcp_result_checked(res: Any) -> tuple[str, list[tuple[str, str]], bool]:
    texts: list[str] = []
    images: list[tuple[str, str]] = []
    for blk in (getattr(res, "content", None) or []):
        btype = getattr(blk, "type", None) or (blk.get("type") if isinstance(blk, dict) else None)
        if btype == "text":
            txt = getattr(blk, "text", None) if not isinstance(blk, dict) else blk.get("text")
            if txt:
                if "task_success" in str(txt).lower():
                    raise ValueError(f"ZERO-LEAK VIOLATION in MCP tool response: {str(txt)[:200]!r}")
                texts.append(str(txt))
        elif btype == "image":
            mime = getattr(blk, "mimeType", "image/png") if not isinstance(blk, dict) else blk.get("mimeType", "image/png")
            data = getattr(blk, "data", "") if not isinstance(blk, dict) else blk.get("data", "")
            if data:
                images.append((str(mime), str(data)))
    is_err = bool(getattr(res, "isError", False))
    joined = "\n".join(texts) if texts else ('{"ok": true}' if not is_err else '{"error": "tool_error"}')
    return joined, images, is_err


def _neso_call_triggers_interrupt(tname: str, txt: str, is_err: bool, interrupt_on_gripper: bool) -> tuple[bool, str | None]:
    if is_err:
        return True, "mcp_error"
    low = txt.lower()
    if '"reached": false' in low or '"collision": true' in low or '"stalled": true' in low:
        return True, "physical_stall"
    if interrupt_on_gripper and tname == "set_gripper":
        return True, "gripper_transition"
    return False, None


async def run_neso_episode(
    spec: dict[str, Any],
    ep_dir: Path,
    *,
    base_url: str,
    model: str,
    simulator_python: str | None,
    visual_window: int,
    fold_mode: str,
    fold_period: int,
    chunk_mode: str,
    chunk_k: int,
    interrupt_on_gripper: bool,
    max_moves: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool,
    reasoning_effort: str | None = None,
    timeout: float,
) -> dict[str, Any]:
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from neso.environments.worker import EnvironmentWorker

    ep_dir.mkdir(parents=True, exist_ok=True)
    ep_id = ep_dir.name
    task_name = spec["task_name"]
    task_spec = {
        "environment": "libero",
        "init_kwargs": {"suite": spec["suite"], "task": task_name},
        "reset_kwargs": {"init_state": int(spec["trial_id"])},
        "objective": None,
    }
    ep: dict[str, Any] = {
        "episode_id": ep_id,
        "backend": "neso",
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "trial_id": spec["trial_id"],
        "task_name": task_name,
        "visual_window": visual_window,
        "fold_mode": fold_mode,
        "fold_period": fold_period,
        "chunk_mode": chunk_mode,
        "chunk_k": chunk_k,
        "max_tokens": max_tokens,
        "status": "error",
        "end_reason": "error",
        "task_success": False,
        "ever_task_success": False,
        "peak_progress": 0.0,
        "decision_calls": 0,
        "physical_actions_executed": 0,
        "avg_chunk_size": 0.0,
        "interrupts_triggered": 0,
        "total_native_steps": 0,
        "sim_physical_motion_sec": 0.0,
        "sim_wall_sec": 0.0,
        "llm_thinking_sec": 0.0,
        "prefill_ttft_sec": 0.0,
        "decode_sec": 0.0,
        "total_wall_sec": 0.0,
        "effective_robot_time_sec": 0.0,
        "total_eff_tts_sec": 0.0,
        "wait_stall_ratio": 0.0,
        "total_output_tokens": 0,
        "total_prefill_tokens": 0,
        "total_images_sent": 0,
        "prefix_mutated_turns": 0,
        "prefix_preserved_turns": 0,
        "fold_events": 0,
        "truncated_4096_or_max_turns": 0,
        "parse_errors": 0,
        "saw_ts_in_resp": 0,
    }
    trace: list[dict[str, Any]] = []
    wall_start = time.monotonic()
    folder = VisualFoldTracker(visual_window=visual_window, fold_mode=fold_mode, fold_period=fold_period)
    worker = EnvironmentWorker(
        task_spec,
        ep_id,
        bind_host="127.0.0.1",
        public_host="127.0.0.1",
        simulator_python=simulator_python,
        simulator_env_vars={},
    )

    try:
        async with asyncio.timeout(timeout):
            t_sim0 = time.monotonic()
            endpoint = await worker.start_service()
            ep["sim_wall_sec"] = round(ep["sim_wall_sec"] + (time.monotonic() - t_sim0), 4)

            headers = {"Authorization": f"Bearer {endpoint['mcp_token']}"}
            async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(120.0, read=180.0)) as hclient:
                async with streamable_http_client(endpoint["mcp_url"], http_client=hclient) as _mcp_streams:
                    r_stream, w_stream = _mcp_streams[0], _mcp_streams[1]
                    async with ClientSession(r_stream, w_stream) as session:
                        await session.initialize()
                        tools_resp = await session.list_tools()
                        openai_tools = []
                        mcp_name_map: dict[str, str] = {}
                        for _t in tools_resp.tools:
                            _ot = _mcp_tool_to_openai_checked(_t)
                            _raw_name = _ot["function"]["name"]
                            _prefixed = _raw_name if _raw_name.startswith("mcp__robot.") else f"mcp__robot.{_raw_name}"
                            _ot["function"]["name"] = _prefixed
                            mcp_name_map[_prefixed] = _raw_name
                            mcp_name_map[_raw_name] = _raw_name
                            openai_tools.append(_ot)

                        sys_prompt = build_neso_system_prompt(chunk_mode=chunk_mode, chunk_k=chunk_k)
                        prompt_text = task_name.replace("_", " ")
                        messages: list[dict[str, Any]] = [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": f"You are assigned this robot task:\n{prompt_text}\n\nUse the tools provided by the configured MCP server `robot` to access and control the robot and complete this task."},
                        ]

                        obs_turn_counter = 0
                        moves_done = 0
                        for turn in range(max_moves + 8):
                            elapsed = time.monotonic() - wall_start
                            if elapsed >= timeout:
                                ep["end_reason"] = "timeout"
                                break

                            req_msgs, imgs_sent, prefix_mutated = folder.apply(messages)
                            ep["total_images_sent"] += imgs_sent
                            rem = max(15.0, timeout - elapsed - 5.0)
                            llm_resp = await asyncio.to_thread(
                                stream_chat_completion,
                                base_url,
                                model,
                                req_msgs,
                                tools=openai_tools,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                top_p=top_p,
                                enable_thinking=enable_thinking,
                                timeout=rem,
                            )
                            ep["decision_calls"] += 1
                            ep["llm_thinking_sec"] = round(ep["llm_thinking_sec"] + llm_resp["llm_thinking_sec"], 4)
                            ep["prefill_ttft_sec"] = round(ep["prefill_ttft_sec"] + llm_resp["prefill_ttft_sec"], 4)
                            ep["decode_sec"] = round(ep["decode_sec"] + llm_resp["decode_sec"], 4)
                            ep["total_output_tokens"] += llm_resp["completion_tokens"]
                            ep["total_prefill_tokens"] += llm_resp["prompt_tokens"]
                            if llm_resp.get("truncated"):
                                ep["truncated_4096_or_max_turns"] += 1

                            tool_calls = llm_resp["tool_calls"]
                            if not tool_calls and "<tool_call>" in llm_resp["content"]:
                                tool_calls = parse_qwen_xml_tool_calls(llm_resp["content"])

                            # Enforce chunk_k cap (and K=1 single call)
                            max_calls = max(1, chunk_k)
                            capped_calls = tool_calls[:max_calls]

                            asst_msg: dict[str, Any] = {"role": "assistant", "content": llm_resp["content"]}
                            if llm_resp["reasoning_content"]:
                                asst_msg["reasoning_content"] = llm_resp["reasoning_content"]
                            if capped_calls:
                                asst_msg["tool_calls"] = capped_calls
                            messages.append(asst_msg)

                            if not capped_calls:
                                ep["end_reason"] = "policy_stop"
                                break

                            last_imgs: list[tuple[str, str]] = []
                            executed_summaries: list[str] = []
                            last_state_txt = ""
                            chunk_interrupted = False
                            interrupt_reason: str | None = None
                            t_chunk_sim0 = time.monotonic()

                            for ci, tc in enumerate(capped_calls):
                                cid = str(tc.get("id") or f"call_{turn}_{ci}")
                                fn = tc.get("function") or {}
                                tname = str(fn.get("name") or "")
                                raw_args = fn.get("arguments")
                                if isinstance(raw_args, str):
                                    try:
                                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                                    except Exception:
                                        parsed_args = {}
                                elif isinstance(raw_args, dict):
                                    parsed_args = raw_args
                                else:
                                    parsed_args = {}

                                # Coerce stringified JSON lists/numbers emitted by qwen3_coder XML parser
                                if isinstance(parsed_args, dict):
                                    _fixed_args = {}
                                    for _k, _v in parsed_args.items():
                                        if isinstance(_v, str) and _v.strip()[:1] in ("[", "{", "-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
                                            try:
                                                _fixed_args[_k] = json.loads(_v)
                                            except Exception:
                                                _fixed_args[_k] = _v
                                        else:
                                            _fixed_args[_k] = _v
                                    parsed_args = _fixed_args
                                mcp_tool_name = mcp_name_map.get(tname, tname.split(".")[-1])
                                mcp_res = await session.call_tool(mcp_tool_name, parsed_args)
                                txt, imgs, is_err = _extract_mcp_result_checked(mcp_res)
                                messages.append({"role": "tool", "tool_call_id": cid, "content": txt})
                                if imgs:
                                    last_imgs = imgs
                                last_state_txt = txt[:140].replace("\n", " ")
                                executed_summaries.append(f"{tname}({json.dumps(parsed_args, separators=(',', ':'))[:60]})")

                                if mcp_tool_name not in ("init", "get_observation", "observe", "get_environment_info"):
                                    moves_done += 1
                                    ep["physical_actions_executed"] += 1

                                trig, reason = _neso_call_triggers_interrupt(tname, txt, is_err, interrupt_on_gripper)
                                if (trig or moves_done >= max_moves) and ci < len(capped_calls) - 1:
                                    chunk_interrupted = True
                                    interrupt_reason = reason or "max_moves"
                                    ep["interrupts_triggered"] += 1
                                    # Fill skipped tool_call_ids so OpenAI tool protocol stays valid
                                    for sk_i in range(ci + 1, len(capped_calls)):
                                        sk_id = str(capped_calls[sk_i].get("id") or f"call_{turn}_{sk_i}")
                                        messages.append({
                                            "role": "tool",
                                            "tool_call_id": sk_id,
                                            "content": json.dumps({"skipped_due_to_interrupt": interrupt_reason}),
                                        })
                                    break

                            chunk_sim_s = time.monotonic() - t_chunk_sim0
                            ep["sim_wall_sec"] = round(ep["sim_wall_sec"] + chunk_sim_s, 4)

                            if last_imgs:
                                img_blks: list[dict[str, Any]] = [
                                    {"type": "text", "text": f"Camera frames (`main`, `wrist`) after `{', '.join(executed_summaries)}`:"}
                                ]
                                for mime, b64 in last_imgs:
                                    img_blks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                                messages.append({
                                    "role": "user",
                                    "content": img_blks,
                                    "_is_visual_obs": True,
                                    "_obs_turn": obs_turn_counter,
                                    "_fold_summary": (
                                        f"[Folded Turn {obs_turn_counter}: executed {'; '.join(executed_summaries)}, "
                                        f"state={last_state_txt}]"
                                    ),
                                })
                                obs_turn_counter += 1

                            trace.append({
                                "turn": turn,
                                "images_sent": imgs_sent,
                                "prefix_mutated": prefix_mutated,
                                "folded_cutoff": folder.folded_cutoff,
                                "finish_reason": llm_resp.get("finish_reason"),
                                "truncated": bool(llm_resp.get("truncated")),
                                "llm_thinking_sec": llm_resp["llm_thinking_sec"],
                                "prefill_ttft_sec": llm_resp["prefill_ttft_sec"],
                                "decode_sec": llm_resp["decode_sec"],
                                "prompt_tokens": llm_resp["prompt_tokens"],
                                "completion_tokens": llm_resp["completion_tokens"],
                                "chunk_requested": len(capped_calls),
                                "actions_executed": len(executed_summaries),
                                "sim_wall_sec": round(chunk_sim_s, 4),
                                "interrupted": chunk_interrupted,
                                "interrupt_reason": interrupt_reason,
                            })
                            if moves_done >= max_moves:
                                ep["end_reason"] = "max_moves"
                                break

            outcome = await worker.finalize(include_process_rewards=True)
            (ep_dir / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
            ep["status"] = "completed"
            ep["task_success"] = bool(outcome["task_success"])
            ep["ever_task_success"] = bool(outcome["ever_task_success"])
            ep["total_native_steps"] = int(outcome.get("num_steps", 0))
            ep["peak_progress"] = float(outcome.get("peak_progress", 0.0))
    except Exception as exc:
        ep["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        ep["prefix_mutated_turns"] = folder.prefix_mutated_turns
        ep["prefix_preserved_turns"] = folder.prefix_preserved_turns
        ep["fold_events"] = folder.fold_events
        try:
            await asyncio.shield(worker.close())
        except Exception as exc:
            ep["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        _finalize_episode_metrics(ep, wall_start)
        (ep_dir / "trace.jsonl").write_text("\n".join(json.dumps(x) for x in trace) + "\n", encoding="utf-8")
        (ep_dir / "result.json").write_text(json.dumps(ep, indent=2) + "\n", encoding="utf-8")
    return ep


# ---------------------------------------------------------------------------
# Aggregate Telemetry & SR@WallClock Pareto Curve
# ---------------------------------------------------------------------------


def _safe_mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _safe_median(vals: list[float]) -> float:
    return round(float(statistics.median(vals)), 4) if vals else 0.0


def summarize_sweep(results: list[dict[str, Any]], *, config: dict[str, Any]) -> dict[str, Any]:
    n = len(results)
    comp = [r for r in results if r.get("status") == "completed"]
    succ = [r for r in comp if r.get("task_success")]

    sr_wall: dict[str, float] = {}
    sr_eff: dict[str, float] = {}
    for budget in WALL_CLOCK_BUDGETS:
        key = "inf" if budget is None else f"{int(budget)}s"
        if n == 0:
            sr_wall[key] = 0.0
            sr_eff[key] = 0.0
        elif budget is None:
            sr_wall[key] = round(len(succ) / n, 4)
            sr_eff[key] = round(len(succ) / n, 4)
        else:
            sr_wall[key] = round(sum(1 for r in succ if float(r["total_wall_sec"]) <= budget) / n, 4)
            sr_eff[key] = round(sum(1 for r in succ if float(r["effective_robot_time_sec"]) <= budget) / n, 4)

    total_dcalls = sum(int(r.get("decision_calls", 0)) for r in comp)
    total_pacts = sum(int(r.get("physical_actions_executed", 0)) for r in comp)
    parse_errs = sum(int(r.get("parse_errors", 0)) for r in comp)
    trunc_eps = sum(1 for r in comp if int(r.get("truncated_4096_or_max_turns", 0)) > 0)

    return {
        "config": config,
        "episodes": n,
        "completed": len(comp),
        "errors": n - len(comp),
        "successes": len(succ),
        "final_sr": round(len(succ) / n, 4) if n else 0.0,
        "sr_at_wall_clock": sr_wall,
        "sr_at_effective_time": sr_eff,
        "mean_decision_calls": _safe_mean([float(r["decision_calls"]) for r in comp]),
        "mean_physical_actions_executed": _safe_mean([float(r["physical_actions_executed"]) for r in comp]),
        "avg_chunk_size": round(total_pacts / total_dcalls, 4) if total_dcalls else 0.0,
        "mean_interrupts_triggered": _safe_mean([float(r["interrupts_triggered"]) for r in comp]),
        "mean_total_wall_sec": _safe_mean([float(r["total_wall_sec"]) for r in comp]),
        "median_total_wall_sec": _safe_median([float(r["total_wall_sec"]) for r in comp]),
        "mean_effective_robot_time_sec": _safe_mean([float(r["effective_robot_time_sec"]) for r in comp]),
        "median_effective_robot_time_sec": _safe_median([float(r["effective_robot_time_sec"]) for r in comp]),
        "mean_tts_wall_sec": _safe_mean([float(r["total_wall_sec"]) for r in succ]),
        "mean_tts_effective_sec": _safe_mean([float(r["effective_robot_time_sec"]) for r in succ]),
        "median_tts_effective_sec": _safe_median([float(r["effective_robot_time_sec"]) for r in succ]),
        "succ_mean_decode_sec": _safe_mean([float(r["decode_sec"]) for r in succ]),
        "succ_mean_prefill_ttft_sec": _safe_mean([float(r["prefill_ttft_sec"]) for r in succ]),
        "succ_mean_sim_physical_motion_sec": _safe_mean([float(r["sim_physical_motion_sec"]) for r in succ]),
        "succ_mean_decision_calls": _safe_mean([float(r["decision_calls"]) for r in succ]),
        "mean_llm_thinking_sec": _safe_mean([float(r["llm_thinking_sec"]) for r in comp]),
        "mean_prefill_ttft_sec": _safe_mean([float(r["prefill_ttft_sec"]) for r in comp]),
        "mean_decode_sec": _safe_mean([float(r["decode_sec"]) for r in comp]),
        "mean_sim_physical_motion_sec": _safe_mean([float(r["sim_physical_motion_sec"]) for r in comp]),
        "mean_sim_wall_sec": _safe_mean([float(r["sim_wall_sec"]) for r in comp]),
        "mean_wait_stall_ratio": _safe_mean([float(r["wait_stall_ratio"]) for r in comp]),
        "mean_total_output_tokens": _safe_mean([float(r["total_output_tokens"]) for r in comp]),
        "mean_total_prefill_tokens": _safe_mean([float(r["total_prefill_tokens"]) for r in comp]),
        "mean_total_images_sent": _safe_mean([float(r["total_images_sent"]) for r in comp]),
        "mean_prefix_mutated_turns": _safe_mean([float(r.get("prefix_mutated_turns", 0)) for r in comp]),
        "mean_prefix_preserved_turns": _safe_mean([float(r.get("prefix_preserved_turns", 0)) for r in comp]),
        "mean_fold_events": _safe_mean([float(r.get("fold_events", 0)) for r in comp]),
        "truncated_episodes": trunc_eps,
        "truncated_rate": round(trunc_eps / len(comp), 4) if comp else 0.0,
        "parse_error_rate": round(parse_errs / len(comp), 4) if comp else 0.0,
        "saw_ts_in_resp": sum(int(r.get("saw_ts_in_resp", 0)) for r in results),
    }


def build_episode_specs(suite: str, task_ids: list[int], trials: list[int]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for trial_id in trials:
        for task_id in task_ids:
            tname = (
                LIBERO_SPATIAL_10_TASKS[task_id]
                if suite == "libero_spatial" and 0 <= task_id < len(LIBERO_SPATIAL_10_TASKS)
                else f"{suite}_task_{task_id}"
            )
            specs.append({
                "suite": suite,
                "task_id": int(task_id),
                "trial_id": int(trial_id),
                "task_name": tname,
            })
    return specs


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (zero GPU, zero MuJoCo required)
# ---------------------------------------------------------------------------


def _run_self_test() -> int:
    import http.server
    import threading
    import types

    # 1. K=1 verbatim PEAR prompt check (zero chunking addendum, zero asset_cards)
    sys_k1, rem_k1 = build_pear_prompts("pick up the bowl", chunk_mode="fixed", chunk_k=1)
    assert "MULTI-STEP ACTION CHUNKING" not in sys_k1
    assert "asset_card" not in sys_k1.lower()
    assert rem_k1 == PEAR_REMINDER_K1

    sys_ad, rem_ad = build_pear_prompts("pick up the bowl", chunk_mode="adaptive", chunk_k=4)
    assert "ADAPTIVE, UP TO 4 STEPS" in sys_ad and "1 to 4" in rem_ad

    # 2. Visual history folding: keep [Turn 0 init + last W turns]
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for t in range(6):
        msgs.append({
            "role": "user",
            "content": [
                {"type": "text", "text": f"turn {t}"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,A{t}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,W{t}"}},
            ],
            "_is_visual_obs": True,
            "_obs_turn": t,
            "_fold_summary": f"[Folded Turn {t}: executed step {t}]",
        })
        msgs.append({"role": "assistant", "content": f"act {t}"})

    full_msgs, full_imgs = fold_visual_history(msgs, visual_window=0)
    assert full_imgs == 12, f"Expected 12 images for W=0, got {full_imgs}"

    w2_msgs, w2_imgs = fold_visual_history(msgs, visual_window=2)
    # Kept: Turn 0 (2 imgs) + Turn 4 (2 imgs) + Turn 5 (2 imgs) = 6 imgs; Folded: Turns 1, 2, 3
    assert w2_imgs == 6, f"Expected 6 images for W=2 ([init + last 2]), got {w2_imgs}"
    folded_texts = [m["content"] for m in w2_msgs if isinstance(m.get("content"), str) and "[Folded Turn" in m["content"]]
    assert len(folded_texts) == 3 and "Turn 1" in folded_texts[0] and "Turn 3" in folded_texts[2]
    assert all(not any(k.startswith("_") for k in m) for m in w2_msgs), "Internal keys leaked into HTTP payload!"

    # 2b. Block-Periodic KV-Friendly Folding vs Sliding over 10 & 11 turns (W=2, M=4)
    # Verify byte-for-byte prefix preservation on non-mutated turns and exact fold counts!
    slide_tracker = VisualFoldTracker(visual_window=2, fold_mode="sliding", fold_period=4)
    per_tracker = VisualFoldTracker(visual_window=2, fold_mode="periodic", fold_period=4)
    seq_msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    prev_per_payload: list[dict[str, Any]] | None = None
    for t in range(11):  # obs 0..10 (init + 10 post-action turns)
        seq_msgs.append({
            "role": "user",
            "content": [
                {"type": "text", "text": f"turn {t}"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,A{t}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,W{t}"}},
            ],
            "_is_visual_obs": True,
            "_obs_turn": t,
            "_fold_summary": f"[Folded Turn {t}: executed step {t}]",
        })
        _, _, _ = slide_tracker.apply(seq_msgs)
        cur_per_payload, _, per_mutated = per_tracker.apply(seq_msgs)
        if prev_per_payload is not None and not per_mutated:
            # Byte-for-byte prefix preservation (Radix KV cache HIT!)
            assert json.dumps(cur_per_payload[: len(prev_per_payload)], sort_keys=True) == json.dumps(
                prev_per_payload, sort_keys=True
            ), f"Periodic prefix mutated unexpectedly on turn {t}!"
        prev_per_payload = cur_per_payload
        if t == 9:
            # After 10 turns (obs 0..9): sliding mutated 7 times vs periodic only 1 time (<= 2)
            assert slide_tracker.prefix_mutated_turns == 7, f"Expected 7 sliding mutations at t=9, got {slide_tracker.prefix_mutated_turns}"
            assert per_tracker.prefix_mutated_turns == 1, f"Expected 1 periodic mutation at t=9, got {per_tracker.prefix_mutated_turns}"
        seq_msgs.append({"role": "assistant", "content": f"act {t}"})
    # After 10 post-init turns (obs 0..10): sliding=8 mutations vs periodic=2 mutations (exact period M=4!)
    assert slide_tracker.prefix_mutated_turns == 8 and per_tracker.prefix_mutated_turns == 2
    assert per_tracker.prefix_preserved_turns == 8 and per_tracker.fold_events == 2

    # 3. Single & multi-pose PEAR JSON parsing (after </think>)
    a1 = {"arm": {"x": 1, "y": -2.5, "z": 3, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}
    a2 = {"arm": {"x": 0, "y": 0, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": -8}}
    raw_single = f"<think>look at bowl</think>\n```json\n{json.dumps(a1)}\n```"
    assert len(parse_pear_action_chunk(raw_single, max_k=4)) == 1
    raw_chunk = f"<think>plan 3 steps</think>\n```json\n{json.dumps([a1, a2, a1])}\n```"
    parsed_chunk = parse_pear_action_chunk(raw_chunk, max_k=2)
    assert len(parsed_chunk) == 2 and parsed_chunk[1]["gripper"]["width"] == -8.0

    # 4. Neso XML tool-call fallback & zero-leak guard
    xml_out = "<think>move</think><tool_call><function=move_by><parameter=dx>0.05</parameter></function></tool_call>"
    xcalls = parse_qwen_xml_tool_calls(xml_out)
    assert len(xcalls) == 1 and xcalls[0]["function"]["name"] == "move_by"
    try:
        _extract_mcp_result_checked(
            types.SimpleNamespace(isError=False, content=[types.SimpleNamespace(type="text", text='{"task_success": true}')])
        )
        raise AssertionError("Zero-leak guard did not trigger!")
    except ValueError:
        pass

    # 5. Streaming SSE TTFT + decode client mock
    class _MockSSE(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                {"choices": [{"delta": {"reasoning_content": "plan"}}]},
                {"choices": [{"delta": {"content": f"```json\n{json.dumps(a1)}\n```"}}]},
                {"choices": [], "usage": {"prompt_tokens": 512, "completion_tokens": 24}},
            ]
            for ev in events:
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockSSE)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        r = stream_chat_completion(f"http://127.0.0.1:{srv.server_address[1]}", "mock", w2_msgs, max_tokens=64)
        assert r["prompt_tokens"] == 512 and r["completion_tokens"] == 24
        assert r["reasoning_content"] == "plan"
        assert len(parse_pear_action_chunk(r["content"], max_k=1)) == 1
    finally:
        srv.shutdown()

    # 6. SR@WallClock & wait_stall_ratio math verification
    fake_eps = [
        {
            "status": "completed", "task_success": True, "decision_calls": 4, "physical_actions_executed": 10,
            "interrupts_triggered": 1, "total_wall_sec": 18.0, "effective_robot_time_sec": 16.0,
            "llm_thinking_sec": 12.0, "prefill_ttft_sec": 2.0, "decode_sec": 10.0,
            "sim_physical_motion_sec": 4.0, "sim_wall_sec": 6.0, "wait_stall_ratio": 0.75,
            "total_output_tokens": 800, "total_prefill_tokens": 6000, "total_images_sent": 16,
            "parse_errors": 0, "saw_ts_in_resp": 0,
        },
        {
            "status": "completed", "task_success": True, "decision_calls": 8, "physical_actions_executed": 8,
            "interrupts_triggered": 0, "total_wall_sec": 55.0, "effective_robot_time_sec": 50.0,
            "llm_thinking_sec": 45.0, "prefill_ttft_sec": 5.0, "decode_sec": 40.0,
            "sim_physical_motion_sec": 5.0, "sim_wall_sec": 10.0, "wait_stall_ratio": 0.9,
            "total_output_tokens": 1600, "total_prefill_tokens": 14000, "total_images_sent": 40,
            "parse_errors": 0, "saw_ts_in_resp": 0,
        },
        {
            "status": "completed", "task_success": False, "decision_calls": 10, "physical_actions_executed": 10,
            "interrupts_triggered": 2, "total_wall_sec": 80.0, "effective_robot_time_sec": 70.0,
            "llm_thinking_sec": 60.0, "prefill_ttft_sec": 10.0, "decode_sec": 50.0,
            "sim_physical_motion_sec": 10.0, "sim_wall_sec": 20.0, "wait_stall_ratio": 0.8571,
            "total_output_tokens": 2000, "total_prefill_tokens": 20000, "total_images_sent": 50,
            "parse_errors": 0, "saw_ts_in_resp": 0,
        },
    ]
    summ = summarize_sweep(fake_eps, config={"test": True})
    assert summ["final_sr"] == round(2 / 3, 4)
    assert summ["sr_at_wall_clock"]["10s"] == 0.0
    assert summ["sr_at_wall_clock"]["20s"] == round(1 / 3, 4)
    assert summ["sr_at_wall_clock"]["60s"] == round(2 / 3, 4)
    assert summ["sr_at_effective_time"]["20s"] == round(1 / 3, 4)
    assert summ["avg_chunk_size"] == round(28 / 22, 4)

    # 7. Range spec parser & --save-frames / --prune-failed-frames verification
    assert parse_int_spec("5-29") == list(range(5, 30))
    assert parse_int_spec("0-2,5-7,2") == [0, 1, 2, 5, 6, 7]
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tiny_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nFAKEPNG").decode("ascii")
        rels = _save_turn_frames(td_p, "ep_test", 0, ("agentview", "wrist"), [tiny_b64, tiny_b64])
        assert rels == ["frames/ep_test/t000_agentview.png", "frames/ep_test/t000_wrist.png"]
        assert all((td_p / rp).is_file() for rp in rels)
        shutil.rmtree(td_p / "frames" / "ep_test")
        assert not (td_p / "frames" / "ep_test").exists()

    print(
        "RUN_CHUNK_FOLD_SWEEP_SELF_TEST_OK: PEAR plain prompt, sliding vs block-periodic KV folding "
        "(1/2 mutations vs 7/8 + byte-exact prefix hits), range sharding, save/prune frames, "
        "chunk parser, Neso guard, SSE TTFT/decode, and SR@WallClock math verified."
    )
    return 0


# ---------------------------------------------------------------------------
# CLI & Concurrent Multi-Replica Sweep Entrypoint
# ---------------------------------------------------------------------------


async def _amain(args: argparse.Namespace) -> int:
    task_ids = parse_int_spec(args.task_ids)
    trials = parse_int_spec(args.init_states if args.init_states is not None else args.trials)
    base_urls = [u.strip() for u in args.base_urls.split(",") if u.strip()]
    if not base_urls:
        raise ValueError("--base-urls must provide at least one endpoint URL")

    specs = build_episode_specs(args.suite, task_ids, trials)
    args.output.mkdir(parents=True, exist_ok=True)
    sim_py = args.simulator_python or os.environ.get("LIBERO_PY_EXECUTABLE")
    if args.backend == "pear" and not sim_py:
        raise ValueError("--simulator-python or LIBERO_PY_EXECUTABLE is required for --backend pear")

    worker_script = Path(__file__).resolve().with_name("pear_libero_worker.py")
    sem = asyncio.Semaphore(args.concurrency)
    results: list[dict[str, Any]] = []

    async def _run_idx(idx: int, spec: dict[str, Any]) -> None:
        ep_dir = args.output / f"ep_{spec['suite']}_t{spec['task_id']:02d}_s{spec['trial_id']:02d}"
        res_path = ep_dir / "result.json"
        if args.resume and res_path.is_file():
            try:
                cached = json.loads(res_path.read_text(encoding="utf-8"))
                if cached.get("status") == "completed":
                    results.append(cached)
                    print(json.dumps({"resumed": ep_dir.name, "succ": cached.get("task_success")}), flush=True)
                    return
            except Exception:
                pass

        url = base_urls[idx % len(base_urls)]
        async with sem:
            if args.backend == "pear":
                ep = await run_pear_episode(
                    spec,
                    ep_dir,
                    base_url=url,
                    model=args.model,
                    simulator_python=str(sim_py),
                    worker_script=worker_script,
                    visual_window=args.visual_window,
                    fold_mode=args.fold_mode,
                    fold_period=args.fold_period,
                    chunk_mode=args.chunk_mode,
                    chunk_k=args.chunk_k,
                    interrupt_on_gripper=not args.no_gripper_interrupt,
                    save_frames=args.save_frames,
                    prune_failed_frames=args.prune_failed_frames,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    enable_thinking=not args.disable_thinking,
                    reasoning_effort=args.reasoning_effort,
                    timeout=args.timeout,
                )
            else:
                ep = await run_neso_episode(
                    spec,
                    ep_dir,
                    base_url=url,
                    model=args.model,
                    simulator_python=sim_py,
                    visual_window=args.visual_window,
                    fold_mode=args.fold_mode,
                    fold_period=args.fold_period,
                    chunk_mode=args.chunk_mode,
                    chunk_k=args.chunk_k,
                    interrupt_on_gripper=not args.no_gripper_interrupt,
                    max_moves=args.max_turns,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    enable_thinking=not args.disable_thinking,
                    reasoning_effort=args.reasoning_effort,
                    timeout=args.timeout,
                )
            results.append(ep)
            print(
                json.dumps({
                    "ep": ep["episode_id"],
                    "url": url,
                    "status": ep["status"],
                    "end": ep["end_reason"],
                    "succ": ep["task_success"],
                    "dcalls": ep["decision_calls"],
                    "pacts": ep["physical_actions_executed"],
                    "chunk": ep["avg_chunk_size"],
                    "intr": ep["interrupts_triggered"],
                    "wall_s": ep["total_wall_sec"],
                    "eff_s": ep["effective_robot_time_sec"],
                    "ttft_s": ep["prefill_ttft_sec"],
                    "dec_s": ep["decode_sec"],
                    "mut": ep.get("prefix_mutated_turns", 0),
                    "pres": ep.get("prefix_preserved_turns", 0),
                    "trunc": ep.get("truncated_4096_or_max_turns", 0),
                    "imgs": ep["total_images_sent"],
                }),
                flush=True,
            )

    await asyncio.gather(*[_run_idx(i, sp) for i, sp in enumerate(specs)])

    config = {
        "backend": args.backend,
        "model": args.model,
        "suite": args.suite,
        "task_ids": task_ids,
        "trials": trials,
        "visual_window": args.visual_window,
        "fold_mode": args.fold_mode,
        "fold_period": args.fold_period,
        "chunk_mode": args.chunk_mode,
        "chunk_k": args.chunk_k,
        "interrupt_on_gripper": not args.no_gripper_interrupt,
        "save_frames": args.save_frames,
        "prune_failed_frames": args.prune_failed_frames,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "enable_thinking": not args.disable_thinking,
        "base_urls": base_urls,
        "concurrency": args.concurrency,
    }
    summary = summarize_sweep(results, config=config)
    (args.output / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("pear", "neso"), default="pear")
    ap.add_argument("--base-urls", type=str, default="http://127.0.0.1:18100", help="Comma-separated SGLang/vLLM endpoints")
    ap.add_argument("--model", type=str, default="PEAR-27B")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--suite", type=str, default="libero_spatial")
    ap.add_argument("--task-ids", type=str, default="0-9", help="Comma-separated ints or ranges (e.g., 0-9 or 0,1,2)")
    ap.add_argument("--trials", type=str, default="0,1", help="Comma-separated trial_ids or ranges (legacy alias for --init-states)")
    ap.add_argument("--init-states", type=str, default=None, help="Init states as ints/ranges (e.g., 5-29); overrides --trials")
    ap.add_argument("--simulator-python", type=str, default=None)
    ap.add_argument("--visual-window", type=int, default=0, help="0=full history; W>0 keeps [init + last W turns]")
    ap.add_argument("--fold-mode", choices=("sliding", "periodic"), default="sliding", help="Visual folding schedule")
    ap.add_argument("--fold-period", type=int, default=4, help="Block-periodic fold period M (used when --fold-mode periodic)")
    ap.add_argument("--chunk-mode", choices=("fixed", "adaptive"), default="fixed")
    ap.add_argument("--chunk-k", type=int, default=1, help="Max sequential actions per decision call (1=native baseline)")
    ap.add_argument("--no-gripper-interrupt", action="store_true")
    ap.add_argument("--save-frames", action="store_true", help="Save per-turn RGB PNGs under <out>/frames/<ep_id>/tNNN_<cam>.png")
    ap.add_argument("--prune-failed-frames", action="store_true", help="Delete frames/<ep_id>/ immediately if episode fails")
    ap.add_argument("--max-turns", type=int, default=35)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--reasoning-effort", type=str, default=None, help="Optional chat_template_kwargs.reasoning_effort (e.g. 'low' for Qwen4)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not args.output:
        ap.error("--output is required unless --self-test is set")
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
