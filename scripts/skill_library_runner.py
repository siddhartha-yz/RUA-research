#!/usr/bin/env python3
"""Zero-Privilege Self-Coding Reusable Skill Library Runner (Compatible with Qwen4-35B-A3B-FP8 & PEAR-27B).

Implements a strict zero-privilege two-stage Self-Coding Skill Library compatible with
`scripts/pear_libero_worker.py`:

  - **Zero-Privilege Guarantee:** Provides ONLY the verbatim `PEAR` pure-RGB camera-orientation
    and 7-DoF relative arm/gripper protocol (`arm: x,y,z,roll,pitch,yaw` in cm/rad; `gripper: width`
    in cm). ZERO depth sensor, ZERO simulator internals, ZERO ground-truth object poses, ZERO
    `task_success` oracle (`saw_ts_in_resp == 0`).

  - **Stage 1 (`--synthesize-skills`):** Calls an OpenAI-compatible VLM endpoint ONCE (with up to
    `--max-synth-attempts` mathematical unit-test retries) to synthesize pure-Python geometry &
    trajectory-chunk helpers into `<skill_dir>/robot_skills.py`, validates them inside a strict
    AST-restricted math-only sandbox (`import math` only; forbids all IO, imports, dunders, exec,
    eval, globals, etc.) against deterministic mathematical unit tests, and persists
    `robot_skills.py` + `skill_manifest.json` for permanent cross-task reuse.

  - **Stage 2 (`--eval-skills`):** Injects the verified `robot_skills.py` signatures into the
    `PEAR` `PROMPT=plain` prompt. On each turn the policy may output EITHER a standard `PEAR` JSON
    action/chunk OR a concise skill call `{"skill": "<name>", "args": {...}}` (or a mixed list of
    skill calls and raw actions). Skills execute in `<0.1 ms` inside the sandbox to emit exact
    validated `PEAR` action chunks dispatched to `pear_libero_worker.py`, logging full Wall-Clock
    TTS telemetry (`decode`, `ttft`, `phys`, `skill_exec_ms`, `skill_calls`, `raw_calls`, `SR`,
    `saw_ts_in_resp=0`).
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import math
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from run_chunk_fold_sweep import (
    PEAR_LIBERO_ENV_PROMPT,
    PearWorkerClient,
    VisualFoldTracker,
    _finalize_episode_metrics,
    _make_pear_obs_message,
    build_pear_prompts,
    format_pear_chunk_compact,
    parse_int_spec,
    stream_chat_completion,
    summarize_sweep,
    validate_pear_action,
)

ORACLE_LEAK_RE = re.compile(
    r"task_success|Task objective is already complete|Task success reported",
    re.IGNORECASE,
)
PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

REQUIRED_SKILLS = (
    "wrist_pixel_to_xy_delta",
    "plan_approach_and_descend",
    "plan_lift_and_transport",
    "align_wrist_pixel",
)

# ---------------------------------------------------------------------------
# Strict AST-Restricted Math-Only Sandbox
# ---------------------------------------------------------------------------

FORBIDDEN_AST_NODES = (
    ast.ClassDef,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
    ast.ImportFrom,  # handled explicitly below to allow ONLY `from math import ...`
)

FORBIDDEN_NAMES = frozenset({
    "__import__",
    "__builtins__",
    "__loader__",
    "__spec__",
    "__file__",
    "__name__",
    "open",
    "exec",
    "eval",
    "compile",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "type",
    "object",
    "super",
    "breakpoint",
    "input",
    "memoryview",
    "bytearray",
    "bytes",
    "chr",
    "ord",
    "id",
    "help",
    "exit",
    "quit",
})

ALLOWED_CONTAINER_ATTRS = frozenset({
    "append",
    "extend",
    "copy",
    "get",
    "items",
    "keys",
    "values",
    "pop",
})

ALLOWED_MATH_ATTRS = frozenset(n for n in dir(math) if not n.startswith("_"))

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sum": sum,
    "len": len,
    "range": range,
    "float": float,
    "int": int,
    "bool": bool,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "isinstance": isinstance,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "True": True,
    "False": False,
    "None": None,
}


class SandboxSecurityError(ValueError):
    """Raised when synthesized or loaded skill code violates AST math-only sandbox rules."""


def validate_skill_ast(source: str) -> ast.Module:
    """Strictly validate Python source against math-only AST rules; raises `SandboxSecurityError` on violation."""
    if ORACLE_LEAK_RE.search(source):
        raise SandboxSecurityError("ZERO-LEAK VIOLATION: forbidden oracle term found in skill source!")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Syntax error in skill code: {exc}") from exc

    for node in ast.walk(tree):
        # 1. Check imports: ONLY `import math` or `from math import <public_math_attr>`
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name != "math":
                    raise SandboxSecurityError(f"Forbidden import: {alias.name!r} (only 'math' allowed)")
                if alias.asname and (alias.asname.startswith("_") or alias.asname in FORBIDDEN_NAMES):
                    raise SandboxSecurityError(f"Forbidden import alias: {alias.asname!r}")
            continue
        if isinstance(node, ast.ImportFrom):
            if node.module != "math" or node.level != 0:
                raise SandboxSecurityError(f"Forbidden from-import: module={node.module!r}, level={node.level}")
            for alias in node.names:
                if alias.name == "*" or alias.name not in ALLOWED_MATH_ATTRS:
                    raise SandboxSecurityError(f"Forbidden math symbol import: {alias.name!r}")
            continue

        # 2. Block forbidden structural AST nodes
        if isinstance(node, FORBIDDEN_AST_NODES):
            raise SandboxSecurityError(f"Forbidden AST construct: {type(node).__name__}")

        # 3. Block dunder / forbidden identifier names
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id.endswith("__") or node.id in FORBIDDEN_NAMES:
                raise SandboxSecurityError(f"Forbidden identifier: {node.id!r}")
        elif isinstance(node, ast.FunctionDef):
            if node.name.startswith("__") or node.name.endswith("__") or node.name in FORBIDDEN_NAMES:
                raise SandboxSecurityError(f"Forbidden function name: {node.name!r}")
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                if arg.arg.startswith("__") or arg.arg.endswith("__") or arg.arg in FORBIDDEN_NAMES:
                    raise SandboxSecurityError(f"Forbidden parameter name: {arg.arg!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxSecurityError(f"Forbidden private/dunder attribute access: '.{node.attr}'")
            if node.attr not in ALLOWED_MATH_ATTRS and node.attr not in ALLOWED_CONTAINER_ATTRS:
                raise SandboxSecurityError(f"Disallowed attribute access: '.{node.attr}'")

    return tree


def extract_skill_signatures(source: str) -> list[dict[str, str]]:
    """Extract top-level public function signatures & docstrings from validated skill source."""
    tree = validate_skill_ast(source)
    sigs: list[dict[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            args_str = ast.unparse(node.args)
            ret_str = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            doc_first = doc[0].strip() if doc else ""
            sigs.append({
                "name": node.name,
                "signature": f"def {node.name}({args_str}){ret_str}",
                "doc": doc_first,
            })
    return sigs


class MathOnlySkillSandbox:
    """Loads validated pure-Python math skills and executes them safely in <0.1ms."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.tree = validate_skill_ast(source)
        self.signatures = extract_skill_signatures(source)
        self._globals: dict[str, Any] = {
            "__builtins__": dict(SAFE_BUILTINS),
            "math": math,
        }

        # Provide controlled `__import__` ONLY for `import math` / `from math import ...`
        def _safe_import(name: str, globals_d: Any = None, locals_d: Any = None, fromlist: Any = (), level: int = 0) -> Any:
            if name != "math" or level != 0:
                raise SandboxSecurityError(f"Runtime blocked import of {name!r}")
            return math

        self._globals["__builtins__"]["__import__"] = _safe_import
        code_obj = compile(self.tree, "<robot_skills.py>", "exec")
        exec(code_obj, self._globals, self._globals)

        # Remove `__import__` after module definition so functions cannot call it at runtime!
        self._globals["__builtins__"].pop("__import__", None)

        self.functions: dict[str, Any] = {
            sig["name"]: self._globals[sig["name"]]
            for sig in self.signatures
            if callable(self._globals.get(sig["name"]))
        }

    def call_raw(self, skill_name: str, args: dict[str, Any] | list[Any]) -> tuple[Any, float]:
        """Invoke a skill function and return `(result, elapsed_ms)`."""
        fn = self.functions.get(skill_name)
        if fn is None:
            raise ValueError(f"Unknown skill {skill_name!r}; available={sorted(self.functions)}")
        t0 = time.perf_counter()
        if isinstance(args, dict):
            res = fn(**args)
        elif isinstance(args, list):
            res = fn(*args)
        else:
            raise ValueError(f"Skill args must be dict or list, got {type(args).__name__}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res, elapsed_ms

    def call_as_pear_actions(
        self,
        skill_name: str,
        args: dict[str, Any] | list[Any],
        *,
        max_k: int = 4,
    ) -> tuple[list[dict[str, dict[str, float]]], float]:
        """Execute a skill and validate its output as 1..max_k PEAR action dicts."""
        res, elapsed_ms = self.call_raw(skill_name, args)
        if isinstance(res, dict):
            # Support helper dict `{"dx": ..., "dy": ...}` seamlessly if model calls pixel helper directly!
            if "arm" in res and "gripper" in res:
                return [validate_pear_action(res)], elapsed_ms
            if "dx" in res and "dy" in res:
                dz = float(res.get("dz", 0.0))
                act = {
                    "arm": {"x": float(res["dx"]), "y": float(res["dy"]), "z": dz, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                    "gripper": {"width": float(res.get("width", 0.0))},
                }
                return [validate_pear_action(act)], elapsed_ms
            raise ValueError(f"Skill {skill_name!r} returned dict without PEAR arm/gripper or dx/dy keys: {res}")
        if isinstance(res, (list, tuple)) and res:
            actions = [validate_pear_action(item) for item in res[: max(1, max_k)]]
            return actions, elapsed_ms
        raise ValueError(f"Skill {skill_name!r} returned unsupported output type/empty: {type(res).__name__}")


# ---------------------------------------------------------------------------
# Stage 1: Cold-Start Skill Synthesis & Deterministic Math Unit Tests
# ---------------------------------------------------------------------------

SYNTHESIS_SYSTEM_PROMPT = f"""You are a robotics geometry & trajectory programmer writing reusable pure-Python helper skills for a 7-DoF robot arm controlled via the PEAR relative-action protocol.

## STRICT ZERO-PRIVILEGE ENVIRONMENT SPEC
{PEAR_LIBERO_ENV_PROMPT}
- Action schema (centimeters and radians; 0 leaves a quantity unchanged):
  {{"arm": {{"x": dx, "y": dy, "z": dz, "roll": droll, "pitch": dpitch, "yaw": dyaw}}, "gripper": {{"width": dw}}}}
- Observation cameras are pure RGB (`512x512` default): NO depth sensor, NO simulator internals, NO privileged object poses.

## SANDBOX RULES
- Pure Python ONLY (`import math` allowed; NO other imports, NO file/OS IO, NO classes, NO dunder names/attributes).
- Output ONE ```python ... ``` code block defining ALL FOUR functions below cleanly:

1. `wrist_pixel_to_xy_delta(u, v, z_cm, img_size=512, fov_scale=1.0)`
   - Converts wrist camera pixel `(u, v)` (origin top-left, center `(img_size/2, img_size/2)`) at height `z_cm` above target into `{{"dx": dx, "dy": dy}}` in cm.
   - Wrist camera convention (gripper pointing down, yaw=0): `+x` points toward the TOP (`v < center -> dx > 0`), `+y` points toward the RIGHT (`u > center -> dy > 0`).
   - Exact pinhole formula: `half = img_size / 2.0`, `dx = fov_scale * z_cm * (half - v) / half`, `dy = fov_scale * z_cm * (u - half) / half`.

2. `plan_approach_and_descend(dx, dy, dz_total, safe_stop_z=8.0, cur_z=25.0)`
   - Returns a `list[dict]` of `1..3` sequential PEAR actions (`gripper.width = 0.0`, zero rotation) that translates `(dx, dy)` in free space and descends ONLY down to `safe_stop_z` (never letting `cur_z + sum(dz) < safe_stop_z`!).
   - Example: if `dz_total < 0`, clamp `actual_dz = max(dz_total, safe_stop_z - cur_z)` (or `0.0` if already at/below `safe_stop_z`), move `(dx, dy)` first, then descend `actual_dz` (splitting large moves > 15cm into 2 smooth free-space steps if helpful, capped at 3 actions total).

3. `plan_lift_and_transport(dx, dy, lift_z=15.0)`
   - Returns a `list[dict]` of `2..3` sequential PEAR actions (`gripper.width = 0.0`, zero rotation): FIRST lift vertically `(0, 0, +abs(lift_z))`, THEN transport horizontally `(dx, dy, 0)` (splitting into 2 equal steps if `hypot(dx, dy) > 25.0`).

4. `align_wrist_pixel(u, v, z_cm, dz=0.0, img_size=512, fov_scale=1.0)`
   - Calls `wrist_pixel_to_xy_delta(u, v, z_cm, img_size=img_size, fov_scale=fov_scale)` and returns a 1-element `list[dict]` PEAR action `[ {{"arm": {{"x": dx, "y": dy, "z": dz, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}}, "gripper": {{"width": 0.0}}}} ]`.

Return ONLY the single ```python ... ``` code block."""


def extract_python_code_block(text: str) -> str:
    """Extract the last fenced Python code block (stripping any `<think>` preamble)."""
    answer = text.rpartition("</think>")[2] if "</think>" in text else text
    matches = PYTHON_FENCE_RE.findall(answer)
    if not matches:
        raise ValueError("No ```python ... ``` fenced code block found in VLM synthesis output")
    return matches[-1].strip()


def validate_synthesized_skills(sandbox: MathOnlySkillSandbox) -> dict[str, Any]:
    """Run deterministic mathematical unit tests on synthesized skills (zero simulator / zero oracle)."""
    missing = [name for name in REQUIRED_SKILLS if name not in sandbox.functions]
    if missing:
        raise ValueError(f"Missing required skills: {missing}")

    # Test 1: wrist_pixel_to_xy_delta geometry & linearity
    c0, _ = sandbox.call_raw("wrist_pixel_to_xy_delta", {"u": 256.0, "v": 256.0, "z_cm": 25.0, "img_size": 512, "fov_scale": 1.0})
    if not (isinstance(c0, dict) and abs(float(c0["dx"])) < 1e-5 and abs(float(c0["dy"])) < 1e-5):
        raise ValueError(f"Center pixel must yield (0, 0), got {c0}")

    top, _ = sandbox.call_raw("wrist_pixel_to_xy_delta", {"u": 256.0, "v": 128.0, "z_cm": 24.0, "img_size": 512, "fov_scale": 1.0})
    if not (float(top["dx"]) > 0.0 and abs(float(top["dy"])) < 1e-5):
        raise ValueError(f"Top pixel (v < center) must yield dx > 0, dy == 0; got {top}")

    right, _ = sandbox.call_raw("wrist_pixel_to_xy_delta", {"u": 384.0, "v": 256.0, "z_cm": 24.0, "img_size": 512, "fov_scale": 1.0})
    if not (float(right["dy"]) > 0.0 and abs(float(right["dx"])) < 1e-5):
        raise ValueError(f"Right pixel (u > center) must yield dy > 0, dx == 0; got {right}")

    right2, _ = sandbox.call_raw("wrist_pixel_to_xy_delta", {"u": 384.0, "v": 256.0, "z_cm": 48.0, "img_size": 512, "fov_scale": 1.0})
    if abs(float(right2["dy"]) - 2.0 * float(right["dy"])) > 1e-4:
        raise ValueError(f"wrist_pixel_to_xy_delta must scale linearly with z_cm: {right} vs {right2}")

    # Test 2: plan_approach_and_descend respects safe_stop_z and net (dx, dy)
    app_acts, ms_app = sandbox.call_as_pear_actions(
        "plan_approach_and_descend",
        {"dx": 10.0, "dy": -8.0, "dz_total": -22.0, "safe_stop_z": 8.0, "cur_z": 25.0},
        max_k=4,
    )
    sum_x = sum(a["arm"]["x"] for a in app_acts)
    sum_y = sum(a["arm"]["y"] for a in app_acts)
    sum_z = sum(a["arm"]["z"] for a in app_acts)
    if abs(sum_x - 10.0) > 0.5 or abs(sum_y - (-8.0)) > 0.5:
        raise ValueError(f"plan_approach_and_descend net (dx, dy) mismatch: ({sum_x}, {sum_y}) vs (10, -8)")
    if 25.0 + sum_z < 8.0 - 0.1:
        raise ValueError(f"plan_approach_and_descend violated safe_stop_z=8.0: final_z={25.0 + sum_z}")
    if any(abs(a["gripper"]["width"]) > 1e-6 for a in app_acts):
        raise ValueError("plan_approach_and_descend must keep gripper.width == 0")

    # Test 3: plan_lift_and_transport lifts first then transports horizontally
    lt_acts, ms_lt = sandbox.call_as_pear_actions(
        "plan_lift_and_transport",
        {"dx": 12.0, "dy": -10.0, "lift_z": 15.0},
        max_k=4,
    )
    if len(lt_acts) < 2:
        raise ValueError(f"plan_lift_and_transport must return >= 2 sequential actions, got {len(lt_acts)}")
    if lt_acts[0]["arm"]["z"] <= 0.0:
        raise ValueError(f"plan_lift_and_transport step 0 must lift (+z), got {lt_acts[0]}")
    if abs(sum(a["arm"]["x"] for a in lt_acts) - 12.0) > 0.5 or abs(sum(a["arm"]["y"] for a in lt_acts) - (-10.0)) > 0.5:
        raise ValueError(f"plan_lift_and_transport net xy mismatch: {lt_acts}")
    if abs(sum(a["arm"]["z"] for a in lt_acts) - 15.0) > 0.5:
        raise ValueError(f"plan_lift_and_transport net lift_z mismatch: {lt_acts}")
    if any(abs(a["gripper"]["width"]) > 1e-6 for a in lt_acts):
        raise ValueError("plan_lift_and_transport must keep gripper.width == 0")

    # Test 4: align_wrist_pixel emits valid PEAR action matching wrist geometry
    al_acts, ms_al = sandbox.call_as_pear_actions(
        "align_wrist_pixel",
        {"u": 320.0, "v": 180.0, "z_cm": 20.0, "dz": -4.0, "img_size": 512, "fov_scale": 1.0},
        max_k=4,
    )
    if not (al_acts[0]["arm"]["x"] > 0.0 and al_acts[0]["arm"]["y"] > 0.0 and abs(al_acts[0]["arm"]["z"] - (-4.0)) < 0.2):
        raise ValueError(f"align_wrist_pixel direction/dz mismatch: {al_acts}")

    return {
        "unit_tests_passed": True,
        "required_skills_verified": list(REQUIRED_SKILLS),
        "all_skills": [s["name"] for s in sandbox.signatures],
        "unit_test_exec_ms": round(ms_app + ms_lt + ms_al, 4),
    }


def synthesize_skill_library(
    *,
    base_url: str,
    model: str,
    skill_dir: Path,
    max_attempts: int = 3,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    reasoning_effort: str | None = "low",
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Stage 1: Call VLM endpoint once (with math-only retry feedback) and persist verified `robot_skills.py`."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Write `robot_skills.py` implementing all 4 pure-Python geometry & chunk helpers "
                "(`wrist_pixel_to_xy_delta`, `plan_approach_and_descend`, `plan_lift_and_transport`, "
                "`align_wrist_pixel`) strictly following the PEAR camera & action spec."
            ),
        },
    ]

    last_err = ""
    total_out_toks = 0
    total_wall_sec = 0.0

    for attempt in range(1, max(1, max_attempts) + 1):
        resp = stream_chat_completion(
            base_url,
            model,
            messages,
            tools=None,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
            enable_thinking=True,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        total_out_toks += int(resp["completion_tokens"])
        total_wall_sec += float(resp["llm_thinking_sec"])
        messages.append({"role": "assistant", "content": resp["content"]})

        try:
            code = extract_python_code_block(resp["content"])
            sandbox = MathOnlySkillSandbox(code)
            test_report = validate_synthesized_skills(sandbox)

            skill_dir.mkdir(parents=True, exist_ok=True)
            skill_py = skill_dir / "robot_skills.py"
            skill_py.write_text(code.rstrip() + "\n", encoding="utf-8")
            sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()

            manifest = {
                "model": model,
                "base_url": base_url,
                "attempts": attempt,
                "synthesis_output_tokens": total_out_toks,
                "synthesis_wall_sec": round(total_wall_sec, 3),
                "skill_file": str(skill_py.resolve()),
                "sha256": sha256,
                "signatures": sandbox.signatures,
                "validation": test_report,
                "oracle_leaks": 0,
            }
            (skill_dir / "skill_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            return manifest
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            messages.append({
                "role": "user",
                "content": (
                    f"Validation failed on attempt {attempt} with error:\n{last_err}\n\n"
                    "Fix the code and output a single corrected ```python ... ``` block."
                ),
            })

    raise RuntimeError(f"Skill synthesis failed after {max_attempts} attempts; last error: {last_err}")


# ---------------------------------------------------------------------------
# Stage 2: Cross-Task Skill-Reuse Rollout & Action/Skill Parser
# ---------------------------------------------------------------------------

def build_skill_eval_prompts(
    instruction: str,
    sandbox: MathOnlySkillSandbox,
    *,
    max_chunk_k: int = 4,
) -> tuple[str, str]:
    """Build zero-privilege `PEAR` `PROMPT=plain` system prompt augmented with reusable skill signatures."""
    base_sys, _ = build_pear_prompts(instruction, chunk_mode="fixed", chunk_k=1)
    sig_lines = "\n".join(
        f"- `{s['signature']}`" + (f" — {s['doc']}" if s["doc"] else "")
        for s in sandbox.signatures
    )
    skill_block = (
        "\n\n## REUSABLE GEOMETRY & CHUNK SKILLS (ZERO-LATENCY SANDBOX)\n\n"
        "You have verified math/trajectory helpers available (execute in <0.1ms to emit exact cm/rad actions, "
        "so you do NOT need to manually do pinhole division or multi-step waypoint arithmetic):\n"
        f"{sig_lines}\n\n"
        f"In your single final ```json ... ``` block, output EITHER:\n"
        "1. A concise skill call: `{\"skill\": \"<name>\", \"args\": {...}}`\n"
        "2. A standard raw PEAR action: `{\"arm\": {...}, \"gripper\": {...}}` (best for gripper open/close or 1-step tweaks)\n"
        f"3. A sequential list of up to {max_chunk_k} skill calls and/or raw PEAR actions executed back-to-back "
        "(automatically interrupted if contact/stall or gripper transition occurs)."
    )
    reminder = (
        "The current camera frames follow. End your response with one ```json ... ``` block containing "
        "either a concise skill call `{\"skill\": ..., \"args\": {...}}`, a raw PEAR action, or a short list."
    )
    return base_sys + skill_block, reminder


def parse_and_resolve_skill_or_action(
    text: str,
    sandbox: MathOnlySkillSandbox,
    *,
    max_k: int = 4,
) -> dict[str, Any]:
    """Parse final JSON block as raw PEAR action(s), skill call(s), or mixed list; execute skills in sandbox."""
    answer = text.rpartition("</think>")[2] if "</think>" in text else text
    matches = JSON_FENCE_RE.findall(answer)
    if matches:
        raw_str = matches[-1].strip()
    else:
        b0, b1 = answer.find("{"), answer.rfind("}")
        l0, l1 = answer.find("["), answer.rfind("]")
        if l0 != -1 and (b0 == -1 or l0 < b0) and l1 > l0:
            raw_str = answer[l0 : l1 + 1]
        elif b0 != -1 and b1 > b0:
            raw_str = answer[b0 : b1 + 1]
        else:
            raise ValueError("No JSON block found in assistant response")

    obj = json.loads(raw_str)
    items = obj if isinstance(obj, list) else [obj]
    if not items:
        raise ValueError("Empty JSON action/skill list")

    resolved_actions: list[dict[str, dict[str, float]]] = []
    skill_calls = 0
    raw_calls = 0
    skill_exec_ms = 0.0
    skills_used: list[str] = []

    for item in items:
        if len(resolved_actions) >= max_k:
            break
        if not isinstance(item, dict):
            raise ValueError(f"Expected dict item in JSON output, got {type(item).__name__}")
        if "skill" in item:
            sname = str(item["skill"]).strip()
            sargs = item.get("args", item.get("arguments", {}))
            rem = max(1, max_k - len(resolved_actions))
            acts, dt_ms = sandbox.call_as_pear_actions(sname, sargs, max_k=rem)
            resolved_actions.extend(acts[:rem])
            skill_calls += 1
            skill_exec_ms += dt_ms
            skills_used.append(sname)
        else:
            resolved_actions.append(validate_pear_action(item))
            raw_calls += 1

    if not resolved_actions:
        raise ValueError("Resolved zero valid PEAR actions")

    return {
        "actions": resolved_actions[:max_k],
        "skill_calls": skill_calls,
        "raw_calls": raw_calls,
        "skill_exec_ms": round(skill_exec_ms, 4),
        "skills_used": skills_used,
    }


async def run_skill_episode(
    spec: dict[str, Any],
    *,
    sandbox: MathOnlySkillSandbox,
    base_url: str,
    model: str,
    simulator_python: str,
    worker_script: str,
    out_root: Path,
    visual_window: int,
    fold_mode: str,
    fold_period: int,
    max_chunk_k: int,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str | None,
    timeout: float,
) -> dict[str, Any]:
    ep_id = spec["episode_id"]
    ep_dir = out_root / ep_id
    ep_dir.mkdir(parents=True, exist_ok=True)

    ep: dict[str, Any] = {
        "episode_id": ep_id,
        "backend": "pear_skill_library",
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "trial_id": spec["trial_id"],
        "task_name": spec.get("task_name", ""),
        "instruction": "",
        "status": "error",
        "end_reason": "error",
        "task_success": False,
        "decision_calls": 0,
        "physical_actions_executed": 0,
        "interrupts_triggered": 0,
        "total_native_steps": 0,
        "llm_thinking_sec": 0.0,
        "prefill_ttft_sec": 0.0,
        "decode_sec": 0.0,
        "sim_wall_sec": 0.0,
        "total_output_tokens": 0,
        "total_prefill_tokens": 0,
        "total_images_sent": 0,
        "parse_errors": 0,
        "truncated_4096_or_max_turns": 0,
        "saw_ts_in_resp": 0,
        "skill_calls": 0,
        "raw_calls": 0,
        "skill_exec_ms": 0.0,
        "skills_used": [],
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

        sys_prompt, reminder = build_skill_eval_prompts(open_resp["instruction"], sandbox, max_chunk_k=max_chunk_k)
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
                enable_thinking=True,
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
                resolved = parse_and_resolve_skill_or_action(llm_resp["content"], sandbox, max_k=max_chunk_k)
            except Exception as exc:
                ep["parse_errors"] += 1
                ep["end_reason"] = "parse_error"
                ep["status"] = "completed"
                ep["parse_error_detail"] = f"{type(exc).__name__}: {exc}"
                trace.append({
                    "turn": turn,
                    "parse_error": f"{type(exc).__name__}: {exc}",
                    "completion_tokens": llm_resp["completion_tokens"],
                    "content_tail": llm_resp["content"][-400:],
                })
                break

            actions = resolved["actions"]
            ep["skill_calls"] += resolved["skill_calls"]
            ep["raw_calls"] += resolved["raw_calls"]
            ep["skill_exec_ms"] = round(ep["skill_exec_ms"] + resolved["skill_exec_ms"], 4)
            ep["skills_used"].extend(resolved["skills_used"])

            step_resp = await asyncio.to_thread(
                worker.rpc,
                {"cmd": "step_chunk", "actions": actions, "interrupt_on_gripper": True},
            )
            ep["physical_actions_executed"] += int(step_resp["actions_executed"])
            ep["total_native_steps"] = int(step_resp["total_native_steps"])
            ep["sim_wall_sec"] = round(ep["sim_wall_sec"] + float(step_resp["sim_wall_sec"]), 4)
            if step_resp.get("interrupted"):
                ep["interrupts_triggered"] += 1

            trace.append({
                "turn": turn,
                "images_sent": imgs_sent,
                "prefix_mutated": prefix_mutated,
                "completion_tokens": llm_resp["completion_tokens"],
                "llm_thinking_sec": llm_resp["llm_thinking_sec"],
                "prefill_ttft_sec": llm_resp["prefill_ttft_sec"],
                "decode_sec": llm_resp["decode_sec"],
                "skill_calls": resolved["skill_calls"],
                "raw_calls": resolved["raw_calls"],
                "skill_exec_ms": resolved["skill_exec_ms"],
                "skills_used": resolved["skills_used"],
                "actions": actions,
                "actions_executed": step_resp["actions_executed"],
                "reasoning_excerpt": llm_resp["reasoning_content"][:3000],
                "done": bool(step_resp["done"]),
                "success": bool(step_resp["success"]),
            })
            cur_state = step_resp["state"]

            if step_resp["done"]:
                ep["task_success"] = bool(step_resp["success"])
                ep["end_reason"] = "env_success" if ep["task_success"] else "env_budget"
                ep["status"] = "completed"
                break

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
        await asyncio.to_thread(worker.close)
        _finalize_episode_metrics(ep, wall_start)
        (ep_dir / "trace.jsonl").write_text("\n".join(json.dumps(x) for x in trace) + "\n", encoding="utf-8")
        (ep_dir / "result.json").write_text(json.dumps(ep, indent=2) + "\n", encoding="utf-8")
    return ep


async def run_skill_eval_sweep(args: argparse.Namespace) -> dict[str, Any]:
    skill_py = Path(args.skill_dir) / "robot_skills.py"
    if not skill_py.is_file():
        raise FileNotFoundError(f"Missing synthesized skill library: {skill_py} (run --synthesize-skills first!)")
    sandbox = MathOnlySkillSandbox(skill_py.read_text(encoding="utf-8"))
    val_report = validate_synthesized_skills(sandbox)

    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    task_ids = parse_int_spec(args.task_ids)
    trials = parse_int_spec(args.init_states)
    specs = [
        {"episode_id": f"t{tid:02d}_s{sid:02d}", "suite": args.suite, "task_id": tid, "trial_id": sid}
        for tid in task_ids
        for sid in trials
    ]

    base_urls = [u.strip() for u in args.base_urls.split(",") if u.strip()]
    sem = asyncio.Semaphore(max(1, args.concurrency))
    results: list[dict[str, Any]] = []

    async def _worker(idx: int, spec: dict[str, Any]) -> dict[str, Any]:
        ep_res_p = out_root / spec["episode_id"] / "result.json"
        if args.resume and ep_res_p.is_file():
            prev = json.loads(ep_res_p.read_text(encoding="utf-8"))
            if prev.get("status") == "completed":
                return prev
        async with sem:
            return await run_skill_episode(
                spec,
                sandbox=sandbox,
                base_url=base_urls[idx % len(base_urls)],
                model=args.model,
                simulator_python=args.simulator_python,
                worker_script=args.worker_script,
                out_root=out_root,
                visual_window=args.visual_window,
                fold_mode=args.fold_mode,
                fold_period=args.fold_period,
                max_chunk_k=args.max_chunk_k,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                reasoning_effort=args.reasoning_effort,
                timeout=args.timeout,
            )

    results = await asyncio.gather(*[_worker(i, sp) for i, sp in enumerate(specs)])

    cfg_meta = {
        "backend": "pear_skill_library",
        "model": args.model,
        "suite": args.suite,
        "task_ids": task_ids,
        "trials": trials,
        "skill_dir": str(Path(args.skill_dir).resolve()),
        "skills_loaded": [s["name"] for s in sandbox.signatures],
        "visual_window": args.visual_window,
        "fold_mode": args.fold_mode,
        "fold_period": args.fold_period,
        "max_chunk_k": args.max_chunk_k,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
        "timeout": args.timeout,
    }
    summary = summarize_sweep(results, config=cfg_meta)
    total_skill_calls = sum(int(r.get("skill_calls", 0)) for r in results)
    total_raw_calls = sum(int(r.get("raw_calls", 0)) for r in results)
    skill_hist = Counter(name for r in results for name in (r.get("skills_used") or []))
    summary.update({
        "skill_validation": val_report,
        "total_skill_calls": total_skill_calls,
        "total_raw_calls": total_raw_calls,
        "skill_call_ratio": round(total_skill_calls / max(1, total_skill_calls + total_raw_calls), 4),
        "mean_skill_exec_ms_per_ep": round(
            statistics.mean(float(r.get("skill_exec_ms", 0.0)) for r in results), 4
        ) if results else 0.0,
        "skill_name_histogram": dict(sorted(skill_hist.items())),
    })
    (out_root / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (AST Security, Synthesis Parsing & Mock Skill-to-Chunk)
# ---------------------------------------------------------------------------

MOCK_VALID_SKILLS_PY = '''
import math

def wrist_pixel_to_xy_delta(u, v, z_cm, img_size=512, fov_scale=1.0):
    """Convert wrist pixel (u, v) at height z_cm to relative (dx, dy) in cm."""
    half = float(img_size) / 2.0
    dx = float(fov_scale) * float(z_cm) * (half - float(v)) / half
    dy = float(fov_scale) * float(z_cm) * (float(u) - half) / half
    return {"dx": round(dx, 2), "dy": round(dy, 2)}

def plan_approach_and_descend(dx, dy, dz_total, safe_stop_z=8.0, cur_z=25.0):
    """Move horizontally in free space then descend no lower than safe_stop_z."""
    acts = []
    dx_f, dy_f = float(dx), float(dy)
    if math.hypot(dx_f, dy_f) > 1e-3:
        acts.append({"arm": {"x": round(dx_f, 2), "y": round(dy_f, 2), "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}})
    dz_req = float(dz_total)
    if dz_req < 0.0:
        actual_dz = min(0.0, max(dz_req, float(safe_stop_z) - float(cur_z)))
    else:
        actual_dz = dz_req
    if abs(actual_dz) > 1e-3 or not acts:
        acts.append({"arm": {"x": 0.0, "y": 0.0, "z": round(actual_dz, 2), "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}})
    return acts

def plan_lift_and_transport(dx, dy, lift_z=15.0):
    """Lift straight up by lift_z cm, then transport horizontally by (dx, dy) cm."""
    lz = abs(float(lift_z))
    dx_f, dy_f = float(dx), float(dy)
    acts = [{"arm": {"x": 0.0, "y": 0.0, "z": round(lz, 2), "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}]
    if math.hypot(dx_f, dy_f) > 25.0:
        acts.append({"arm": {"x": round(dx_f * 0.5, 2), "y": round(dy_f * 0.5, 2), "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}})
        acts.append({"arm": {"x": round(dx_f * 0.5, 2), "y": round(dy_f * 0.5, 2), "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}})
    else:
        acts.append({"arm": {"x": round(dx_f, 2), "y": round(dy_f, 2), "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}})
    return acts

def align_wrist_pixel(u, v, z_cm, dz=0.0, img_size=512, fov_scale=1.0):
    """Emit one precise PEAR action aligning over wrist pixel (u, v) with optional dz."""
    d = wrist_pixel_to_xy_delta(u, v, z_cm, img_size=img_size, fov_scale=fov_scale)
    return [{"arm": {"x": d["dx"], "y": d["dy"], "z": round(float(dz), 2), "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}]
'''


def _run_self_test() -> int:
    # 1. AST sandbox MUST block ALL malicious code patterns!
    malicious_payloads = [
        ("os import", "import os\ndef f(): return os.system('id')"),
        ("from os import", "from os import popen\ndef f(): return 1"),
        ("dunder __import__", "def f(): return __import__('os')"),
        ("open file IO", "def f(): return open('/etc/passwd').read()"),
        ("eval/exec", "def f(): return eval('1+1')"),
        ("dunder __class__ escape", "def f(): return ().__class__.__base__.__subclasses__()"),
        ("class def", "class Evil:\n    pass"),
        ("oracle leak", "def f(): return {'task_success': True}"),
    ]
    for label, payload in malicious_payloads:
        try:
            MathOnlySkillSandbox(payload)
            raise AssertionError(f"Sandbox FAILED to block malicious payload: {label}")
        except SandboxSecurityError:
            pass

    # 2. Valid synthesis parsing + unit tests + manifest persistence
    mock_llm_text = f"<think>Deriving pure math helpers.</think>\n```python\n{MOCK_VALID_SKILLS_PY}\n```"
    code = extract_python_code_block(mock_llm_text)
    sandbox = MathOnlySkillSandbox(code)
    val_rep = validate_synthesized_skills(sandbox)
    assert val_rep["unit_tests_passed"] is True
    assert set(REQUIRED_SKILLS).issubset(set(val_rep["all_skills"]))

    # 3. Stage 2 prompt injection (zero oracle terms!) + skill-to-chunk & mixed-list resolution (<1ms)
    sys_p, rem_p = build_skill_eval_prompts("pick up the black bowl and place it on the plate", sandbox, max_chunk_k=4)
    assert not ORACLE_LEAK_RE.search(sys_p) and "plan_lift_and_transport" in sys_p and "wrist_pixel_to_xy_delta" in sys_p

    # 3a. Single skill call -> 2-pose chunk
    out1 = parse_and_resolve_skill_or_action(
        '<think>Bowl grasped, lift and transport to plate.</think>\n```json\n{"skill": "plan_lift_and_transport", "args": {"dx": 14.0, "dy": -9.0, "lift_z": 15.0}}\n```',
        sandbox,
        max_k=4,
    )
    assert len(out1["actions"]) == 2 and out1["skill_calls"] == 1 and out1["raw_calls"] == 0
    assert out1["actions"][0]["arm"]["z"] == 15.0 and out1["actions"][1]["arm"]["x"] == 14.0
    assert out1["skill_exec_ms"] < 10.0

    # 3b. Mixed list: align_wrist_pixel skill + raw gripper close
    out2 = parse_and_resolve_skill_or_action(
        '```json\n[{"skill": "align_wrist_pixel", "args": {"u": 320, "v": 192, "z_cm": 16.0, "dz": -6.0}}, {"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": -8.0}}]\n```',
        sandbox,
        max_k=4,
    )
    assert len(out2["actions"]) == 2 and out2["skill_calls"] == 1 and out2["raw_calls"] == 1
    assert out2["actions"][0]["arm"]["x"] > 0.0 and out2["actions"][0]["arm"]["y"] > 0.0
    assert out2["actions"][1]["gripper"]["width"] == -8.0

    # 3c. Raw PEAR action pass-through
    out3 = parse_and_resolve_skill_or_action(
        '```json\n{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 8.0}}\n```',
        sandbox,
        max_k=4,
    )
    assert len(out3["actions"]) == 1 and out3["skill_calls"] == 0 and out3["raw_calls"] == 1

    # 4. Persistence round-trip check
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "robot_skills.py"
        sp.write_text(code, encoding="utf-8")
        sb2 = MathOnlySkillSandbox(sp.read_text(encoding="utf-8"))
        assert validate_synthesized_skills(sb2)["unit_tests_passed"] is True

    print(
        "SKILL_LIBRARY_RUNNER_SELF_TEST_OK: AST math-only sandbox blocked all 8 malicious payloads, "
        "synthesized skill parsing & deterministic geometry unit tests passed, and skill-call/mixed-chunk "
        "resolution (<1ms) + zero-privilege prompt verified."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthesize-skills", action="store_true", help="Stage 1: synthesize & validate robot_skills.py")
    ap.add_argument("--eval-skills", action="store_true", help="Stage 2: cross-task rollout reusing robot_skills.py")
    ap.add_argument("--skill-dir", type=Path, default=None, help="Directory holding robot_skills.py & skill_manifest.json")
    ap.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible endpoint for Stage 1 synthesis")
    ap.add_argument("--base-urls", type=str, default=None, help="Comma-separated endpoints for Stage 2 parallel eval")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--max-synth-attempts", type=int, default=3)
    ap.add_argument("--suite", type=str, default="libero_spatial")
    ap.add_argument("--task-ids", type=str, default="0-9")
    ap.add_argument("--init-states", type=str, default="0-2")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--simulator-python", type=str, default=None)
    ap.add_argument("--worker-script", type=str, default=str(Path(__file__).resolve().parent / "pear_libero_worker.py"))
    ap.add_argument("--visual-window", type=int, default=2)
    ap.add_argument("--fold-mode", choices=("periodic", "sliding"), default="periodic")
    ap.add_argument("--fold-period", type=int, default=4)
    ap.add_argument("--max-chunk-k", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=35)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reasoning-effort", type=str, default="low")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    if not (args.synthesize_skills or args.eval_skills):
        ap.error("Pass --synthesize-skills, --eval-skills, or --self-test")
    if args.skill_dir is None or not args.model:
        ap.error("--skill-dir and --model are required")

    if args.synthesize_skills:
        url = args.base_url or (args.base_urls.split(",")[0].strip() if args.base_urls else None)
        if not url:
            ap.error("--base-url (or --base-urls) is required for --synthesize-skills")
        manifest = synthesize_skill_library(
            base_url=url,
            model=args.model,
            skill_dir=args.skill_dir,
            max_attempts=args.max_synth_attempts,
            max_tokens=args.max_tokens,
            temperature=0.2,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
        )
        print(json.dumps(manifest, indent=2))

    if args.eval_skills:
        if not args.base_urls and args.base_url:
            args.base_urls = args.base_url
        if not (args.base_urls and args.output_dir and args.simulator_python):
            ap.error("--base-urls, --output-dir, and --simulator-python are required for --eval-skills")
        summary = asyncio.run(run_skill_eval_sweep(args))
        print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
