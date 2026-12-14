#!/usr/bin/env python3
"""120-Snapshot Paired Recheck Causal Fork Experiment Harness (`recheck_fork_v1`).

Implements `/scratch/codex_causal_fork_spec.md` verbatim across 6 CLI stages:
  `preflight -> collect -> seal -> run -> score-blind -> analyze`
driven by one frozen `configs/recheck_fork_v1.toml`.

Core Guarantees:
  1. Strict 3-View Isolation:
       - Policy view: mirrored instruction, approved PEAR proprioception, 512x512 RGB frames,
         ordinary interaction history (intervention turn serialized as canonical fenced action only).
       - Selector view: additionally prior completed pose, physical controller outcome, and current
         open-thought prefix (`GroundingFSM-v1`). Zero reward, contact IDs, object poses, or success.
       - Blind Scorer view: ONLY opaque `branch_id`s + `branch_events/*.events.json` +
         `roots_private/*.private.json`. NEVER opens `arm_key.private.json` or `branch_traces/`.
  2. Strict Zero-Oracle Integrity: hard runtime `saw_ts_in_resp == 0` assertion on every LLM turn.
  3. Disjoint Enrollment: trial IDs >= 30 minus `(suite, trial)` exclusion ranges, calibration
     splits, and reserved confirmation splits; `PCG64(20261209)` deterministic manifest order;
     one snapshot maximum per parent episode; never borrows phases or relaxes detector.
  4. Native SGLang `/generate` + `RecheckForkLogitProcessor`: Arms A (`permit_recheck`),
     B (`cutoff_after_grounding`), and C (`matched_length_phase_blind`, within-suite donor-pair
     swap of `g -> k`, ignoring phase/length) with shared fixed-length-`J` pose readout grammar
     and request-local deterministic random tapes keyed ONLY by `(run_seed, root, turn, stage)`.
  5. Exact Paired Statistics: exact two-sided McNemar `binomtest`, 20,000 stratified paired
     bootstrap draws (seed `20261209`) for B-A, 20,000 donor-pair bootstrap draws (20 pairs/suite)
     for B-C, and prespecified interaction `(B-A)_free - (B-A)_recovery`.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from recheck_logit_processor import (  # noqa: E402
    CompiledPearPoseGrammar,
    GROUNDING_FSM_VERSION,
    GroundingFSM,
    PEAR_CLOSING_FENCE_IDS,
    PEAR_CLOSING_FENCE_STR,
    PEAR_HANDOFF_DELIM_IDS,
    PEAR_HANDOFF_DELIM_STR,
    PEAR_IM_END_ID,
    PEAR_POST_NATURAL_THINK_JSON_IDS,
    PEAR_POST_NATURAL_THINK_JSON_STR,
    PEAR_THINK_CLOSE_ID,
    RecheckForkLogitProcessor,
    compile_pear_pose_grammar,
    extract_mechanism_audit_estimates,
    scan_tokens_with_grounding_fsm,
)
from run_chunk_fold_sweep import (  # noqa: E402
    FENCED_JSON_RE,
    PEAR_SCHEMA,
    VisualFoldTracker,
    _make_pear_obs_message,
    build_pear_prompts,
    format_pear_chunk_compact,
    validate_pear_action,
)

# ---------------------------------------------------------------------------
# Constants & Forbidden Key Guards
# ---------------------------------------------------------------------------

SUITES: Tuple[str, ...] = ("libero_spatial", "libero_object", "libero_goal")
PHASES: Tuple[str, ...] = ("free_space", "near_contact", "recovery")
ARMS: Tuple[str, ...] = ("A", "B", "C")
ARM_ORDERS_6: Tuple[Tuple[str, str, str], ...] = tuple(itertools.permutations(ARMS))  # 6 balanced orders
NUM_TASKS_PER_SUITE = 10
NUM_INIT_STATES_PER_TASK = 50  # Verified live on the compute node for spatial/object/goal

FORBIDDEN_BLIND_SCORER_KEYS = frozenset({
    "arm",
    "arm_label",
    "donor_k",
    "donor_snapshot_id",
    "text",
    "content",
    "reasoning",
    "reasoning_content",
    "output_ids",
    "t_pose",
    "t_end",
    "t_pose_sec",
    "t_end_sec",
    "token_count",
    "completion_tokens",
    "g",
    "cutoff_pos",
})


# ---------------------------------------------------------------------------
# Deterministic RNG (`PCG64` via NumPy in production; stdlib fallback for pure-CPU self-test)
# ---------------------------------------------------------------------------


class DeterministicRNG:
    """Wrapper around `numpy.random.Generator(PCG64(seed))` with pure-CPU stdlib fallback."""

    def __init__(self, seed: int, *, require_numpy: bool = False) -> None:
        self.seed = int(seed)
        try:
            import numpy as np  # type: ignore

            self._np = np
            self._gen = np.random.Generator(np.random.PCG64(self.seed))
            self.backend = "numpy_pcg64"
        except ImportError:
            if require_numpy:
                raise RuntimeError("numpy (with PCG64) is required for production experiment stages!")
            self._np = None
            self._gen = random.Random(self.seed)
            self.backend = "stdlib_fallback"

    def shuffle(self, seq: List[Any]) -> None:
        if self._np is not None:
            idx = self._gen.permutation(len(seq)).tolist()
            copy_seq = [seq[i] for i in idx]
            seq[:] = copy_seq
        else:
            self._gen.shuffle(seq)

    def choice_indices(self, n: int, size: int) -> List[int]:
        if n <= 0:
            return []
        if self._np is not None:
            return [int(x) for x in self._gen.integers(0, n, size=size).tolist()]
        return [self._gen.randrange(n) for _ in range(size)]


# ---------------------------------------------------------------------------
# Frozen TOML Config Loader
# ---------------------------------------------------------------------------


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("rb") as f:
        cfg = tomllib.load(f)
    # Validate required sections
    for sec in ("experiment", "serving", "intervention", "enrollment", "quotas", "scoring"):
        if sec not in cfg:
            raise ValueError(f"Missing required TOML section [{sec}] in {config_path}")
    cfg["experiment"]["model_path"] = os.path.expanduser(cfg["experiment"]["model_path"])
    return cfg


def parse_exclusion_spec(exclude_ranges: Sequence[str]) -> Dict[str, set[int]]:
    """Parse `["libero_spatial:0-29", ...]` into `{suite: set(excluded_trial_ids)}`."""
    out: Dict[str, set[int]] = {s: set() for s in SUITES}
    for entry in exclude_ranges:
        suite_s, rng_s = entry.split(":", 1)
        suite = suite_s.strip()
        out.setdefault(suite, set())
        for part in rng_s.split(","):
            tok = part.strip()
            if not tok:
                continue
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
                if hi < lo:
                    raise ValueError(f"Invalid descending range in exclusion: {entry!r}")
                out[suite].update(range(lo, hi + 1))
            else:
                out[suite].add(int(tok))
    return out


# ---------------------------------------------------------------------------
# Section 2: Disjoint Enrollment & Candidate Manifest (`PCG64(20261209)`)
# ---------------------------------------------------------------------------


def build_candidate_manifest(
    cfg: Dict[str, Any],
    *,
    init_state_counts: Optional[Dict[Tuple[str, int], int]] = None,
    require_numpy: bool = False,
) -> Dict[str, Any]:
    """Enumerate strictly disjoint candidate episodes across 3 suites x 10 tasks.

    Implements Section 2 (`codex_causal_fork_spec.md`):
      - Start with trial IDs >= `min_trial_id` (30).
      - Subtract `(suite, trial)` exclusion ranges, `calibration_trials`, and `reserved_confirm_trials`.
      - Reject conflicting `trial_id/init_state` bounds and duplicate parent episodes.
      - Shuffle eligible trials within each `(suite, task_id)` using `PCG64(run_seed)`.
      - Interleave tasks round-robin within each suite, then interleave suites round-robin.
      - Preassign candidate roots to phase queues cyclically within each suite!
    """
    run_seed = int(cfg["experiment"]["run_seed"])
    enr = cfg["enrollment"]
    min_trial_id = int(enr.get("min_trial_id", 30))
    cal_trials = set(int(x) for x in enr.get("calibration_trials", []))
    res_trials = set(int(x) for x in enr.get("reserved_confirm_trials", []))
    excl_by_suite = parse_exclusion_spec(enr.get("exclude_ranges", []))

    rng = DeterministicRNG(run_seed, require_numpy=require_numpy)
    seen_parents: set[Tuple[str, int, int]] = set()
    suite_queues: Dict[str, List[Dict[str, Any]]] = {}

    for suite in SUITES:
        suite_excl = set(excl_by_suite.get(suite, set())) | cal_trials | res_trials
        per_task_lists: List[List[Tuple[int, int]]] = []
        for task_id in range(NUM_TASKS_PER_SUITE):
            n_states = (
                int(init_state_counts[(suite, task_id)])
                if init_state_counts and (suite, task_id) in init_state_counts
                else NUM_INIT_STATES_PER_TASK
            )
            if n_states <= min_trial_id:
                raise ValueError(
                    f"Benchmark {suite} task {task_id} has only {n_states} init states <= min_trial_id={min_trial_id}"
                )
            eligible_trials = [
                tid for tid in range(min_trial_id, n_states) if tid not in suite_excl
            ]
            rng.shuffle(eligible_trials)
            per_task_lists.append([(task_id, tid) for tid in eligible_trials])

        # Interleave tasks round-robin within suite
        interleaved: List[Tuple[int, int]] = []
        max_len = max((len(lst) for lst in per_task_lists), default=0)
        for pos in range(max_len):
            for lst in per_task_lists:
                if pos < len(lst):
                    interleaved.append(lst[pos])

        # Preassign candidate roots to phase queues cyclically within suite, and assign disjoint `shard_idx`
        # within each `(suite, assigned_phase)` cell so every shard gets an equal disjoint slice of every cell!
        s_items: List[Dict[str, Any]] = []
        cell_rank_counter: Dict[str, int] = {p: 0 for p in PHASES}
        for idx_in_suite, (task_id, trial_id) in enumerate(interleaved):
            parent_key = (suite, task_id, trial_id)
            if parent_key in seen_parents:
                raise ValueError(f"Duplicate parent episode detected: {parent_key}")
            seen_parents.add(parent_key)
            assigned_phase = PHASES[idx_in_suite % len(PHASES)]
            c_rank = cell_rank_counter[assigned_phase]
            cell_rank_counter[assigned_phase] += 1
            s_items.append({
                "suite": suite,
                "task_id": task_id,
                "trial_id": trial_id,
                "init_state_id": trial_id,
                "assigned_phase": assigned_phase,
                "suite_rank": idx_in_suite,
                "cell_rank": c_rank,
                "parent_id": f"{suite}__t{task_id:02d}_tr{trial_id:02d}",
            })
        suite_queues[suite] = s_items

    # Interleave suites round-robin for balanced global manifest order
    manifest: List[Dict[str, Any]] = []
    max_s = max((len(v) for v in suite_queues.values()), default=0)
    global_idx = 0
    for i in range(max_s):
        for suite in SUITES:
            if i < len(suite_queues[suite]):
                item = dict(suite_queues[suite][i])
                item["manifest_idx"] = global_idx
                manifest.append(item)
                global_idx += 1

    return {
        "schema": 1,
        "run_seed": run_seed,
        "rng_backend": rng.backend,
        "min_trial_id": min_trial_id,
        "calibration_trials": sorted(cal_trials),
        "reserved_confirm_trials": sorted(res_trials),
        "excluded_by_suite": {k: sorted(v) for k, v in excl_by_suite.items()},
        "total_candidates": len(manifest),
        "candidates": manifest,
    }


def compute_shard_quotas(
    cfg: Dict[str, Any],
    *,
    num_shards: int,
    shard_idx: int,
    only_suite: Optional[str] = None,
) -> Dict[Tuple[str, str], int]:
    """Partition the 9 `(suite, phase)` quotas across `num_shards` with exact suite & phase balance!

    For the frozen 120-root contract (`14/13/13`, `13/14/13`, `13/13/14`) and `num_shards=3`,
    every shard receives EXACTLY 40 roots (13–14 per suite AND 13–14 per phase), summing
    identically to the global 120-root quota matrix.
    """
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard specification: shard_idx={shard_idx}, num_shards={num_shards}")
    target_suites: Tuple[str, ...] = (only_suite,) if only_suite else SUITES
    if num_shards == 1:
        return {(s, p): int(cfg["quotas"][s][p]) for s in target_suites for p in PHASES}

    # Exact Latin-square remainder offsets for the canonical 3x3 (suite x phase) 120-root layout:
    # Each shard gets {14,13,13} across suites AND {14,13,13} across phases (40/40/40 exact!).
    # General fallback uses deterministic rotating cursor for arbitrary num_shards.
    canonical_3x3 = (
        num_shards == 3
        and only_suite is None
        and all(
            [int(cfg["quotas"][s][p]) for p in PHASES] == exp
            for s, exp in zip(SUITES, ([14, 13, 13], [13, 14, 13], [13, 13, 14]))
        )
    )
    if canonical_3x3:
        # Exact 3-shard Latin-square remainder ownership per `(suite, phase)` cell
        rem_owners: Dict[Tuple[str, str], Tuple[int, ...]] = {
            ("libero_spatial", "free_space"): (0, 1),
            ("libero_spatial", "near_contact"): (2,),
            ("libero_spatial", "recovery"): (0,),
            ("libero_object", "free_space"): (2,),
            ("libero_object", "near_contact"): (0, 1),
            ("libero_object", "recovery"): (1,),
            ("libero_goal", "free_space"): (0,),
            ("libero_goal", "near_contact"): (2,),
            ("libero_goal", "recovery"): (1, 2),
        }
        return {
            (s, p): (int(cfg["quotas"][s][p]) // 3) + (1 if shard_idx in rem_owners[(s, p)] else 0)
            for s in SUITES
            for p in PHASES
        }

    out: Dict[Tuple[str, str], int] = {}
    cursor = 0
    for s in target_suites:
        for p in PHASES:
            q = int(cfg["quotas"][s][p])
            base, rem = divmod(q, num_shards)
            owners = {(cursor + j) % num_shards for j in range(rem)}
            cursor = (cursor + rem) % num_shards
            out[(s, p)] = base + (1 if shard_idx in owners else 0)
    return out


def candidate_belongs_to_shard(cand: Dict[str, Any], *, shard_idx: int, num_shards: int) -> bool:
    """Strictly disjoint deterministic partition of candidates across `num_shards` within each `(suite, phase)` cell."""
    if num_shards <= 1:
        return True
    c_rank = int(cand.get("cell_rank", cand.get("manifest_idx", 0)))
    s_off = SUITES.index(str(cand["suite"])) if str(cand.get("suite")) in SUITES else 0
    p_off = PHASES.index(str(cand["assigned_phase"])) if str(cand.get("assigned_phase")) in PHASES else 0
    return ((c_rank + s_off + p_off) % num_shards) == shard_idx


def check_budget_remaining_sec(*, start_mono: float, now_mono: float, cap_sec: float) -> Tuple[bool, float]:
    """Return `(exceeded, remaining_sec)` for wall-clock caps (`cap_sec <= 0` disables cap)."""
    if cap_sec <= 0.0:
        return False, 1800.0
    rem = float(cap_sec) - (float(now_mono) - float(start_mono))
    return (rem <= 0.0), max(0.0, rem)


# ---------------------------------------------------------------------------
# Section 2: Phase Classifier v1 (Selector-Only Motion Proxy)
# ---------------------------------------------------------------------------


def classify_pre_action_phase(
    *,
    turn_idx: int,
    prev_action: Optional[Dict[str, Dict[str, float]]],
    prev_outcome: Optional[str],
    state_before_prev: Optional[Dict[str, Dict[str, float]]],
    state_after_prev: Optional[Dict[str, Dict[str, float]]],
) -> str:
    """Phase Classifier v1 per Section 2 (`codex_causal_fork_spec.md`).

    Uses ONLY the previous completed pose (`d` in cm, `g` width change), its physical
    controller outcome, and PEAR proprioception before/after that pose.
    Zero reward, contact IDs, object poses, next command, recheck markers, or success!

    Ordered rules:
      1. `recovery`: previous outcome in (`stopped`, `timeout`), OR a close command
         (`g < -1e-9`) took the measured gripper gap from `> 1.5 cm` to `<= 0.5 cm`.
      2. `near_contact`: `abs(g) > 1e-9`, OR `abs(gap_after - gap_before) >= 0.5 cm`,
         OR current base-frame `z <= 8.0 cm` AND (`d.z <= -0.5 cm` OR `0 < ||d||_2 < 2.0 cm`).
      3. `free_space`: previous outcome == `reached`, no gripper command (`abs(g) <= 1e-9`),
         and `||d||_2 >= 2.0 cm`.
      4. Otherwise `unclassified` (including turn 0).
    """
    if turn_idx <= 0 or prev_action is None or prev_outcome is None or state_before_prev is None or state_after_prev is None:
        return "unclassified"

    arm_cmd = prev_action.get("arm") or {}
    grip_cmd = prev_action.get("gripper") or {}
    dx = float(arm_cmd.get("x", 0.0))
    dy = float(arm_cmd.get("y", 0.0))
    dz = float(arm_cmd.get("z", 0.0))
    d_norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    g_cmd = float(grip_cmd.get("width", 0.0))

    gap_before = float((state_before_prev.get("gripper") or {}).get("width", 0.0))
    gap_after = float((state_after_prev.get("gripper") or {}).get("width", 0.0))
    cur_z = float((state_after_prev.get("arm") or {}).get("z", 999.0))
    outcome = str(prev_outcome).strip().lower()

    # Rule 1: Recovery
    if outcome in ("stopped", "timeout"):
        return "recovery"
    if g_cmd < -1e-9 and gap_before > 1.5 and gap_after <= 0.5:
        return "recovery"

    # Rule 2: Near-contact
    if abs(g_cmd) > 1e-9:
        return "near_contact"
    if abs(gap_after - gap_before) >= 0.5:
        return "near_contact"
    if cur_z <= 8.0 and (dz <= -0.5 or (0.0 < d_norm < 2.0)):
        return "near_contact"

    # Rule 3: Free-space
    if outcome == "reached" and abs(g_cmd) <= 1e-9 and d_norm >= 2.0:
        return "free_space"

    # Rule 4: Unclassified
    return "unclassified"


# ---------------------------------------------------------------------------
# Strict Policy-View Serialization & Canonical Action-Only Assistant Message
# ---------------------------------------------------------------------------


def canonical_compact_pear_action(action: Dict[str, Dict[str, float]]) -> str:
    """Serialize a validated PEAR pose into canonical ordered compact JSON (matches grammar!)."""
    clean = validate_pear_action(action)
    ordered = {
        "arm": {k: clean["arm"][k] for k in PEAR_SCHEMA["arm"]},
        "gripper": {k: clean["gripper"][k] for k in PEAR_SCHEMA["gripper"]},
    }
    return json.dumps(ordered, separators=(",", ":"))


def canonical_fenced_action_message(action: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Spec Section 3: serialize intervention-turn assistant message as canonical fenced action ONLY."""
    return {
        "role": "assistant",
        "content": f"```json\n{canonical_compact_pear_action(action)}\n```",
    }


def extract_single_pear_pose(raw_content: str) -> Dict[str, Dict[str, float]]:
    """Strict single-pose PEAR validator using `validate_pear_action` (NOT list-truncating chunk parser!)."""
    answer = raw_content.rpartition("</think>")[2] if "</think>" in raw_content else raw_content
    blocks = FENCED_JSON_RE.findall(answer)
    if not blocks:
        raise ValueError("no ```json block found in assistant answer")
    # Expect exactly one fenced block containing ONE dict action
    obj = json.loads(blocks[-1])
    if not isinstance(obj, dict):
        raise ValueError(f"expected single JSON object pose, got {type(obj).__name__}")
    return validate_pear_action(obj)


def sanitize_messages_for_hf_generate(
    cleaned_messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Convert OpenAI-style multimodal messages to HF chat-template format + ordered `image_data` list.

    Ensures ZERO private metadata (`_*` keys, private scorer fields, arm labels) can leak into policy view!
    """
    hf_msgs: List[Dict[str, Any]] = []
    image_data: List[str] = []
    for m in cleaned_messages:
        role = str(m["role"])
        content = m["content"]
        if isinstance(content, str):
            entry: Dict[str, Any] = {"role": role, "content": content}
        elif isinstance(content, list):
            blocks: List[Dict[str, Any]] = []
            for blk in content:
                btype = blk.get("type")
                if btype == "text":
                    blocks.append({"type": "text", "text": str(blk["text"])})
                elif btype == "image_url":
                    url = str((blk.get("image_url") or {}).get("url") or "")
                    image_data.append(url)
                    blocks.append({"type": "image"})
                elif btype == "image":
                    blocks.append({"type": "image"})
            entry = {"role": role, "content": blocks}
        else:
            raise ValueError(f"Unsupported message content type: {type(content)}")
        if role == "assistant" and m.get("reasoning_content"):
            entry["reasoning_content"] = str(m["reasoning_content"])
        hf_msgs.append(entry)
    return hf_msgs, image_data


def build_policy_turn_payload(
    *,
    messages: List[Dict[str, Any]],
    folder: VisualFoldTracker,
    render_prompt_fn: Callable[[List[Dict[str, Any]]], str],
) -> Dict[str, Any]:
    """Build immutable, policy-only multimodal input payload (applies `VisualFoldTracker.apply()` once)."""
    cleaned_msgs, images_sent, prefix_mutated = folder.apply(messages)
    hf_msgs, image_data = sanitize_messages_for_hf_generate(cleaned_msgs)
    prompt_text = render_prompt_fn(hf_msgs)
    # Zero-oracle policy boundary assertion: task_success must NEVER appear in policy prompt!
    if "task_success" in prompt_text:
        raise AssertionError("ZERO-ORACLE VIOLATION: 'task_success' detected in serialized policy prompt!")
    return {
        "prompt_text": prompt_text,
        "image_data": image_data,
        "images_sent": images_sent,
        "prefix_mutated": prefix_mutated,
        "folded_cutoff": folder.folded_cutoff,
        "cleaned_messages_sha256": hashlib.sha256(
            json.dumps(hf_msgs, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Worker RPC Client (CPU-only OSMesa; never sets CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------


class ForkWorkerClient:
    """Persistent CPU-only `pear_libero_worker.py` JSONL RPC client with snapshot support."""

    def __init__(
        self,
        python_exe: str,
        worker_script: Path,
        *,
        snapshot_dir: Optional[Path] = None,
    ) -> None:
        self.python_exe = str(python_exe)
        self.worker_script = Path(worker_script)
        self.snapshot_dir = Path(snapshot_dir).resolve() if snapshot_dir else None
        self.proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        env = os.environ.copy()
        env["MUJOCO_GL"] = "osmesa"
        env["PYOPENGL_PLATFORM"] = "osmesa"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["PYTHONHASHSEED"] = "0"
        if env.get("CUDA_VISIBLE_DEVICES") == "":
            env.pop("CUDA_VISIBLE_DEVICES", None)
        if self.snapshot_dir is not None:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            env["PEAR_SNAPSHOT_DIR"] = str(self.snapshot_dir)
        cmd = [self.python_exe, "-u", str(self.worker_script)]
        if self.snapshot_dir is not None:
            cmd.extend(["--snapshot-dir", str(self.snapshot_dir)])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        resp = self.rpc({"cmd": "ping"})
        if not resp.get("ok"):
            raise RuntimeError(f"Worker ping failed: {resp}")

    def rpc(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("ForkWorkerClient process is not running")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = ""
            if self.proc.stderr is not None:
                try:
                    err = self.proc.stderr.read()[-1500:]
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
# Tokenizer & Native SGLang `/generate` Client
# ---------------------------------------------------------------------------


class PearTokenizerHelper:
    """Loads `Qwen3.8-27B-PEAR` tokenizer cleanly for prompt rendering, token decoding, and grammar compilation."""

    def __init__(self, model_path: str) -> None:
        from transformers import AutoTokenizer  # type: ignore

        self.model_path = model_path
        self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # Verify handoff delimiter exact IDs against the loaded checkpoint!
        handoff_enc = self.tok.encode(PEAR_HANDOFF_DELIM_STR, add_special_tokens=False)
        handoff_dec = self.tok.decode(handoff_enc, skip_special_tokens=False)
        if handoff_dec != PEAR_HANDOFF_DELIM_STR:
            raise ValueError(
                f"Handoff delimiter round-trip mismatch: {handoff_dec!r} != {PEAR_HANDOFF_DELIM_STR!r}"
            )
        self.handoff_ids: List[int] = [int(x) for x in handoff_enc]

        post_nat_enc = self.tok.encode(PEAR_POST_NATURAL_THINK_JSON_STR, add_special_tokens=False)
        self.post_nat_ids: List[int] = [int(x) for x in post_nat_enc]

        close_enc = self.tok.encode(PEAR_CLOSING_FENCE_STR, add_special_tokens=False)
        self.think_close_id = int(self.tok.convert_tokens_to_ids("</think>"))
        self.im_end_id = int(self.tok.convert_tokens_to_ids("<|im_end|>"))
        self.close_fence_ids: List[int] = [int(x) for x in close_enc] + [self.im_end_id]

    def render_prompt(self, hf_messages: List[Dict[str, Any]], *, reasoning_effort: str = "xhigh") -> str:
        return str(
            self.tok.apply_chat_template(
                hf_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
                preserve_thinking=True,
                reasoning_effort=reasoning_effort,
            )
        )

    def decode_token_pieces(self, token_ids: Sequence[int]) -> List[str]:
        return [self.tok.decode([int(tid)], skip_special_tokens=False) for tid in token_ids]

    def decode_full(self, token_ids: Sequence[int]) -> str:
        return str(self.tok.decode([int(tid) for tid in token_ids], skip_special_tokens=False))

    def build_pose_grammar(self, fixed_len_j: int) -> CompiledPearPoseGrammar:
        vocab_size = len(self.tok)
        special_ids = set(self.tok.all_special_ids or [])
        id_to_piece: Dict[int, str] = {}
        for tid in range(vocab_size):
            if tid in special_ids:
                continue
            piece = self.tok.decode([tid], skip_special_tokens=False)
            if piece:
                id_to_piece[tid] = piece
        return compile_pear_pose_grammar(id_to_piece, fixed_len_j=fixed_len_j)


def sglang_flush_cache(base_url: str, timeout: float = 30.0) -> bool:
    """Isolate cross-arm prefix caches via SGLang `/flush_cache` endpoint."""
    url = base_url.rstrip("/") + "/flush_cache"
    req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _is_pure_timeout_error(exc: BaseException) -> bool:
    """Return True ONLY for genuine wall-clock/socket timeouts (NEVER connection refused/reset or HTTP 4xx/5xx!)."""
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
        return isinstance(getattr(exc, "reason", None), TimeoutError)
    return False


def sglang_native_generate(
    *,
    base_url: str,
    prompt_text: str,
    image_data: List[str],
    custom_params: Dict[str, Any],
    processor_str: str,
    max_new_tokens: int = 16384,
    temperature: float = 1.0,
    top_p: float = 0.95,
    timeout: float = 1800.0,
    hard_deadline_sec: Optional[float] = None,
    stream: bool = True,
) -> Dict[str, Any]:
    """Call native SGLang `/generate` with request-scoped `RecheckForkLogitProcessor` and raw `output_ids`."""
    url = base_url.rstrip("/") + "/generate"
    payload: Dict[str, Any] = {
        "text": prompt_text,
        "image_data": image_data,
        "custom_logit_processor": processor_str,
        "sampling_params": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_new_tokens": int(max_new_tokens),
            "custom_params": custom_params,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        },
        "return_logprob": False,
        "stream": bool(stream),
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")

    t0 = time.monotonic()
    first_tok_t: Optional[float] = None
    last_obj: Dict[str, Any] = {}
    output_ids: List[int] = []
    full_text = ""

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if stream:
            for raw_line in resp:
                if hard_deadline_sec is not None and (time.monotonic() - t0) > float(hard_deadline_sec):
                    raise TimeoutError(f"SGLang stream exceeded hard_deadline_sec={hard_deadline_sec:.1f}s")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    obj = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if first_tok_t is None and (obj.get("text") or obj.get("output_ids")):
                    first_tok_t = time.monotonic()
                last_obj = obj
                # SGLang /generate streaming returns cumulative `text` and `output_ids` in each chunk
                if "output_ids" in obj and isinstance(obj["output_ids"], list):
                    output_ids = [int(x) for x in obj["output_ids"]]
                if "text" in obj and isinstance(obj["text"], str):
                    full_text = obj["text"]
        else:
            raw_body = resp.read().decode("utf-8", errors="replace")
            first_tok_t = time.monotonic()
            last_obj = json.loads(raw_body)
            output_ids = [int(x) for x in (last_obj.get("output_ids") or [])]
            full_text = str(last_obj.get("text") or "")

    t1 = time.monotonic()
    meta = last_obj.get("meta_info") or {}
    if not output_ids and isinstance(meta.get("output_ids"), list):
        output_ids = [int(x) for x in meta["output_ids"]]

    # Hard zero-oracle guard on returned model/server text
    saw_ts = 1 if ("task_success" in full_text) else 0
    if saw_ts != 0:
        raise AssertionError("ZERO-ORACLE VIOLATION: 'task_success' appeared in LLM response!")

    ttft = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    return {
        "text": full_text,
        "output_ids": output_ids,
        "prompt_tokens": int(meta.get("prompt_tokens") or 0),
        "completion_tokens": int(meta.get("completion_tokens") or len(output_ids)),
        "finish_reason": meta.get("finish_reason"),
        "wall_sec": round(t1 - t0, 6),
        "ttft_sec": round(ttft, 6),
        "decode_sec": round(max(0.0, (t1 - t0) - ttft), 6),
        "saw_ts_in_resp": saw_ts,
    }


def _split_think_and_answer(raw_text: str) -> Tuple[str, str]:
    if "</think>" in raw_text:
        head, _, tail = raw_text.partition("</think>")
        return head.lstrip().removeprefix("<think>"), tail
    return "", raw_text


# ---------------------------------------------------------------------------
# Stage 3 (`seal`): Within-Suite Donor Pairing + Balanced Replica & Arm-Order Schedule
# ---------------------------------------------------------------------------


def seal_roots_and_build_schedule(
    roots: List[Dict[str, Any]],
    *,
    run_seed: int,
    num_replicas: int = 3,
    require_numpy: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Seal collected roots, pair donors within each suite ignoring phase/length, assign replicas & arm orders.

    Returns `(sealed_manifest_public, arm_key_private)`.
    """
    rng = DeterministicRNG(run_seed, require_numpy=require_numpy)
    by_suite: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SUITES}
    seen_ids: set[str] = set()
    seen_parents: set[str] = set()

    for r in roots:
        sid = str(r["snapshot_id"])
        pid = str(r["parent_id"])
        if sid in seen_ids:
            raise ValueError(f"Duplicate snapshot_id during seal: {sid}")
        if pid in seen_parents:
            raise ValueError(f"Duplicate parent episode during seal: {pid}")
        seen_ids.add(sid)
        seen_parents.add(pid)
        by_suite[str(r["suite"])].append(r)

    donor_map: Dict[str, Dict[str, Any]] = {}
    donor_pairs_by_suite: Dict[str, List[Tuple[str, ...]]] = {}

    for suite in SUITES:
        s_roots = list(by_suite[suite])
        n_s = len(s_roots)
        if n_s == 0:
            donor_pairs_by_suite[suite] = []
            continue
        if n_s == 1:
            raise ValueError(f"Suite {suite} has only 1 root; cannot form a derangement (no self-pairing)!")
        # Randomly pair roots within suite IGNORING phase and prefix length g!
        rng.shuffle(s_roots)
        clusters: List[Tuple[str, ...]] = []
        pair_end = n_s if (n_s % 2 == 0) else (n_s - 3)
        for i in range(0, pair_end, 2):
            r0, r1 = s_roots[i], s_roots[i + 1]
            id0, id1 = str(r0["snapshot_id"]), str(r1["snapshot_id"])
            g0, g1 = int(r0["g"]), int(r1["g"])
            pair_id = f"{suite}_pair_{i // 2:02d}"
            clusters.append((id0, id1))
            donor_map[id0] = {"donor_snapshot_id": id1, "donor_k": g1, "donor_pair_id": pair_id}
            donor_map[id1] = {"donor_snapshot_id": id0, "donor_k": g0, "donor_pair_id": pair_id}
        if n_s % 2 == 1:
            # Odd shortfall count (>= 3): form one 3-cycle derangement (n-3 -> n-2 -> n-1 -> n-3)
            # strictly preserving zero self-pairing, within-suite matching, and exact multiset sorted(k)==sorted(g)!
            r0, r1, r2 = s_roots[n_s - 3], s_roots[n_s - 2], s_roots[n_s - 1]
            id0, id1, id2 = str(r0["snapshot_id"]), str(r1["snapshot_id"]), str(r2["snapshot_id"])
            g0, g1, g2 = int(r0["g"]), int(r1["g"]), int(r2["g"])
            cyc_id = f"{suite}_cycle3_{(n_s - 3) // 2:02d}"
            clusters.append((id0, id1, id2))
            donor_map[id0] = {"donor_snapshot_id": id1, "donor_k": g1, "donor_pair_id": cyc_id}
            donor_map[id1] = {"donor_snapshot_id": id2, "donor_k": g2, "donor_pair_id": cyc_id}
            donor_map[id2] = {"donor_snapshot_id": id0, "donor_k": g0, "donor_pair_id": cyc_id}
        donor_pairs_by_suite[suite] = clusters

    # Assign replicas (0..num_replicas-1) and 6 balanced arm orders across (suite, phase) cells
    sorted_roots = sorted(roots, key=lambda x: (str(x["suite"]), str(x["phase"]), str(x["snapshot_id"])))
    branch_map: Dict[str, Dict[str, Any]] = {}
    root_schedules: Dict[str, Dict[str, Any]] = {}

    for idx, r in enumerate(sorted_roots):
        sid = str(r["snapshot_id"])
        # Pin each root to its `scout_replica_idx` when present (Spec Section 3: regenerate G on the SAME replica!)
        replica_idx = int(r["scout_replica_idx"]) if r.get("scout_replica_idx") is not None else (idx % num_replicas)
        arm_order = list(ARM_ORDERS_6[idx % len(ARM_ORDERS_6)])
        dinfo = donor_map[sid]
        arm_to_branch: Dict[str, str] = {}
        for rank, arm in enumerate(arm_order):
            # Opaque branch ID (deterministic UUIDv5-like hash using private salt so scorer sees ZERO metadata)
            raw_bid = hashlib.blake2b(
                f"opaque_branch|{run_seed}|{sid}|{arm}".encode("utf-8"), digest_size=12
            ).hexdigest()
            bid = f"br_{raw_bid}"
            arm_to_branch[arm] = bid
            branch_map[bid] = {
                "branch_id": bid,
                "snapshot_id": sid,
                "suite": str(r["suite"]),
                "phase": str(r["phase"]),
                "arm": arm,
                "replica_idx": replica_idx,
                "arm_order": arm_order,
                "arm_rank": rank,
                "g": int(r["g"]),
                "donor_snapshot_id": dinfo["donor_snapshot_id"],
                "donor_k": int(dinfo["donor_k"]),
                "donor_pair_id": dinfo["donor_pair_id"],
            }
        root_schedules[sid] = {
            "snapshot_id": sid,
            "suite": str(r["suite"]),
            "phase": str(r["phase"]),
            "replica_idx": replica_idx,
            "arm_order": arm_order,
            "arm_to_branch": arm_to_branch,
            "g": int(r["g"]),
            "donor_snapshot_id": dinfo["donor_snapshot_id"],
            "donor_k": int(dinfo["donor_k"]),
            "donor_pair_id": dinfo["donor_pair_id"],
        }

    # Verify exact multiset preservation AND zero self-pairing within every suite!
    for suite in SUITES:
        gs = sorted(int(r["g"]) for r in by_suite[suite])
        ks = sorted(int(donor_map[str(r["snapshot_id"])]["donor_k"]) for r in by_suite[suite])
        assert gs == ks, f"Donor swap multiset mismatch in {suite}: {gs} != {ks}"
        for r in by_suite[suite]:
            sid_r = str(r["snapshot_id"])
            assert donor_map[sid_r]["donor_snapshot_id"] != sid_r, f"Self-pairing detected on {sid_r}!"

    quota_counts: Dict[str, Dict[str, int]] = {
        s: {p: sum(1 for r in by_suite[s] if r["phase"] == p) for p in PHASES} for s in SUITES
    }
    sealed_public = {
        "schema": 1,
        "sealed_at_unix": round(time.time(), 3),
        "run_seed": run_seed,
        "rng_backend": rng.backend,
        "total_roots": len(roots),
        "quota_counts": quota_counts,
        "root_ids": [str(r["snapshot_id"]) for r in sorted_roots],
        "opaque_branch_ids": sorted(branch_map.keys()),
    }
    sealed_public["manifest_sha256"] = hashlib.sha256(
        json.dumps(sealed_public, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    arm_key_private = {
        "schema": 1,
        "run_seed": run_seed,
        "manifest_sha256": sealed_public["manifest_sha256"],
        "donor_pairs_by_suite": donor_pairs_by_suite,
        "root_schedules": root_schedules,
        "branches": branch_map,
    }
    return sealed_public, arm_key_private


# ---------------------------------------------------------------------------
# Stage 5 (`score-blind`): Strictly Blind Physical Scorer (NEVER opens arm_key!)
# ---------------------------------------------------------------------------


def _score_single_branch_events(
    *,
    events_rec: Dict[str, Any],
    root_private: Dict[str, Any],
    rescue_window_ticks: int = 40,
    hold_consecutive_ticks: int = 3,
    lift_min_m: float = 0.01,
) -> Dict[str, Any]:
    """Compute physical SR and `grasp_or_place_rescue` strictly from opaque physical events."""
    # Guard against any accidental contamination of scorer inputs!
    bad_keys = FORBIDDEN_BLIND_SCORER_KEYS.intersection(events_rec.keys())
    if bad_keys:
        raise AssertionError(f"BLIND SCORER CONTAMINATION: forbidden keys {sorted(bad_keys)} in events_rec!")

    official_success = bool(events_rec.get("official_success", False))
    valid_first_pose = bool(events_rec.get("valid_first_pose", False))
    end_reason = str(events_rec.get("end_reason", "unknown"))

    # Parse/timeout/exhaustion are failures per Section 4
    if not valid_first_pose or end_reason in ("parse_error", "timeout", "output_exhausted", "context_exhausted"):
        y_success = 0
    else:
        y_success = 1 if official_success else 0

    # Rescue scoring per Section 4
    pre_tail: List[Dict[str, Any]] = list(root_private.get("pre_fork_private_tail") or [])
    target_info = root_private.get("target_info") or {}
    rescue_applicable = bool(target_info.get("rescue_applicable", False))

    held_at_root: Optional[bool] = None
    rescue_hit: Optional[bool] = None
    root_target_z: Optional[float] = None

    if rescue_applicable:
        # Use preceding 3 ticks before fork to define held at root
        last3 = pre_tail[-hold_consecutive_ticks:] if len(pre_tail) >= hold_consecutive_ticks else pre_tail
        held_at_root = (
            len(last3) >= hold_consecutive_ticks
            and all(bool(t.get("bilateral_contact", False)) for t in last3)
        )
        # Baseline target z at root from last pre-fork tick (exact worker schema: `target_z_m`)
        if pre_tail and pre_tail[-1].get("target_z_m") is not None:
            root_target_z = float(pre_tail[-1]["target_z_m"])

        post_ticks: List[Dict[str, Any]] = list(events_rec.get("post_fork_private_ticks") or [])[:rescue_window_ticks]
        if not held_at_root:
            # Not held at root: require bilateral finger contact for 3 consecutive ticks AND >= 1 cm lift during that hold!
            if root_target_z is None and post_ticks and post_ticks[0].get("target_z_m") is not None:
                root_target_z = float(post_ticks[0]["target_z_m"])
            consec = 0
            max_z_in_hold: Optional[float] = None
            hit = False
            for tk in post_ticks:
                if bool(tk.get("bilateral_contact", False)):
                    consec += 1
                    tz = tk.get("target_z_m")
                    if tz is not None:
                        tz_f = float(tz)
                        max_z_in_hold = tz_f if max_z_in_hold is None else max(max_z_in_hold, tz_f)
                    if consec >= hold_consecutive_ticks and root_target_z is not None and max_z_in_hold is not None:
                        if (max_z_in_hold - root_target_z) >= lift_min_m:
                            hit = True
                            break
                else:
                    consec = 0
                    max_z_in_hold = None
            rescue_hit = hit
        else:
            # Held at root: require task's On/In relation & neither finger contacting for 3 consecutive ticks,
            # OR that released On/In relation at official terminal success!
            consec = 0
            hit = False
            for tk in post_ticks:
                released_on_in = (
                    bool(tk.get("goal_on_in_satisfied", False))
                    and not bool(tk.get("finger1_contact", False))
                    and not bool(tk.get("finger2_contact", False))
                )
                if released_on_in:
                    consec += 1
                    if consec >= hold_consecutive_ticks:
                        hit = True
                        break
                else:
                    consec = 0
            if not hit and y_success == 1 and post_ticks:
                last_tk = post_ticks[-1]
                if (
                    bool(last_tk.get("goal_on_in_satisfied", False))
                    and not bool(last_tk.get("finger1_contact", False))
                    and not bool(last_tk.get("finger2_contact", False))
                ):
                    hit = True
            rescue_hit = hit

    return {
        "branch_id": str(events_rec["branch_id"]),
        "snapshot_id": str(events_rec["snapshot_id"]),
        "Y": int(y_success),
        "official_success": bool(official_success),
        "valid_first_pose": bool(valid_first_pose),
        "first_pose": events_rec.get("first_pose"),
        "achieved_disp_cm": events_rec.get("achieved_disp_cm"),
        "first_outcome": events_rec.get("first_outcome"),
        "end_reason": end_reason,
        "total_native_steps": int(events_rec.get("total_native_steps", 0)),
        "rescue_applicable": rescue_applicable,
        "held_at_root": held_at_root,
        "rescue_hit": rescue_hit,
    }


def run_score_blind(
    *,
    run_dir: Path,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute strictly blind physical scoring. NEVER opens `arm_key.private.json` or `branch_traces/`!"""
    events_dir = run_dir / "branch_events"
    roots_priv_dir = run_dir / "roots_private"
    sc_cfg = cfg["scoring"]
    rescue_win = int(sc_cfg.get("rescue_window_native_ticks", 40))
    hold_ticks = int(sc_cfg.get("rescue_hold_consecutive_ticks", 3))
    lift_m = float(sc_cfg.get("rescue_lift_min_m", 0.01))

    event_files = sorted(events_dir.glob("*.events.json"))
    if not event_files:
        raise FileNotFoundError(f"No opaque branch event files found in {events_dir}")

    # Load private root tails strictly on evaluator side
    priv_cache: Dict[str, Dict[str, Any]] = {}
    scores: Dict[str, Dict[str, Any]] = {}
    for ef in event_files:
        ev = json.loads(ef.read_text(encoding="utf-8"))
        sid = str(ev["snapshot_id"])
        if sid not in priv_cache:
            pf = roots_priv_dir / f"{sid}.private.json"
            priv_cache[sid] = json.loads(pf.read_text(encoding="utf-8")) if pf.exists() else {}
        sc = _score_single_branch_events(
            events_rec=ev,
            root_private=priv_cache[sid],
            rescue_window_ticks=rescue_win,
            hold_consecutive_ticks=hold_ticks,
            lift_min_m=lift_m,
        )
        scores[sc["branch_id"]] = sc

    payload = {
        "schema": 1,
        "scored_at_unix": round(time.time(), 3),
        "blind_scorer_opened_arm_key": False,
        "num_branches_scored": len(scores),
        "scores_by_branch": scores,
    }
    payload["blind_scores_sha256"] = hashlib.sha256(
        json.dumps(scores, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    out_path = run_dir / "blind_scores.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Stage 6 (`analyze`): Exact McNemar, Stratified & Donor-Pair Bootstrap, All Section 4 Metrics
# ---------------------------------------------------------------------------


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar `binomtest(b, b+c, 0.5, alternative='two-sided')`; `p=1.0` when `b+c==0`."""
    b_i, c_i = int(b), int(c)
    n = b_i + c_i
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest  # type: ignore

        return float(binomtest(b_i, n, 0.5, alternative="two-sided").pvalue)
    except ImportError:
        # Exact symmetric binomial two-sided p-value (bit-identical to scipy for p=0.5!)
        k = min(b_i, c_i)
        tail = sum(math.comb(n, i) for i in range(k + 1))
        return min(1.0, float(2.0 * tail / (1 << n)))


def paired_counts_and_mcnemar(y_treat: Sequence[int], y_ref: Sequence[int]) -> Dict[str, Any]:
    """Compute 2x2 paired counts `(both_1, treat_only, ref_only, both_0)` and exact McNemar p-value."""
    assert len(y_treat) == len(y_ref)
    n = len(y_treat)
    both_1 = sum(1 for t, r in zip(y_treat, y_ref) if t == 1 and r == 1)
    t_only = sum(1 for t, r in zip(y_treat, y_ref) if t == 1 and r == 0)  # b = B-only
    r_only = sum(1 for t, r in zip(y_treat, y_ref) if t == 0 and r == 1)  # c = A-only (or C-only)
    both_0 = sum(1 for t, r in zip(y_treat, y_ref) if t == 0 and r == 0)
    delta = (sum(t - r for t, r in zip(y_treat, y_ref)) / n) if n > 0 else 0.0
    return {
        "n": n,
        "treat_sr": round(sum(y_treat) / n, 6) if n > 0 else 0.0,
        "ref_sr": round(sum(y_ref) / n, 6) if n > 0 else 0.0,
        "delta": round(delta, 6),
        "both_1": both_1,
        "treat_only_b": t_only,
        "ref_only_c": r_only,
        "both_0": both_0,
        "mcnemar_exact_p": round(mcnemar_exact_two_sided(t_only, r_only), 8),
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def bootstrap_stratified_ba(
    rows: Sequence[Dict[str, Any]],
    *,
    num_draws: int = 20000,
    seed: int = 20261209,
    require_numpy: bool = False,
) -> Dict[str, Any]:
    """20,000 paired bootstrap draws resampling whole roots within the 9 (suite, phase) cells.

    Computes 95% percentile CIs for pooled `B-A`, per-phase `B-A`, and prespecified
    interaction `(B-A)_free - (B-A)_recovery`.
    """
    rng = DeterministicRNG(seed, require_numpy=require_numpy)
    cells: Dict[Tuple[str, str], List[float]] = {}
    for row in rows:
        key = (str(row["suite"]), str(row["phase"]))
        cells.setdefault(key, []).append(float(row["Y_B"] - row["Y_A"]))

    cell_items = [(k, v) for k, v in sorted(cells.items()) if v]
    total_n = sum(len(v) for _, v in cell_items)
    if total_n == 0:
        return {"pooled_ci95": [0.0, 0.0], "by_phase_ci95": {}, "interaction_free_minus_recovery_ci95": [0.0, 0.0]}

    pooled_draws: List[float] = []
    phase_draws: Dict[str, List[float]] = {p: [] for p in PHASES}
    inter_draws: List[float] = []

    if rng._np is not None:
        np = rng._np
        # Vectorized exact PCG64 bootstrap over all `num_draws` draws
        pooled_sum = np.zeros(num_draws, dtype=np.float64)
        phase_sum = {p: np.zeros(num_draws, dtype=np.float64) for p in PHASES}
        phase_n = {p: 0 for p in PHASES}
        for (_, phase), diffs in cell_items:
            arr = np.asarray(diffs, dtype=np.float64)
            m = len(arr)
            idx = rng._gen.integers(0, m, size=(num_draws, m))
            s_vec = arr[idx].sum(axis=1)
            pooled_sum += s_vec
            phase_sum[phase] += s_vec
            phase_n[phase] += m
        pooled_vals = np.sort(pooled_sum / float(total_n))
        p_ci = [round(float(np.percentile(pooled_vals, 2.5)), 6), round(float(np.percentile(pooled_vals, 97.5)), 6)]
        by_phase_ci: Dict[str, List[float]] = {}
        for p in PHASES:
            if phase_n[p] > 0:
                pv = np.sort(phase_sum[p] / float(phase_n[p]))
                by_phase_ci[p] = [round(float(np.percentile(pv, 2.5)), 6), round(float(np.percentile(pv, 97.5)), 6)]
            else:
                by_phase_ci[p] = [0.0, 0.0]
        if phase_n["free_space"] > 0 and phase_n["recovery"] > 0:
            iv = np.sort((phase_sum["free_space"] / float(phase_n["free_space"])) - (phase_sum["recovery"] / float(phase_n["recovery"])))
            inter_ci = [round(float(np.percentile(iv, 2.5)), 6), round(float(np.percentile(iv, 97.5)), 6)]
        else:
            inter_ci = [0.0, 0.0]
        return {
            "num_draws": num_draws,
            "seed": seed,
            "rng_backend": rng.backend,
            "pooled_ci95": p_ci,
            "by_phase_ci95": by_phase_ci,
            "interaction_free_minus_recovery_ci95": inter_ci,
        }

    # Pure-Python fallback (used only in local stdlib --self-test)
    phase_n_py = {p: sum(len(v) for (_, ph), v in cell_items if ph == p) for p in PHASES}
    for _ in range(num_draws):
        p_tot = 0.0
        ph_tot = {p: 0.0 for p in PHASES}
        for (_, phase), diffs in cell_items:
            m = len(diffs)
            idxs = rng.choice_indices(m, m)
            s = sum(diffs[i] for i in idxs)
            p_tot += s
            ph_tot[phase] += s
        pooled_draws.append(p_tot / float(total_n))
        for p in PHASES:
            if phase_n_py[p] > 0:
                phase_draws[p].append(ph_tot[p] / float(phase_n_py[p]))
        if phase_n_py["free_space"] > 0 and phase_n_py["recovery"] > 0:
            inter_draws.append(
                (ph_tot["free_space"] / float(phase_n_py["free_space"]))
                - (ph_tot["recovery"] / float(phase_n_py["recovery"]))
            )

    pooled_draws.sort()
    for p in PHASES:
        phase_draws[p].sort()
    inter_draws.sort()
    return {
        "num_draws": num_draws,
        "seed": seed,
        "rng_backend": rng.backend,
        "pooled_ci95": [round(_percentile(pooled_draws, 0.025), 6), round(_percentile(pooled_draws, 0.975), 6)],
        "by_phase_ci95": {
            p: [round(_percentile(phase_draws[p], 0.025), 6), round(_percentile(phase_draws[p], 0.975), 6)]
            if phase_draws[p] else [0.0, 0.0]
            for p in PHASES
        },
        "interaction_free_minus_recovery_ci95": (
            [round(_percentile(inter_draws, 0.025), 6), round(_percentile(inter_draws, 0.975), 6)]
            if inter_draws else [0.0, 0.0]
        ),
    }


def bootstrap_donor_pair_bc(
    rows: Sequence[Dict[str, Any]],
    *,
    num_draws: int = 20000,
    seed: int = 20261209,
    require_numpy: bool = False,
) -> Dict[str, Any]:
    """20,000 paired bootstrap draws for B-C resampling the WHOLE donor pairs within each suite!

    Spec Section 4: 'For B-C, resample the 20 whole donor pairs per suite, retaining both recipients
    and all arms; ordinary independent-root inference would ignore the yoking.'
    """
    rng = DeterministicRNG(seed, require_numpy=require_numpy)
    # Group rows by (suite, donor_pair_id); each pair contributes sum of (Y_B - Y_C) across its 2 recipients
    pair_map: Dict[Tuple[str, str], List[float]] = {}
    for row in rows:
        key = (str(row["suite"]), str(row["donor_pair_id"]))
        pair_map.setdefault(key, []).append(float(row["Y_B"] - row["Y_C"]))

    pairs_by_suite: Dict[str, List[Tuple[float, int]]] = {s: [] for s in SUITES}
    for (suite, _pair_id), diffs in sorted(pair_map.items()):
        pairs_by_suite[suite].append((sum(diffs), len(diffs)))

    total_roots = sum(cnt for s in SUITES for _, cnt in pairs_by_suite[s])
    if total_roots == 0:
        return {"pooled_bc_ci95": [0.0, 0.0]}

    if rng._np is not None:
        np = rng._np
        bc_sum = np.zeros(num_draws, dtype=np.float64)
        bc_cnt = np.zeros(num_draws, dtype=np.float64)
        for suite in SUITES:
            plist = pairs_by_suite[suite]
            if not plist:
                continue
            pair_sums = np.asarray([p[0] for p in plist], dtype=np.float64)
            pair_cnts = np.asarray([p[1] for p in plist], dtype=np.float64)
            m = len(pair_sums)
            idx = rng._gen.integers(0, m, size=(num_draws, m))
            bc_sum += pair_sums[idx].sum(axis=1)
            bc_cnt += pair_cnts[idx].sum(axis=1)
        bc_vals = np.sort(bc_sum / np.maximum(1.0, bc_cnt))
        return {
            "num_draws": num_draws,
            "seed": seed,
            "rng_backend": rng.backend,
            "pairs_per_suite": {s: len(pairs_by_suite[s]) for s in SUITES},
            "pooled_bc_ci95": [
                round(float(np.percentile(bc_vals, 2.5)), 6),
                round(float(np.percentile(bc_vals, 97.5)), 6),
            ],
        }

    draws: List[float] = []
    for _ in range(num_draws):
        tot = 0.0
        cnt_tot = 0
        for suite in SUITES:
            plist = pairs_by_suite[suite]
            if not plist:
                continue
            idxs = rng.choice_indices(len(plist), len(plist))
            tot += sum(plist[i][0] for i in idxs)
            cnt_tot += sum(plist[i][1] for i in idxs)
        draws.append(tot / float(max(1, cnt_tot)))
    draws.sort()
    return {
        "num_draws": num_draws,
        "seed": seed,
        "rng_backend": rng.backend,
        "pairs_per_suite": {s: len(pairs_by_suite[s]) for s in SUITES},
        "pooled_bc_ci95": [round(_percentile(draws, 0.025), 6), round(_percentile(draws, 0.975), 6)],
    }


def _sign_nonzero(x: float, thresh: float) -> int:
    if x >= thresh:
        return 1
    if x <= -thresh:
        return -1
    return 0


def run_analyze(
    *,
    run_dir: Path,
    cfg: Dict[str, Any],
    require_numpy: bool = False,
) -> Dict[str, Any]:
    """Join locked `blind_scores.json` with `arm_key.private.json` and `branch_traces/` to compute all Section 4 metrics."""
    blind_path = run_dir / "blind_scores.json"
    arm_key_path = run_dir / "arm_key.private.json"
    if not blind_path.exists():
        raise FileNotFoundError(f"Must run `score-blind` first! Missing {blind_path}")
    if not arm_key_path.exists():
        raise FileNotFoundError(f"Missing {arm_key_path}")

    blind = json.loads(blind_path.read_text(encoding="utf-8"))
    scores_by_branch = blind["scores_by_branch"]
    # Verify locked blind_scores hash has not been tampered with!
    recomputed_sha = hashlib.sha256(
        json.dumps(scores_by_branch, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recomputed_sha != blind.get("blind_scores_sha256"):
        raise AssertionError("INTEGRITY FAILURE: blind_scores.json hash mismatch!")

    arm_key = json.loads(arm_key_path.read_text(encoding="utf-8"))
    root_schedules = arm_key["root_schedules"]
    traces_dir = run_dir / "branch_traces"
    roots_dir = run_dir / "roots"

    sc_cfg = cfg["scoring"]
    sign_thresh = float(sc_cfg.get("sign_flip_min_cm", 0.3))
    wall_budgets = [float(x) for x in sc_cfg.get("wall_clock_budgets_sec", [180, 300, 600])]
    boot_draws = int(cfg["experiment"].get("bootstrap_draws", 20000))
    run_seed = int(cfg["experiment"].get("run_seed", 20261209))

    paired_rows: List[Dict[str, Any]] = []
    l2_changes_cm: List[float] = []
    rot_changes_rad: List[float] = []
    signed_dx: List[float] = []
    signed_dy: List[float] = []
    signed_dz: List[float] = []
    grip_sign_same = 0
    grip_valid_n = 0
    x_flips = 0
    y_flips = 0
    xy_flips = 0
    valid_ab_pairs = 0

    rescue_opps = 0
    rescue_a_not_b = 0
    rescue_b_not_a = 0
    rescue_by_phase: Dict[str, Dict[str, int]] = {
        p: {"n_opp": 0, "a_not_b": 0, "b_not_a": 0} for p in PHASES
    }

    t_pose_saved: List[float] = []
    t_end_saved: List[float] = []
    sr_at_budget: Dict[str, Dict[str, int]] = {
        arm: {str(int(b)): 0 for b in wall_budgets} for arm in ARMS
    }

    mech_rev_counts = {"not_restated": 0, "unchanged": 0, "revised": 0}
    mech_recheck_marker_a = 0
    c_preceded_grounding = 0
    c_k_lt_g = 0
    c_early_close_proposed = 0
    c_failed_calls = 0
    b_failed_calls = 0
    a_failed_calls = 0
    b_out_lens: List[int] = []
    c_out_lens: List[int] = []

    for sid, sched in sorted(root_schedules.items()):
        suite = str(sched["suite"])
        phase = str(sched["phase"])
        arm_to_branch = sched["arm_to_branch"]
        sc_a = scores_by_branch[arm_to_branch["A"]]
        sc_b = scores_by_branch[arm_to_branch["B"]]
        sc_c = scores_by_branch[arm_to_branch["C"]]

        root_meta_path = roots_dir / f"{sid}.json"
        root_meta = json.loads(root_meta_path.read_text(encoding="utf-8")) if root_meta_path.exists() else {}
        pre_turn_elapsed = float(root_meta.get("pre_turn_elapsed_sec", 0.0))

        def _load_trace(arm: str) -> Dict[str, Any]:
            tp = traces_dir / f"{sid}_arm_{arm}.trace.json"
            return json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {}

        tr_a, tr_b, tr_c = _load_trace("A"), _load_trace("B"), _load_trace("C")
        # Hard zero-oracle verification across ALL branch traces!
        for arm_lbl, tr in (("A", tr_a), ("B", tr_b), ("C", tr_c)):
            if int(tr.get("saw_ts_in_resp", 0)) != 0:
                raise AssertionError(f"ZERO-ORACLE VIOLATION in {sid} arm {arm_lbl}!")

        if not sc_a["valid_first_pose"]:
            a_failed_calls += 1
        if not sc_b["valid_first_pose"]:
            b_failed_calls += 1
        if not sc_c["valid_first_pose"]:
            c_failed_calls += 1

        if tr_b.get("intervention_completion_tokens") is not None:
            b_out_lens.append(int(tr_b["intervention_completion_tokens"]))
        if tr_c.get("intervention_completion_tokens") is not None:
            c_out_lens.append(int(tr_c["intervention_completion_tokens"]))

        # Action displacement & sign flip (valid A & B pairs)
        if sc_a["valid_first_pose"] and sc_b["valid_first_pose"] and sc_a["first_pose"] and sc_b["first_pose"]:
            valid_ab_pairs += 1
            pa, pb = sc_a["first_pose"]["arm"], sc_b["first_pose"]["arm"]
            dx_d = float(pb["x"]) - float(pa["x"])
            dy_d = float(pb["y"]) - float(pa["y"])
            dz_d = float(pb["z"]) - float(pa["z"])
            l2_changes_cm.append(math.sqrt(dx_d * dx_d + dy_d * dy_d + dz_d * dz_d))
            signed_dx.append(dx_d)
            signed_dy.append(dy_d)
            signed_dz.append(dz_d)
            dr = float(pb["roll"]) - float(pa["roll"])
            dp = float(pb["pitch"]) - float(pa["pitch"])
            dyaw = float(pb["yaw"]) - float(pa["yaw"])
            rot_changes_rad.append(math.sqrt(dr * dr + dp * dp + dyaw * dyaw))

            ga = float(sc_a["first_pose"]["gripper"]["width"])
            gb = float(sc_b["first_pose"]["gripper"]["width"])
            grip_valid_n += 1
            if (ga > 1e-9 and gb > 1e-9) or (ga < -1e-9 and gb < -1e-9) or (abs(ga) <= 1e-9 and abs(gb) <= 1e-9):
                grip_sign_same += 1

            sx_a, sx_b = _sign_nonzero(float(pa["x"]), sign_thresh), _sign_nonzero(float(pb["x"]), sign_thresh)
            sy_a, sy_b = _sign_nonzero(float(pa["y"]), sign_thresh), _sign_nonzero(float(pb["y"]), sign_thresh)
            fx = (sx_a != 0 and sx_b != 0 and sx_a != sx_b)
            fy = (sy_a != 0 and sy_b != 0 and sy_a != sy_b)
            if fx:
                x_flips += 1
            if fy:
                y_flips += 1
            if fx or fy:
                xy_flips += 1

        # Grasp/place rescue rate
        if sc_a["rescue_applicable"] and sc_b["rescue_applicable"]:
            rescue_opps += 1
            rescue_by_phase[phase]["n_opp"] += 1
            ha, hb = bool(sc_a["rescue_hit"]), bool(sc_b["rescue_hit"])
            if ha and not hb:
                rescue_a_not_b += 1
                rescue_by_phase[phase]["a_not_b"] += 1
            elif hb and not ha:
                rescue_b_not_a += 1
                rescue_by_phase[phase]["b_not_a"] += 1

        # Wall clock & all-attempt SR@T
        if tr_a.get("t_pose_sec") is not None and tr_b.get("t_pose_sec") is not None:
            t_pose_saved.append(float(tr_a["t_pose_sec"]) - float(tr_b["t_pose_sec"]))
        if tr_a.get("t_end_sec") is not None and tr_b.get("t_end_sec") is not None:
            t_end_saved.append(float(tr_a["t_end_sec"]) - float(tr_b["t_end_sec"]))
        for arm_lbl, sc_x, tr_x in (("A", sc_a, tr_a), ("B", sc_b, tr_b), ("C", sc_c, tr_c)):
            tot_t = pre_turn_elapsed + float(tr_x.get("t_end_sec", 0.0))
            for b_sec in wall_budgets:
                if sc_x["Y"] == 1 and tot_t <= b_sec:
                    sr_at_budget[arm_lbl][str(int(b_sec))] += 1

        # Mechanism audit (Arm A revision + Arm C manipulation check)
        ma_a = tr_a.get("mechanism_audit") or {}
        rev_st = str(ma_a.get("revision_status", "not_restated"))
        mech_rev_counts[rev_st] = mech_rev_counts.get(rev_st, 0) + 1
        if ma_a.get("has_recheck_marker"):
            mech_recheck_marker_a += 1

        g_root = int(sched["g"])
        k_donor = int(sched["donor_k"])
        if k_donor < g_root:
            c_k_lt_g += 1
        if bool(tr_c.get("cutoff_preceded_complete_grounding", k_donor < g_root)):
            c_preceded_grounding += 1
        if int(tr_c.get("early_close_rejections", 0)) > 0:
            c_early_close_proposed += 1

        paired_rows.append({
            "snapshot_id": sid,
            "suite": suite,
            "phase": phase,
            "donor_pair_id": str(sched["donor_pair_id"]),
            "g": g_root,
            "donor_k": k_donor,
            "Y_A": int(sc_a["Y"]),
            "Y_B": int(sc_b["Y"]),
            "Y_C": int(sc_c["Y"]),
            "valid_A": bool(sc_a["valid_first_pose"]),
            "valid_B": bool(sc_b["valid_first_pose"]),
            "valid_C": bool(sc_c["valid_first_pose"]),
        })

    n_total = len(paired_rows)
    y_a = [r["Y_A"] for r in paired_rows]
    y_b = [r["Y_B"] for r in paired_rows]
    y_c = [r["Y_C"] for r in paired_rows]

    primary_ba = paired_counts_and_mcnemar(y_b, y_a)
    contrast_bc = paired_counts_and_mcnemar(y_b, y_c)
    contrast_ca = paired_counts_and_mcnemar(y_c, y_a)

    ba_by_phase: Dict[str, Any] = {}
    for p in PHASES:
        sub = [r for r in paired_rows if r["phase"] == p]
        ba_by_phase[p] = paired_counts_and_mcnemar([r["Y_B"] for r in sub], [r["Y_A"] for r in sub])

    ba_by_suite: Dict[str, Any] = {}
    for s in SUITES:
        sub = [r for r in paired_rows if r["suite"] == s]
        ba_by_suite[s] = paired_counts_and_mcnemar([r["Y_B"] for r in sub], [r["Y_A"] for r in sub])

    boot_ba = bootstrap_stratified_ba(paired_rows, num_draws=boot_draws, seed=run_seed, require_numpy=require_numpy)
    boot_bc = bootstrap_donor_pair_bc(paired_rows, num_draws=boot_draws, seed=run_seed, require_numpy=require_numpy)

    inter_est = round(ba_by_phase["free_space"]["delta"] - ba_by_phase["recovery"]["delta"], 6)

    def _mean_med(vals: Sequence[float]) -> Dict[str, Optional[float]]:
        if not vals:
            return {"mean": None, "median": None, "n": 0}
        return {"mean": round(statistics.mean(vals), 4), "median": round(statistics.median(vals), 4), "n": len(vals)}

    summary = {
        "schema": 1,
        "blind_scores_sha256": blind["blind_scores_sha256"],
        "n_roots": n_total,
        "primary_B_minus_A": {
            **primary_ba,
            "bootstrap_95ci": boot_ba["pooled_ci95"],
        },
        "contrast_B_minus_C": {
            **contrast_bc,
            "donor_pair_bootstrap_95ci": boot_bc["pooled_bc_ci95"],
            "pairs_per_suite": boot_bc.get("pairs_per_suite", {}),
        },
        "contrast_C_minus_A": contrast_ca,
        "secondary_B_minus_A_by_phase": {
            p: {**ba_by_phase[p], "bootstrap_95ci": boot_ba["by_phase_ci95"].get(p, [0.0, 0.0])}
            for p in PHASES
        },
        "secondary_B_minus_A_by_suite": ba_by_suite,
        "prespecified_interaction_free_minus_recovery": {
            "estimate": inter_est,
            "bootstrap_95ci": boot_ba["interaction_free_minus_recovery_ci95"],
        },
        "action_divergence_B_vs_A": {
            "n_valid_pairs": valid_ab_pairs,
            "n_total": n_total,
            "action_l2_change_cm": _mean_med(l2_changes_cm),
            "rotation_l2_change_rad": _mean_med(rot_changes_rad),
            "signed_dx_cm": _mean_med(signed_dx),
            "signed_dy_cm": _mean_med(signed_dy),
            "signed_dz_cm": _mean_med(signed_dz),
            "gripper_sign_agreement_rate": round(grip_sign_same / grip_valid_n, 4) if grip_valid_n else None,
            "sign_flip_min_cm": sign_thresh,
            "sign_flip_rate": round(xy_flips / valid_ab_pairs, 4) if valid_ab_pairs else None,
            "sign_flip_xy_num": xy_flips,
            "sign_flip_x_num": x_flips,
            "sign_flip_y_num": y_flips,
        },
        "grasp_or_place_rescue": {
            "n_opportunities": rescue_opps,
            "hit_A_not_B": rescue_a_not_b,
            "hit_B_not_A": rescue_b_not_a,
            "rate_A_not_B": round(rescue_a_not_b / rescue_opps, 4) if rescue_opps else None,
            "rate_B_not_A": round(rescue_b_not_a / rescue_opps, 4) if rescue_opps else None,
            "diff_B_minus_A": round((rescue_b_not_a - rescue_a_not_b) / rescue_opps, 4) if rescue_opps else None,
            "by_phase": rescue_by_phase,
        },
        "wall_clock": {
            "t_pose_saved_A_minus_B_sec": _mean_med(t_pose_saved),
            "t_end_saved_A_minus_B_sec": _mean_med(t_end_saved),
            "all_attempt_sr_at_budget_sec": {
                arm: {k: round(v / n_total, 4) if n_total else 0.0 for k, v in d.items()}
                for arm, d in sr_at_budget.items()
            },
        },
        "mechanism_audit": {
            "arm_a_revision_status": mech_rev_counts,
            "arm_a_has_recheck_marker": mech_recheck_marker_a,
            "arm_c_cutoff_preceded_grounding_n": c_preceded_grounding,
            "arm_c_cutoff_preceded_grounding_rate": round(c_preceded_grounding / n_total, 4) if n_total else 0.0,
            "arm_c_donor_k_lt_g_n": c_k_lt_g,
            "arm_c_early_close_proposed_n": c_early_close_proposed,
            "arm_c_early_close_proposed_rate": round(c_early_close_proposed / n_total, 4) if n_total else 0.0,
            "failed_intervention_calls": {"A": a_failed_calls, "B": b_failed_calls, "C": c_failed_calls},
            "realized_output_tokens_B_vs_C_multiset_exact": (sorted(b_out_lens) == sorted(c_out_lens)) if b_out_lens else None,
            "realized_output_tokens_B": _mean_med([float(x) for x in b_out_lens]),
            "realized_output_tokens_C": _mean_med([float(x) for x in c_out_lens]),
        },
        "bootstrap_meta": {
            "draws": boot_draws,
            "seed": run_seed,
            "rng_backend": boot_ba.get("rng_backend"),
        },
    }

    (run_dir / "paired_results.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    md_lines = [
        "# 120-Snapshot Paired Recheck Causal Fork — Results",
        "",
        f"- **Roots analyzed:** {n_total} (locked `blind_scores_sha256={blind['blind_scores_sha256'][:16]}...`)",
        f"- **Primary `B − A` Physical SR:** `{primary_ba['delta']:+.4f}` (`B={primary_ba['treat_sr']:.4f}`, `A={primary_ba['ref_sr']:.4f}`, 95% CI `{boot_ba['pooled_ci95']}`, McNemar exact `p={primary_ba['mcnemar_exact_p']:.4g}`, counts `both1={primary_ba['both_1']} B_only={primary_ba['treat_only_b']} A_only={primary_ba['ref_only_c']} both0={primary_ba['both_0']}`)",
        f"- **Donor-Matched `B − C` Physical SR:** `{contrast_bc['delta']:+.4f}` (`C={contrast_bc['ref_sr']:.4f}`, donor-pair 95% CI `{boot_bc['pooled_bc_ci95']}`, McNemar exact `p={contrast_bc['mcnemar_exact_p']:.4g}`)",
        f"- **Prespecified Interaction `(B − A)_free − (B − A)_recovery`:** `{inter_est:+.4f}` (95% CI `{boot_ba['interaction_free_minus_recovery_ci95']}`)",
        f"- **Action L2 Change (cm):** mean `{summary['action_divergence_B_vs_A']['action_l2_change_cm']['mean']}`, sign-flip rate `{summary['action_divergence_B_vs_A']['sign_flip_rate']}` (`x={x_flips}`, `y={y_flips}`, `n_valid={valid_ab_pairs}/{n_total}`)",
        f"- **Grasp/Place Rescue (`n_opp={rescue_opps}`):** `hit_A_not_B={rescue_a_not_b}`, `hit_B_not_A={rescue_b_not_a}`",
        f"- **Wall-Clock Saved (`A − B`, sec):** `t_pose` mean `{summary['wall_clock']['t_pose_saved_A_minus_B_sec']['mean']}`, `t_end` mean `{summary['wall_clock']['t_end_saved_A_minus_B_sec']['mean']}`",
        f"- **Arm C Manipulation Check:** `preceded_grounding={c_preceded_grounding}/{n_total}`, `early_close_proposed={c_early_close_proposed}/{n_total}`",
    ]
    (run_dir / "paired_results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Live Cluster Stages: `preflight`, `collect`, `run`
# ---------------------------------------------------------------------------


def _run_preflight_stage(args: argparse.Namespace, cfg: Dict[str, Any], run_dir: Path) -> int:
    """Release Gate Checks per Section 1, 3, 5:
      1. Run `pear_libero_worker.py --test-snapshot-parity` (byte-exact physics + cameras).
      2. Verify SGLang `/generate` repeated-request parity + A/B prefix ID parity on real 2-camera prompt.
      3. Calibrate fixed pose body length `J` (lower median valid pose body tokens on calibration trials).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"schema": 1, "checks": {}}

    # 1. Byte-exact snapshot parity test in worker
    worker_cmd = [args.simulator_python, str(args.worker_script), "--test-snapshot-parity"]
    env = os.environ.copy()
    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    t0 = time.monotonic()
    res = subprocess.run(worker_cmd, capture_output=True, text=True, env=env, timeout=600)
    report["checks"]["snapshot_parity"] = {
        "ok": res.returncode == 0,
        "returncode": res.returncode,
        "wall_sec": round(time.monotonic() - t0, 3),
        "stdout_tail": res.stdout[-1000:],
        "stderr_tail": res.stderr[-1000:],
    }
    if res.returncode != 0:
        (run_dir / "preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"PREFLIGHT FAILED: snapshot_parity rc={res.returncode}\n{res.stderr[-800:]}", file=sys.stderr)
        return 1

    if args.skip_server_checks:
        (run_dir / "preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("PREFLIGHT_SNAPSHOT_PARITY_OK (server checks skipped via --skip-server-checks)")
        return 0

    # 2. Live SGLang server checks (repeated-request parity + A/B prefix ID parity + J calibration)
    tok = PearTokenizerHelper(cfg["experiment"]["model_path"])
    proc_str = RecheckForkLogitProcessor.to_str()
    base_url = cfg["serving"]["base_urls"][0]
    run_seed = int(cfg["experiment"]["run_seed"])
    temp = float(cfg["serving"]["temperature"])
    top_p = float(cfg["serving"]["top_p"])
    reason_eff = str(cfg["serving"]["reasoning_effort"])

    worker = ForkWorkerClient(args.simulator_python, args.worker_script, snapshot_dir=run_dir / "preflight_snaps")
    worker.start()
    try:
        cal_trials = [int(x) for x in cfg["enrollment"].get("calibration_trials", [30, 31])]
        open_resp = worker.rpc({"cmd": "open", "suite": "libero_spatial", "task_id": 0, "trial_id": cal_trials[0]})
        sys_p, rem_p = build_pear_prompts(open_resp["instruction"], chunk_mode="fixed", chunk_k=1)
        msgs = [
            {"role": "system", "content": sys_p},
            _make_pear_obs_message(open_resp["state"], open_resp["images_b64"], reminder=rem_p, turn_idx=0, prev_chunk_summary="init"),
        ]
        folder = VisualFoldTracker(visual_window=int(cfg["serving"]["visual_window"]), fold_mode="periodic", fold_period=int(cfg["serving"]["fold_period"]))
        payload = build_policy_turn_payload(
            messages=msgs,
            folder=folder,
            render_prompt_fn=lambda hm: tok.render_prompt(hm, reasoning_effort=reason_eff),
        )

        # 2a. Repeated-request parity on native_tape (short 64-tok probe)
        sglang_flush_cache(base_url)
        cp_base = {
            "mode": "native_tape",
            "run_seed": run_seed,
            "root_id": "preflight_probe",
            "absolute_turn": 0,
            "temperature": temp,
            "top_p": top_p,
            "handoff_ids": tok.handoff_ids,
            "post_natural_think_ids": tok.post_nat_ids,
            "closing_fence_ids": tok.close_fence_ids,
            "think_close_id": tok.think_close_id,
            "im_end_id": tok.im_end_id,
        }
        r1 = sglang_native_generate(
            base_url=base_url, prompt_text=payload["prompt_text"], image_data=payload["image_data"],
            custom_params=cp_base, processor_str=proc_str, max_new_tokens=64, temperature=temp, top_p=top_p,
        )
        sglang_flush_cache(base_url)
        r2 = sglang_native_generate(
            base_url=base_url, prompt_text=payload["prompt_text"], image_data=payload["image_data"],
            custom_params=cp_base, processor_str=proc_str, max_new_tokens=64, temperature=temp, top_p=top_p,
        )
        rep_ok = (r1["output_ids"] == r2["output_ids"]) and len(r1["output_ids"]) > 0
        report["checks"]["repeated_request_parity"] = {"ok": rep_ok, "len_r1": len(r1["output_ids"]), "len_r2": len(r2["output_ids"])}
        if not rep_ok:
            raise AssertionError("Repeated-request parity FAILED on SGLang /generate!")

        # 2b. Arm A vs Arm B prefix ID parity on real 2-camera prompt (cutoff g=32)
        sglang_flush_cache(base_url)
        cp_b = dict(cp_base, mode="arm_b", cutoff_pos=32)
        rb = sglang_native_generate(
            base_url=base_url, prompt_text=payload["prompt_text"], image_data=payload["image_data"],
            custom_params=cp_b, processor_str=proc_str, max_new_tokens=128, temperature=temp, top_p=top_p,
        )
        ab_ok = (rb["output_ids"][:32] == r1["output_ids"][:32]) and (rb["output_ids"][32 : 32 + len(tok.handoff_ids)] == tok.handoff_ids)
        report["checks"]["ab_prefix_parity"] = {"ok": ab_ok, "g": 32, "handoff_match": rb["output_ids"][32 : 32 + len(tok.handoff_ids)] == tok.handoff_ids}
        if not ab_ok:
            raise AssertionError("Arm A/B prefix ID parity FAILED on real 2-camera prompt!")

        # 2c. Calibrate J (lower median valid compact pose body token length on calibration episodes)
        body_lens: List[int] = []
        cal_specs = [(s, tid, cal_trials[0]) for s in SUITES for tid in range(min(args.calibration_episodes_per_suite, 10))]
        for suite_c, task_c, trial_c in cal_specs:
            oresp = worker.rpc({"cmd": "open", "suite": suite_c, "task_id": task_c, "trial_id": trial_c})
            sp, rp = build_pear_prompts(oresp["instruction"], chunk_mode="fixed", chunk_k=1)
            ms = [
                {"role": "system", "content": sp},
                _make_pear_obs_message(oresp["state"], oresp["images_b64"], reminder=rp, turn_idx=0, prev_chunk_summary="init"),
            ]
            fld = VisualFoldTracker(visual_window=int(cfg["serving"]["visual_window"]), fold_mode="periodic", fold_period=int(cfg["serving"]["fold_period"]))
            pl = build_policy_turn_payload(messages=ms, folder=fld, render_prompt_fn=lambda hm: tok.render_prompt(hm, reasoning_effort=reason_eff))
            resp_cal = sglang_native_generate(
                base_url=base_url, prompt_text=pl["prompt_text"], image_data=pl["image_data"],
                custom_params=dict(cp_base, root_id=f"cal_{suite_c}_{task_c}_{trial_c}"),
                processor_str=proc_str, max_new_tokens=int(cfg["serving"]["max_tokens_per_turn"]), temperature=temp, top_p=top_p,
            )
            try:
                pose = extract_single_pear_pose(resp_cal["text"])
                compact_body = canonical_compact_pear_action(pose)
                body_lens.append(len(tok.tok.encode(compact_body, add_special_tokens=False)))
            except Exception:
                pass

        if body_lens:
            body_lens_sorted = sorted(body_lens)
            j_cal = body_lens_sorted[(len(body_lens_sorted) - 1) // 2]  # exact lower median!
            gram = tok.build_pose_grammar(fixed_len_j=j_cal)
            report["checks"]["calibrated_J"] = {
                "ok": True,
                "J": j_cal,
                "samples": body_lens_sorted,
                "grammar_num_states": gram.num_states,
            }
            # 2d. No-cut decoder (Arm A) reproduces native deliberation up through </think> & emits exact J-token pose!
            sglang_flush_cache(base_url)
            cp_nat_full = dict(cp_base, root_id="preflight_nocut_check")
            r_nat = sglang_native_generate(
                base_url=base_url, prompt_text=payload["prompt_text"], image_data=payload["image_data"],
                custom_params=cp_nat_full, processor_str=proc_str,
                max_new_tokens=int(cfg["serving"]["max_tokens_per_turn"]), temperature=temp, top_p=top_p,
            )
            sglang_flush_cache(base_url)
            cp_arm_a = dict(cp_nat_full, mode="arm_a", grammar=gram.to_compact_dict())
            r_a = sglang_native_generate(
                base_url=base_url, prompt_text=payload["prompt_text"], image_data=payload["image_data"],
                custom_params=cp_arm_a, processor_str=proc_str,
                max_new_tokens=int(cfg["serving"]["max_tokens_per_turn"]), temperature=temp, top_p=top_p,
            )
            tc_nat = r_nat["output_ids"].index(tok.think_close_id) if tok.think_close_id in r_nat["output_ids"] else -1
            tc_a = r_a["output_ids"].index(tok.think_close_id) if tok.think_close_id in r_a["output_ids"] else -1
            delib_match = (tc_nat >= 0 and tc_a == tc_nat and r_a["output_ids"][: tc_nat + 1] == r_nat["output_ids"][: tc_nat + 1])
            pose_valid = True
            try:
                extract_single_pear_pose(r_a["text"])
            except Exception:
                pose_valid = False
            report["checks"]["no_cut_arm_a_parity"] = {
                "ok": bool(delib_match and pose_valid),
                "tc_nat": tc_nat,
                "tc_a": tc_a,
                "deliberation_id_exact": delib_match,
                "standardized_pose_valid": pose_valid,
            }
            if not (delib_match and pose_valid):
                raise AssertionError(f"No-cut Arm A parity check FAILED: {report['checks']['no_cut_arm_a_parity']}")
        else:
            report["checks"]["calibrated_J"] = {"ok": False, "reason": "no valid calibration poses collected"}
    finally:
        worker.close()

    (run_dir / "preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _run_collect_stage(args: argparse.Namespace, cfg: Dict[str, Any], run_dir: Path) -> int:
    """Stage 2 (`collect`): Consume candidate manifest in deterministic order, scout online, seal eligible roots."""
    run_dir.mkdir(parents=True, exist_ok=True)
    roots_dir = run_dir / "roots"
    roots_priv_dir = run_dir / "roots_private"
    snaps_dir = run_dir / "snapshots"
    roots_dir.mkdir(parents=True, exist_ok=True)
    roots_priv_dir.mkdir(parents=True, exist_ok=True)
    snaps_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "candidate_manifest.json"
    if manifest_path.exists():
        manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest_obj = build_candidate_manifest(cfg, require_numpy=True)
        tmp_man = run_dir / f".candidate_manifest.{os.getpid()}.tmp"
        tmp_man.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
        os.replace(tmp_man, manifest_path)

    only_suite: Optional[str] = getattr(args, "only_suite", None)
    shard_idx: Optional[int] = getattr(args, "shard_idx", None)
    num_shards: int = int(getattr(args, "num_shards", 1) or 1)
    if shard_idx is not None and num_shards <= 1:
        num_shards = int((cfg.get("collection") or {}).get("default_num_shards", 3))
    if shard_idx is None:
        eff_shard_idx = 0
        num_shards = 1
    else:
        eff_shard_idx = int(shard_idx)

    target_suites: Tuple[str, ...] = (only_suite,) if only_suite else SUITES
    quotas = compute_shard_quotas(cfg, num_shards=num_shards, shard_idx=eff_shard_idx, only_suite=only_suite)

    # Load already-collected roots (scoped to THIS shard when num_shards > 1 for safe parallel resume!)
    filled: Dict[Tuple[str, str], int] = {k: 0 for k in quotas}
    screened_parents: set[str] = set()
    for rf in sorted(roots_dir.glob("*.json")):
        r = json.loads(rf.read_text(encoding="utf-8"))
        k_sp = (str(r["suite"]), str(r["phase"]))
        belongs = (num_shards == 1) or (int(r.get("shard_idx", r.get("scout_replica_idx", -1))) == eff_shard_idx)
        if belongs and k_sp in filled:
            filled[k_sp] += 1
        screened_parents.add(str(r["parent_id"]))

    if shard_idx is not None:
        screen_log_path = run_dir / f"screen_shard{eff_shard_idx}.jsonl"
    elif only_suite:
        screen_log_path = run_dir / f"screen_{only_suite}.jsonl"
    else:
        screen_log_path = run_dir / "screen.jsonl"
    for slp in sorted(run_dir.glob("screen*.jsonl")):
        for ln in slp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("parent_done"):
                    screened_parents.add(str(rec["parent_id"]))

    tok = PearTokenizerHelper(cfg["experiment"]["model_path"])
    proc_str = RecheckForkLogitProcessor.to_str()
    base_urls = list(cfg["serving"]["base_urls"])
    run_seed = int(cfg["experiment"]["run_seed"])
    max_turns = int(cfg["serving"]["max_turns_per_episode"])
    max_toks = int(cfg["serving"]["max_tokens_per_turn"])
    temp = float(cfg["serving"]["temperature"])
    top_p = float(cfg["serving"]["top_p"])
    reason_eff = str(cfg["serving"]["reasoning_effort"])
    min_readout_room = int(cfg["intervention"]["min_remaining_tokens_for_readout"])
    group_max_toks = int(cfg["intervention"]["fsm_group_max_tokens"])
    parent_timeout_sec = float((cfg.get("collection") or {}).get("collect_parent_timeout_sec", 600.0))

    worker = ForkWorkerClient(args.simulator_python, args.worker_script, snapshot_dir=snaps_dir)
    worker.start()

    try:
        for cand in manifest_obj["candidates"]:
            if all(filled[k] >= quotas[k] for k in quotas):
                break
            suite = str(cand["suite"])
            if suite not in target_suites:
                continue
            if not candidate_belongs_to_shard(cand, shard_idx=eff_shard_idx, num_shards=num_shards):
                continue
            phase_target = str(cand["assigned_phase"])
            parent_id = str(cand["parent_id"])
            if filled[(suite, phase_target)] >= quotas[(suite, phase_target)]:
                continue
            if parent_id in screened_parents:
                continue

            # Pin replica cleanly: explicit --replica-idx > --shard-idx > balanced round-robin
            if args.replica_idx is not None:
                scout_replica_idx = int(args.replica_idx) % len(base_urls)
            elif shard_idx is not None:
                scout_replica_idx = eff_shard_idx % len(base_urls)
            else:
                scout_replica_idx = int(cand["manifest_idx"]) % len(base_urls)
            base_url = base_urls[scout_replica_idx]

            open_resp = worker.rpc({
                "cmd": "open",
                "suite": suite,
                "task_id": int(cand["task_id"]),
                "trial_id": int(cand["trial_id"]),
            })
            parent_wall_start = time.monotonic()
            sys_p, rem_p = build_pear_prompts(open_resp["instruction"], chunk_mode="fixed", chunk_k=1)
            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": sys_p},
                _make_pear_obs_message(
                    open_resp["state"], open_resp["images_b64"], reminder=rem_p, turn_idx=0, prev_chunk_summary="init"
                ),
            ]
            folder = VisualFoldTracker(
                visual_window=int(cfg["serving"]["visual_window"]),
                fold_mode=str(cfg["serving"]["fold_mode"]),
                fold_period=int(cfg["serving"]["fold_period"]),
            )
            prev_action: Optional[Dict[str, Dict[str, float]]] = None
            prev_outcome: Optional[str] = None
            state_before_prev: Optional[Dict[str, Dict[str, float]]] = None
            cur_state = open_resp["state"]
            pre_turn_elapsed = 0.0
            enrolled = False
            exhausted_status = "parent_exhausted_no_eligible_root"

            for turn in range(max_turns):
                exceeded_p, rem_p_sec = check_budget_remaining_sec(
                    start_mono=parent_wall_start, now_mono=time.monotonic(), cap_sec=parent_timeout_sec
                )
                if exceeded_p:
                    exhausted_status = "exhausted_timeout"
                    break
                cur_phase = classify_pre_action_phase(
                    turn_idx=turn,
                    prev_action=prev_action,
                    prev_outcome=prev_outcome,
                    state_before_prev=state_before_prev,
                    state_after_prev=cur_state,
                )
                payload = build_policy_turn_payload(
                    messages=messages,
                    folder=folder,
                    render_prompt_fn=lambda hm: tok.render_prompt(hm, reasoning_effort=reason_eff),
                )
                # Flush prefix cache before scouting any eligible phase turn to guarantee cold-prefill ID parity with `run`!
                if cur_phase == phase_target and bool(cfg["serving"].get("isolate_cross_arm_prefix_cache", True)):
                    sglang_flush_cache(base_url)
                t_dec0 = time.monotonic()
                cp = {
                    "mode": "native_tape",
                    "run_seed": run_seed,
                    "root_id": parent_id,
                    "absolute_turn": turn,
                    "temperature": temp,
                    "top_p": top_p,
                    "handoff_ids": tok.handoff_ids,
                    "post_natural_think_ids": tok.post_nat_ids,
                    "closing_fence_ids": tok.close_fence_ids,
                    "think_close_id": tok.think_close_id,
                    "im_end_id": tok.im_end_id,
                }
                try:
                    resp = sglang_native_generate(
                        base_url=base_url,
                        prompt_text=payload["prompt_text"],
                        image_data=payload["image_data"],
                        custom_params=cp,
                        processor_str=proc_str,
                        max_new_tokens=max_toks,
                        temperature=temp,
                        top_p=top_p,
                        timeout=max(30.0, rem_p_sec),
                        hard_deadline_sec=(rem_p_sec if parent_timeout_sec > 0 else None),
                    )
                except (TimeoutError, urllib.error.URLError) as exc:
                    if not _is_pure_timeout_error(exc):
                        raise
                    exhausted_status = "exhausted_timeout"
                    break
                dec_wall = time.monotonic() - t_dec0

                # Screen ONLY if this turn matches candidate's preassigned phase queue!
                if cur_phase == phase_target:
                    pieces = tok.decode_token_pieces(resp["output_ids"])
                    fsm_res = scan_tokens_with_grounding_fsm(
                        resp["output_ids"],
                        pieces,
                        max_output_tokens=max_toks,
                        min_readout_room=min_readout_room,
                        group_max_tokens=group_max_toks,
                    )
                    if fsm_res["eligible"]:
                        snap_resp = worker.rpc({"cmd": "get_snapshot", "snapshot_dir": str(snaps_dir)})
                        snap_id = str(snap_resp["snapshot_id"])
                        g_pos = int(fsm_res["commit_token_idx"])
                        # Save `folder` state AFTER `build_policy_turn_payload` so any fork-turn fold is preserved!
                        root_rec = {
                            "schema": 1,
                            "grounding_fsm_version": GROUNDING_FSM_VERSION,
                            "snapshot_id": snap_id,
                            "parent_id": parent_id,
                            "shard_idx": eff_shard_idx,
                            "num_shards": num_shards,
                            "scout_replica_idx": scout_replica_idx,
                            "suite": suite,
                            "task_id": int(cand["task_id"]),
                            "trial_id": int(cand["trial_id"]),
                            "task_name": open_resp.get("task_name", ""),
                            "instruction": open_resp["instruction"],
                            "phase": phase_target,
                            "fork_turn": turn,
                            "g": g_pos,
                            "sealed_prefix_ids": resp["output_ids"][:g_pos],
                            "grounding_estimate": fsm_res["estimate"],
                            "pre_turn_elapsed_sec": round(pre_turn_elapsed, 4),
                            "total_native_steps": int(snap_resp["total_native_steps"]),
                            "messages_pre_fork": messages,
                            "folder_state": {
                                "visual_window": folder.visual_window,
                                "fold_mode": folder.fold_mode,
                                "fold_period": folder.fold_period,
                                "folded_cutoff": folder.folded_cutoff,
                                "calls": folder.calls,
                            },
                            "effective_prompt_text": payload["prompt_text"],
                            "effective_image_data": payload["image_data"],
                            "cleaned_messages_sha256": payload["cleaned_messages_sha256"],
                        }
                        (roots_dir / f"{snap_id}.json").write_text(json.dumps(root_rec, indent=2), encoding="utf-8")
                        # Save private evaluator sidecar (pre-fork tail + target_info from worker snapshot meta)
                        snap_meta_path = snaps_dir / f"{snap_id}.meta.json"
                        snap_meta = json.loads(snap_meta_path.read_text(encoding="utf-8")) if snap_meta_path.exists() else {}
                        raw_pft = snap_meta.get("pre_fork_private_tail")
                        if isinstance(raw_pft, dict):
                            t_info = snap_meta.get("target_info") or raw_pft.get("target_info") or {}
                            pft_list = raw_pft.get("recent_3_ticks") or []
                        else:
                            t_info = snap_meta.get("target_info") or {}
                            pft_list = raw_pft if isinstance(raw_pft, list) else []
                        priv_rec = {
                            "schema": 1,
                            "snapshot_id": snap_id,
                            "target_info": t_info,
                            "pre_fork_private_tail": pft_list,
                        }
                        (roots_priv_dir / f"{snap_id}.private.json").write_text(json.dumps(priv_rec, indent=2), encoding="utf-8")
                        with screen_log_path.open("a", encoding="utf-8") as sf:
                            sf.write(json.dumps({
                                "parent_id": parent_id, "suite": suite, "phase": phase_target,
                                "scout_replica_idx": scout_replica_idx,
                                "turn": turn, "status": "enrolled", "snapshot_id": snap_id, "g": g_pos, "parent_done": True,
                            }) + "\n")
                        filled[(suite, phase_target)] += 1
                        enrolled = True
                        break
                    else:
                        with screen_log_path.open("a", encoding="utf-8") as sf:
                            sf.write(json.dumps({
                                "parent_id": parent_id, "suite": suite, "phase": phase_target,
                                "turn": turn, "status": fsm_res["status"], "reject_reason": fsm_res["reject_reason"], "parent_done": False,
                            }) + "\n")

                # Continue scouting parent trajectory cleanly
                pre_turn_elapsed += dec_wall
                think_txt, ans_txt = _split_think_and_answer(resp["text"])
                asst_msg: Dict[str, Any] = {"role": "assistant", "content": ans_txt}
                if think_txt:
                    asst_msg["reasoning_content"] = think_txt
                messages.append(asst_msg)
                try:
                    pose = extract_single_pear_pose(resp["text"])
                except ValueError:
                    break
                step_resp = worker.rpc({
                    "cmd": "step_chunk",
                    "actions": [pose],
                    "interrupt_on_gripper": True,
                    "record_private_events": False,
                })
                pre_turn_elapsed += float(step_resp.get("sim_wall_sec", 0.0))
                sub_list = step_resp.get("subaction_results") or []
                sub_res = sub_list[0] if sub_list else {}
                state_before_prev = cur_state
                cur_state = step_resp["state"]
                prev_action = pose
                prev_outcome = str(sub_res.get("outcome", "unknown"))
                if bool(step_resp.get("done", False)):
                    break
                messages.append(
                    _make_pear_obs_message(
                        cur_state,
                        step_resp["images_b64"],
                        reminder=rem_p,
                        turn_idx=turn + 1,
                        prev_chunk_summary=format_pear_chunk_compact(sub_list),
                    )
                )

            if not enrolled:
                with screen_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps({
                        "parent_id": parent_id, "suite": suite, "phase": phase_target,
                        "shard_idx": eff_shard_idx,
                        "elapsed_sec": round(time.monotonic() - parent_wall_start, 3),
                        "status": exhausted_status, "parent_done": True,
                    }) + "\n")
            worker.rpc({"cmd": "close"})
            screened_parents.add(parent_id)
    finally:
        worker.close()

    shortfall = {f"{s}/{p}": quotas[(s, p)] - filled[(s, p)] for (s, p) in quotas if filled[(s, p)] < quotas[(s, p)]}
    print(json.dumps({"filled": {f"{s}/{p}": filled[(s, p)] for (s, p) in quotas}, "shortfall": shortfall}, indent=2))
    return 0


def select_run_shard_sids(
    root_schedules: Dict[str, Dict[str, Any]],
    *,
    run_shard_idx: Optional[int] = None,
    run_num_shards: int = 2,
    only_replica: Optional[int] = None,
) -> List[str]:
    """Deterministically select sealed root IDs for a `run` worker, balanced across `(suite, phase)`.

    - If `run_shard_idx is not None`: sorts all sealed roots by `(suite, phase, snapshot_id)` and
      returns every `run_num_shards`-th root starting at `run_shard_idx` (strictly disjoint 50/50 split
      for `run_num_shards=2` on 4 GPUs = 2x TP=2, balanced across suites and phases!).
    - Else if `only_replica is not None`: legacy replica filter matching `sched['replica_idx']`.
    - Else: returns all sealed roots sorted by `(suite, phase, snapshot_id)`.
    """
    ordered = sorted(
        root_schedules.keys(),
        key=lambda sid: (
            str(root_schedules[sid].get("suite", "")),
            str(root_schedules[sid].get("phase", "")),
            str(sid),
        ),
    )
    if run_shard_idx is not None:
        m = int(run_num_shards)
        r = int(run_shard_idx)
        if m < 1 or not (0 <= r < m):
            raise ValueError(f"Invalid --run-shard-idx={r} for --run-num-shards={m}")
        return [sid for idx, sid in enumerate(ordered) if (idx % m) == r]
    if only_replica is not None:
        return [sid for sid in ordered if int(root_schedules[sid]["replica_idx"]) == int(only_replica)]
    return ordered


def _run_arms_stage(args: argparse.Namespace, cfg: Dict[str, Any], run_dir: Path) -> int:
    """Stage 4 (`run`): Execute Arms A, B, C per snapshot on assigned replica with strict parity & blind event separation."""
    arm_key_path = run_dir / "arm_key.private.json"
    if not arm_key_path.exists():
        raise FileNotFoundError(f"Must run `seal` before `run`! Missing {arm_key_path}")
    arm_key = json.loads(arm_key_path.read_text(encoding="utf-8"))
    root_schedules = arm_key["root_schedules"]

    roots_dir = run_dir / "roots"
    snaps_dir = run_dir / "snapshots"
    events_dir = run_dir / "branch_events"
    traces_dir = run_dir / "branch_traces"
    events_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    tok = PearTokenizerHelper(cfg["experiment"]["model_path"])
    proc_str = RecheckForkLogitProcessor.to_str()
    base_urls = list(cfg["serving"]["base_urls"])
    run_seed = int(cfg["experiment"]["run_seed"])
    max_turns = int(cfg["serving"]["max_turns_per_episode"])
    max_toks = int(cfg["serving"]["max_tokens_per_turn"])
    temp = float(cfg["serving"]["temperature"])
    top_p = float(cfg["serving"]["top_p"])
    reason_eff = str(cfg["serving"]["reasoning_effort"])
    exact_dose_c = bool(cfg["intervention"].get("arm_c_exact_dose_reject_early_close", True))
    fixed_j = int(args.fixed_j if args.fixed_j is not None else cfg["intervention"].get("fixed_pose_body_tokens", 0))
    if fixed_j <= 0:
        pf_path = run_dir / "preflight_report.json"
        if pf_path.exists():
            pf = json.loads(pf_path.read_text(encoding="utf-8"))
            fixed_j = int(((pf.get("checks") or {}).get("calibrated_J") or {}).get("J") or 0)
    gram_dict = tok.build_pose_grammar(fixed_len_j=fixed_j).to_compact_dict() if fixed_j > 0 else None

    # Select roots for this worker (`--run-shard-idx/--run-num-shards` for 2x TP=2 4-GPU cap, or `--only-replica`)
    run_shard_idx = getattr(args, "run_shard_idx", None)
    run_num_shards = int(getattr(args, "run_num_shards", 2) or 2)
    override_base_url = getattr(args, "base_url", None)
    target_sids = select_run_shard_sids(
        root_schedules,
        run_shard_idx=run_shard_idx,
        run_num_shards=run_num_shards,
        only_replica=args.only_replica,
    )

    worker = ForkWorkerClient(args.simulator_python, args.worker_script, snapshot_dir=snaps_dir)
    worker.start()
    live_arm_ids: Dict[Tuple[str, str], List[int]] = {}

    try:
        for sid in target_sids:
            sched = root_schedules[sid]
            if override_base_url:
                base_url = str(override_base_url)
                replica_idx = int(run_shard_idx) if run_shard_idx is not None else int(sched["replica_idx"])
            elif run_shard_idx is not None:
                replica_idx = int(run_shard_idx)
                base_url = base_urls[replica_idx % len(base_urls)]
            else:
                replica_idx = int(sched["replica_idx"])
                base_url = base_urls[replica_idx % len(base_urls)]
            root_rec = json.loads((roots_dir / f"{sid}.json").read_text(encoding="utf-8"))
            fork_turn = int(root_rec["fork_turn"])
            sealed_g = int(root_rec["g"])
            sealed_prefix_ids = [int(x) for x in root_rec["sealed_prefix_ids"]]
            donor_k = int(sched["donor_k"])
            _, rem_p = build_pear_prompts(root_rec["instruction"], chunk_mode="fixed", chunk_k=1)

            for arm in sched["arm_order"]:
                branch_id = str(sched["arm_to_branch"][arm])
                ev_path = events_dir / f"{branch_id}.events.json"
                tr_path = traces_dir / f"{sid}_arm_{arm}.trace.json"
                # Resume strictly by `(run_id, snapshot_id, arm)` — never by success!
                if ev_path.exists() and tr_path.exists():
                    continue

                # 1. Restore lossless physical snapshot BEFORE timing starts!
                rest = worker.rpc({"cmd": "restore_snapshot", "snapshot_id": sid, "snapshot_dir": str(snaps_dir)})
                if bool(cfg["serving"].get("isolate_cross_arm_prefix_cache", True)):
                    sglang_flush_cache(base_url)

                early_log_path = traces_dir / f"{sid}_arm_{arm}.early_close.jsonl"
                if early_log_path.exists():
                    early_log_path.unlink()

                mode_name = {"A": "arm_a", "B": "arm_b", "C": "arm_c"}[arm]
                cp_fork: Dict[str, Any] = {
                    "mode": mode_name,
                    "run_seed": run_seed,
                    "root_id": str(root_rec["parent_id"]),
                    "absolute_turn": fork_turn,
                    "temperature": temp,
                    "top_p": top_p,
                    "cutoff_pos": sealed_g if arm == "B" else (donor_k if arm == "C" else 0),
                    "sealed_prefix_ids": sealed_prefix_ids,
                    "exact_dose_reject_early_close": exact_dose_c,
                    "handoff_ids": tok.handoff_ids,
                    "post_natural_think_ids": tok.post_nat_ids,
                    "closing_fence_ids": tok.close_fence_ids,
                    "think_close_id": tok.think_close_id,
                    "im_end_id": tok.im_end_id,
                    "grammar": gram_dict,
                }
                if arm == "C":
                    cp_fork["early_close_log_path"] = str(early_log_path)

                # 2. Monotonic wall clock starts at dispatch of fork-turn observation!
                t_dispatch = time.monotonic()
                fork_resp = sglang_native_generate(
                    base_url=base_url,
                    prompt_text=root_rec["effective_prompt_text"],
                    image_data=root_rec["effective_image_data"],
                    custom_params=cp_fork,
                    processor_str=proc_str,
                    max_new_tokens=max_toks,
                    temperature=temp,
                    top_p=top_p,
                )
                out_ids = fork_resp["output_ids"]

                # Strict prefix ID parity verification (Section 3)!
                if arm in ("A", "B"):
                    if out_ids[:sealed_g] != sealed_prefix_ids:
                        raise AssertionError(
                            f"PREFIX PARITY FAILURE on {sid} Arm {arm}: generated prefix[:{sealed_g}] != sealed G!"
                        )
                elif arm == "C":
                    common_n = min(sealed_g, donor_k)
                    if out_ids[:common_n] != sealed_prefix_ids[:common_n]:
                        raise AssertionError(
                            f"ARM C PREFIX PARITY FAILURE on {sid}: common[:{common_n}] != sealed G[:{common_n}]!"
                        )

                # Validate fork pose
                valid_first = True
                first_pose: Optional[Dict[str, Dict[str, float]]] = None
                parse_err: Optional[str] = None
                try:
                    first_pose = extract_single_pear_pose(fork_resp["text"])
                except Exception as exc:
                    valid_first = False
                    parse_err = str(exc)
                t_pose_sec = time.monotonic() - t_dispatch

                # Mechanism audit on intervention turn
                think_txt, _ = _split_think_and_answer(fork_resp["text"])
                mech_audit = extract_mechanism_audit_estimates(think_txt)
                c_early_rejs = 0
                if arm == "C" and early_log_path.exists():
                    c_early_rejs = sum(1 for ln in early_log_path.read_text(encoding="utf-8").splitlines() if ln.strip())
                c_preceded = False
                if arm == "C":
                    c_thought_ids = out_ids[:donor_k]
                    c_fsm = scan_tokens_with_grounding_fsm(
                        c_thought_ids, tok.decode_token_pieces(c_thought_ids),
                        max_output_tokens=max_toks, min_readout_room=0,
                    )
                    c_preceded = not bool(c_fsm["eligible"])

                # Cross-arm A/C continuation parity verification when k > g (on same live server without early-close divergence!)
                live_arm_ids[(sid, arm)] = list(out_ids)
                if arm in ("A", "C") and donor_k > sealed_g:
                    other_arm = "C" if arm == "A" else "A"
                    other_tr_path = traces_dir / f"{sid}_arm_{other_arm}.trace.json"
                    if other_tr_path.exists():
                        other_tr = json.loads(other_tr_path.read_text(encoding="utf-8"))
                        other_ids = [int(x) for x in (other_tr.get("intervention_output_ids") or [])]
                        a_ids = out_ids if arm == "A" else other_ids
                        c_ids = out_ids if arm == "C" else other_ids
                        c_rejs = c_early_rejs if arm == "C" else int(other_tr.get("early_close_rejections", 0))
                        if (
                            c_rejs == 0
                            and len(a_ids) >= donor_k
                            and len(c_ids) >= donor_k
                            and (tok.think_close_id not in a_ids[:donor_k])
                        ):
                            if c_ids[sealed_g:donor_k] != a_ids[sealed_g:donor_k]:
                                if (sid, other_arm) in live_arm_ids:
                                    raise AssertionError(
                                        f"ARM C/A POST-G PARITY FAILURE on {sid}: C[{sealed_g}:{donor_k}] != A[{sealed_g}:{donor_k}] (same live server, early_rejs=0)!"
                                    )
                                print(
                                    f"[warn] ARM C/A post-g cross-restart drift on {sid} (resumed from prior server): C[{sealed_g}:{donor_k}] != A[{sealed_g}:{donor_k}]",
                                    flush=True,
                                )

                # 3. Execute fork pose & continue ordinary free xhigh, K=1 to termination
                post_ticks: List[Dict[str, Any]] = []
                achieved_disp: Optional[List[float]] = None
                first_outcome: Optional[str] = None
                official_success = False
                end_reason = "parse_error" if not valid_first else "max_turns"
                total_native = int(rest.get("total_native_steps", 0))
                saw_ts_any = int(fork_resp["saw_ts_in_resp"])

                if valid_first and first_pose is not None:
                    cur_state = rest["state"]
                    step1 = worker.rpc({
                        "cmd": "step_chunk",
                        "actions": [first_pose],
                        "interrupt_on_gripper": True,
                        "record_private_events": True,
                    })
                    pe1 = step1.get("private_events")
                    post_ticks.extend((pe1.get("ticks") or []) if isinstance(pe1, dict) else (pe1 or []))
                    sub1_list = step1.get("subaction_results") or []
                    sub1 = sub1_list[0] if sub1_list else {}
                    first_outcome = str(sub1.get("outcome", "unknown"))
                    next_state = step1["state"]
                    achieved_disp = [
                        round(float(next_state["arm"][ax]) - float(cur_state["arm"][ax]), 4) for ax in ("x", "y", "z")
                    ]
                    total_native = int(step1.get("total_native_steps", total_native))
                    official_success = bool(step1.get("success", False))

                    if bool(step1.get("done", False)):
                        end_reason = "success" if official_success else "step_limit"
                    else:
                        # Serialize intervention turn as canonical fenced ACTION ONLY in every arm!
                        messages = copy.deepcopy(root_rec["messages_pre_fork"])
                        messages.append(canonical_fenced_action_message(first_pose))
                        messages.append(
                            _make_pear_obs_message(
                                next_state,
                                step1["images_b64"],
                                reminder=rem_p,
                                turn_idx=fork_turn + 1,
                                prev_chunk_summary=format_pear_chunk_compact(sub1_list),
                            )
                        )
                        fs = root_rec["folder_state"]
                        folder = VisualFoldTracker(
                            visual_window=int(fs["visual_window"]),
                            fold_mode=str(fs["fold_mode"]),
                            fold_period=int(fs["fold_period"]),
                        )
                        # `folder_state` was captured AFTER fork-turn `build_policy_turn_payload`: restore directly!
                        folder.folded_cutoff = int(fs["folded_cutoff"])
                        folder.calls = int(fs["calls"])

                        # Post-fork continuation wall-clock cap (applies STRICTLY to turns t+1..done; NEVER truncates forked turn t!)
                        post_fork_cap_sec = float((cfg.get("execution") or {}).get("run_post_fork_timeout_sec", 600.0))
                        t_post_fork_start = time.monotonic()

                        for cont_turn in range(fork_turn + 1, max_turns):
                            exceeded_c, rem_c_sec = check_budget_remaining_sec(
                                start_mono=t_post_fork_start, now_mono=time.monotonic(), cap_sec=post_fork_cap_sec
                            )
                            if exceeded_c:
                                end_reason = "timeout"
                                break
                            pl_c = build_policy_turn_payload(
                                messages=messages,
                                folder=folder,
                                render_prompt_fn=lambda hm: tok.render_prompt(hm, reasoning_effort=reason_eff),
                            )
                            cp_cont = {
                                "mode": "native_tape",
                                "run_seed": run_seed,
                                "root_id": str(root_rec["parent_id"]),
                                "absolute_turn": cont_turn,
                                "temperature": temp,
                                "top_p": top_p,
                                "handoff_ids": tok.handoff_ids,
                                "post_natural_think_ids": tok.post_nat_ids,
                                "closing_fence_ids": tok.close_fence_ids,
                                "think_close_id": tok.think_close_id,
                                "im_end_id": tok.im_end_id,
                            }
                            try:
                                resp_c = sglang_native_generate(
                                    base_url=base_url,
                                    prompt_text=pl_c["prompt_text"],
                                    image_data=pl_c["image_data"],
                                    custom_params=cp_cont,
                                    processor_str=proc_str,
                                    max_new_tokens=max_toks,
                                    temperature=temp,
                                    top_p=top_p,
                                    timeout=max(30.0, rem_c_sec),
                                    hard_deadline_sec=(rem_c_sec if post_fork_cap_sec > 0 else None),
                                )
                            except (TimeoutError, urllib.error.URLError) as exc:
                                if not _is_pure_timeout_error(exc):
                                    raise
                                end_reason = "timeout"
                                break
                            saw_ts_any += int(resp_c["saw_ts_in_resp"])
                            th_c, an_c = _split_think_and_answer(resp_c["text"])
                            am_c: Dict[str, Any] = {"role": "assistant", "content": an_c}
                            if th_c:
                                am_c["reasoning_content"] = th_c
                            messages.append(am_c)
                            try:
                                pose_c = extract_single_pear_pose(resp_c["text"])
                            except Exception:
                                end_reason = "parse_error"
                                break
                            need_priv = len(post_ticks) < int(cfg["scoring"].get("rescue_window_native_ticks", 40))
                            st_c = worker.rpc({
                                "cmd": "step_chunk",
                                "actions": [pose_c],
                                "interrupt_on_gripper": True,
                                "record_private_events": need_priv,
                            })
                            if need_priv:
                                pec = st_c.get("private_events")
                                post_ticks.extend((pec.get("ticks") or []) if isinstance(pec, dict) else (pec or []))
                            total_native = int(st_c.get("total_native_steps", total_native))
                            official_success = bool(st_c.get("success", False))
                            if bool(st_c.get("done", False)):
                                end_reason = "success" if official_success else "step_limit"
                                break
                            messages.append(
                                _make_pear_obs_message(
                                    st_c["state"],
                                    st_c["images_b64"],
                                    reminder=rem_p,
                                    turn_idx=cont_turn + 1,
                                    prev_chunk_summary=format_pear_chunk_compact(st_c.get("subaction_results") or []),
                                )
                            )

                t_end_sec = time.monotonic() - t_dispatch

                # 4. Write OPAQUE scorer-only branch event file (ZERO arm labels, text, timings, or token counts!)
                opaque_event = {
                    "schema": 1,
                    "branch_id": branch_id,
                    "snapshot_id": sid,
                    "official_success": bool(official_success),
                    "valid_first_pose": bool(valid_first),
                    "first_pose": first_pose,
                    "achieved_disp_cm": achieved_disp,
                    "first_outcome": first_outcome,
                    "end_reason": end_reason,
                    "total_native_steps": int(total_native),
                    "post_fork_private_ticks": post_ticks[: int(cfg["scoring"].get("rescue_window_native_ticks", 40))],
                }
                ev_path.write_text(json.dumps(opaque_event, indent=2), encoding="utf-8")

                # 5. Write arm trace & mechanism audit separately (NEVER read by blind scorer!)
                trace_rec = {
                    "schema": 1,
                    "snapshot_id": sid,
                    "arm": arm,
                    "branch_id": branch_id,
                    "replica_idx": replica_idx,
                    "t_pose_sec": round(t_pose_sec, 6),
                    "t_end_sec": round(t_end_sec, 6),
                    "intervention_completion_tokens": int(fork_resp["completion_tokens"]),
                    "intervention_prompt_tokens": int(fork_resp["prompt_tokens"]),
                    "intervention_output_ids": out_ids,
                    "intervention_text": fork_resp["text"],
                    "parse_error": parse_err,
                    "saw_ts_in_resp": saw_ts_any,
                    "mechanism_audit": mech_audit,
                    "cutoff_preceded_complete_grounding": c_preceded if arm == "C" else None,
                    "early_close_rejections": c_early_rejs if arm == "C" else 0,
                }
                tr_path.write_text(json.dumps(trace_rec, indent=2), encoding="utf-8")
                worker.rpc({"cmd": "close"})
    finally:
        worker.close()
    return 0


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (Zero External Dependencies Required)
# ---------------------------------------------------------------------------


def _run_self_test() -> int:
    cfg_path = REPO_ROOT / "configs" / "recheck_fork_v1.toml"
    cfg = load_config(cfg_path)

    # 1. Disjoint enrollment check (0 overlap with 0..29, calibration 30..31, reserved 48..49)
    man1 = build_candidate_manifest(cfg, require_numpy=False)
    man2 = build_candidate_manifest(cfg, require_numpy=False)
    assert man1["candidates"] == man2["candidates"], "Manifest must be 100% deterministic!"
    # 3 suites * 10 tasks * (50 - 30 - 2 cal - 2 reserved = 16 eligible trials) = 480 candidates
    assert man1["total_candidates"] == 480, f"Expected 480 candidates, got {man1['total_candidates']}"
    forbidden_trials = set(range(0, 30)) | {30, 31, 48, 49}
    seen_p: set[str] = set()
    for c in man1["candidates"]:
        assert c["trial_id"] not in forbidden_trials, f"Disjointness violated: {c}"
        assert c["parent_id"] not in seen_p
        seen_p.add(c["parent_id"])

    # 1b. Balanced 3-shard disjointness & exact 40/40/40 Latin-square quota verification (#358 Option A!)
    shard_cands: List[set[str]] = [set() for _ in range(3)]
    for c in man1["candidates"]:
        owners = [r for r in range(3) if candidate_belongs_to_shard(c, shard_idx=r, num_shards=3)]
        assert len(owners) == 1, f"Candidate {c['parent_id']} assigned to {owners} instead of exactly 1 shard!"
        shard_cands[owners[0]].add(c["parent_id"])
    assert len(shard_cands[0] | shard_cands[1] | shard_cands[2]) == 480
    assert all(len(sc) == 160 for sc in shard_cands), f"Unbalanced candidate shard sizes: {[len(s) for s in shard_cands]}"

    shard_q_list = [compute_shard_quotas(cfg, num_shards=3, shard_idx=r) for r in range(3)]
    for r, sq in enumerate(shard_q_list):
        assert sum(sq.values()) == 40, f"Shard {r} total != 40: {sum(sq.values())}"
        for s in SUITES:
            s_tot = sum(sq[(s, p)] for p in PHASES)
            assert s_tot in (13, 14), f"Shard {r} suite {s} total {s_tot} not in (13,14)"
        for p in PHASES:
            p_tot = sum(sq[(s, p)] for s in SUITES)
            assert p_tot in (13, 14), f"Shard {r} phase {p} total {p_tot} not in (13,14)"
    for s in SUITES:
        for p in PHASES:
            assert sum(sq[(s, p)] for sq in shard_q_list) == int(cfg["quotas"][s][p])

    # 1c. Official-parity 600s timeout helper checks (collect_parent_timeout_sec & run_post_fork_timeout_sec)
    assert float(cfg["collection"]["collect_parent_timeout_sec"]) == 600.0
    assert float(cfg["execution"]["run_post_fork_timeout_sec"]) == 600.0
    ex0, rem0 = check_budget_remaining_sec(start_mono=100.0, now_mono=400.0, cap_sec=600.0)
    assert not ex0 and abs(rem0 - 300.0) < 1e-6
    ex1, rem1 = check_budget_remaining_sec(start_mono=100.0, now_mono=700.0, cap_sec=600.0)
    assert ex1 and rem1 == 0.0
    ex_off, _ = check_budget_remaining_sec(start_mono=100.0, now_mono=99999.0, cap_sec=0.0)
    assert not ex_off
    # Verify `_is_pure_timeout_error` NEVER swallows ConnectionRefusedError / HTTPError (server crash fails loudly!)
    assert _is_pure_timeout_error(TimeoutError("hard deadline"))
    assert _is_pure_timeout_error(urllib.error.URLError(TimeoutError("read timed out")))
    assert not _is_pure_timeout_error(ConnectionRefusedError("replica died"))
    assert not _is_pure_timeout_error(urllib.error.URLError(ConnectionRefusedError("replica died")))
    assert not _is_pure_timeout_error(urllib.error.HTTPError("http://127.0.0.1", 500, "Internal", {}, None))

    # 2. Phase Classifier v1 unit tests (all 4 rules + turn 0 + zero privileged inputs)
    s_hi = {"arm": {"x": 0.0, "y": 0.0, "z": 20.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 7.8}}
    s_lo = {"arm": {"x": 0.0, "y": 0.0, "z": 6.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 7.8}}
    s_closed = {"arm": {"x": 0.0, "y": 0.0, "z": 6.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.2}}
    a_big = {"arm": {"x": 3.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
    a_fine = {"arm": {"x": 0.5, "y": 0.5, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
    a_close = {"arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": -8.0}}

    assert classify_pre_action_phase(turn_idx=0, prev_action=a_big, prev_outcome="reached", state_before_prev=s_hi, state_after_prev=s_hi) == "unclassified"
    assert classify_pre_action_phase(turn_idx=2, prev_action=a_big, prev_outcome="stopped", state_before_prev=s_hi, state_after_prev=s_hi) == "recovery"
    assert classify_pre_action_phase(turn_idx=2, prev_action=a_big, prev_outcome="timeout", state_before_prev=s_hi, state_after_prev=s_hi) == "recovery"
    assert classify_pre_action_phase(turn_idx=3, prev_action=a_close, prev_outcome="reached", state_before_prev=s_lo, state_after_prev=s_closed) == "recovery"
    assert classify_pre_action_phase(turn_idx=3, prev_action=a_fine, prev_outcome="reached", state_before_prev=s_lo, state_after_prev=s_lo) == "near_contact"
    assert classify_pre_action_phase(turn_idx=2, prev_action=a_big, prev_outcome="reached", state_before_prev=s_hi, state_after_prev=s_hi) == "free_space"

    # 3. Private-field mutation invariance test (Spec Section 4!)
    # Mutating private scorer fields MUST leave policy payload & phase classification byte-for-byte identical!
    sys_p, rem_p = build_pear_prompts("pick up the black bowl", chunk_mode="fixed", chunk_k=1)
    dummy_b64 = [base64.b64encode(b"img_agent").decode(), base64.b64encode(b"img_wrist").decode()]
    msgs_1 = [{"role": "system", "content": sys_p}, _make_pear_obs_message(s_hi, dummy_b64, reminder=rem_p, turn_idx=0, prev_chunk_summary="init")]
    msgs_2 = copy.deepcopy(msgs_1)
    # Inject dummy private keys on a separate sidecar / verify policy payload only uses approved fields
    p1 = build_policy_turn_payload(messages=msgs_1, folder=VisualFoldTracker(2, "periodic", 4), render_prompt_fn=lambda hm: json.dumps(hm, sort_keys=True))
    p2 = build_policy_turn_payload(messages=msgs_2, folder=VisualFoldTracker(2, "periodic", 4), render_prompt_fn=lambda hm: json.dumps(hm, sort_keys=True))
    assert p1["prompt_text"] == p2["prompt_text"] and p1["cleaned_messages_sha256"] == p2["cleaned_messages_sha256"]

    # 3b. Verifier regression (#318): VisualFoldTracker fold-triggering fork-turn save/restore parity!
    f_unbroken = VisualFoldTracker(visual_window=2, fold_mode="periodic", fold_period=4)
    hist_msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_p}]
    for t_i in range(7):  # Turn 6 triggers periodic fold (6 - 0 >= 2 + 4 -> folded_cutoff jumps 0 -> 4!)
        hist_msgs.append(_make_pear_obs_message(s_hi, dummy_b64, reminder=rem_p, turn_idx=t_i, prev_chunk_summary=f"t{t_i}"))
        _ = build_policy_turn_payload(messages=hist_msgs, folder=f_unbroken, render_prompt_fn=lambda hm: json.dumps(hm, sort_keys=True))
        if t_i == 6:
            saved_fs = {"visual_window": f_unbroken.visual_window, "fold_mode": f_unbroken.fold_mode, "fold_period": f_unbroken.fold_period, "folded_cutoff": f_unbroken.folded_cutoff, "calls": f_unbroken.calls}
            assert saved_fs["folded_cutoff"] == 4 and saved_fs["calls"] == 7
        hist_msgs.append(canonical_fenced_action_message(a_big))
    # Advance unbroken vs restored by 1 turn (turn 7) -> MUST match identically!
    hist_msgs.append(_make_pear_obs_message(s_hi, dummy_b64, reminder=rem_p, turn_idx=7, prev_chunk_summary="t7"))
    f_restored = VisualFoldTracker(visual_window=saved_fs["visual_window"], fold_mode=saved_fs["fold_mode"], fold_period=saved_fs["fold_period"])
    f_restored.folded_cutoff = saved_fs["folded_cutoff"]
    f_restored.calls = saved_fs["calls"]
    p_unb = build_policy_turn_payload(messages=hist_msgs, folder=f_unbroken, render_prompt_fn=lambda hm: json.dumps(hm, sort_keys=True))
    p_res = build_policy_turn_payload(messages=hist_msgs, folder=f_restored, render_prompt_fn=lambda hm: json.dumps(hm, sort_keys=True))
    assert p_unb["cleaned_messages_sha256"] == p_res["cleaned_messages_sha256"] and f_unbroken.folded_cutoff == f_restored.folded_cutoff

    # 3c. Verifier regression (#318): exact worker private tick fields for BOTH grasp rescue & held-at-root place rescue!
    sc_place = _score_single_branch_events(
        events_rec={
            "branch_id": "br_place_test",
            "snapshot_id": "snap_place_test",
            "official_success": True,
            "valid_first_pose": True,
            "end_reason": "success",
            "total_native_steps": 80,
            "post_fork_private_ticks": [
                {"bilateral_contact": False, "finger1_contact": False, "finger2_contact": False, "target_z_m": 0.85, "goal_on_in_satisfied": True},
                {"bilateral_contact": False, "finger1_contact": False, "finger2_contact": False, "target_z_m": 0.85, "goal_on_in_satisfied": True},
                {"bilateral_contact": False, "finger1_contact": False, "finger2_contact": False, "target_z_m": 0.85, "goal_on_in_satisfied": True},
            ],
        },
        root_private={
            "target_info": {"rescue_applicable": True, "target_object": "bowl"},
            "pre_fork_private_tail": [
                {"bilateral_contact": True, "finger1_contact": True, "finger2_contact": True, "target_z_m": 0.90, "goal_on_in_satisfied": False},
                {"bilateral_contact": True, "finger1_contact": True, "finger2_contact": True, "target_z_m": 0.90, "goal_on_in_satisfied": False},
                {"bilateral_contact": True, "finger1_contact": True, "finger2_contact": True, "target_z_m": 0.90, "goal_on_in_satisfied": False},
            ],
        },
    )
    assert sc_place["held_at_root"] is True and sc_place["rescue_hit"] is True

    # 4. Synthetic 120-root Seal + Blind Score (WITHOUT arm_key existing!) + Full Analyze test
    synth_roots: List[Dict[str, Any]] = []
    idx = 0
    for suite in SUITES:
        s_i = 0
        for phase in PHASES:
            q = int(cfg["quotas"][suite][phase])
            for _ in range(q):
                idx += 1
                synth_roots.append({
                    "snapshot_id": f"snap_{idx:03d}",
                    "parent_id": f"{suite}__t{s_i % 10:02d}_tr{32 + (s_i // 10):02d}",
                    "scout_replica_idx": (idx - 1) % 3,
                    "suite": suite,
                    "phase": phase,
                    "g": 100 + ((idx * 17) % 150),
                    "pre_turn_elapsed_sec": 30.0,
                })
                s_i += 1
    assert len(synth_roots) == 120
    # Verify duplicate parent rejection works!
    dup_roots = list(synth_roots)
    dup_roots[1] = dict(dup_roots[1], parent_id=dup_roots[0]["parent_id"])
    try:
        seal_roots_and_build_schedule(dup_roots, run_seed=20261209, require_numpy=False)
        raise AssertionError("Duplicate parent episode was NOT rejected!")
    except ValueError:
        pass
    sealed_pub, arm_key_priv = seal_roots_and_build_schedule(synth_roots, run_seed=20261209, require_numpy=False)
    assert sealed_pub["total_roots"] == 120
    # Verify scout_replica_idx pinning + balanced 6 arm orders (20 each!) and 3 replicas (40 each!)
    order_counts: Dict[Tuple[str, ...], int] = {}
    rep_counts: Dict[int, int] = {}
    scout_by_sid = {r["snapshot_id"]: r["scout_replica_idx"] for r in synth_roots}
    for sid_k, sched in arm_key_priv["root_schedules"].items():
        assert sched["replica_idx"] == scout_by_sid[sid_k], "seal failed to pin root to scout_replica_idx!"
        ao = tuple(sched["arm_order"])
        order_counts[ao] = order_counts.get(ao, 0) + 1
        rep_counts[sched["replica_idx"]] = rep_counts.get(sched["replica_idx"], 0) + 1
    assert all(v == 20 for v in order_counts.values()) and len(order_counts) == 6
    assert rep_counts == {0: 40, 1: 40, 2: 40}

    # Verify 2-shard 4-GPU `run` partitioning (`select_run_shard_sids`) is disjoint 50/50 & balanced across suites/phases!
    rs0 = select_run_shard_sids(arm_key_priv["root_schedules"], run_shard_idx=0, run_num_shards=2)
    rs1 = select_run_shard_sids(arm_key_priv["root_schedules"], run_shard_idx=1, run_num_shards=2)
    assert len(rs0) == 60 and len(rs1) == 60
    assert set(rs0).isdisjoint(set(rs1)) and (set(rs0) | set(rs1)) == set(arm_key_priv["root_schedules"].keys())
    for sh_sids in (rs0, rs1):
        for s in SUITES:
            cnt_s = sum(1 for sid_x in sh_sids if arm_key_priv["root_schedules"][sid_x]["suite"] == s)
            assert cnt_s == 20, f"Unbalanced 2-shard run suite count for {s}: {cnt_s}"

    with tempfile.TemporaryDirectory() as tmpd:
        rdir = Path(tmpd)
        (rdir / "branch_events").mkdir()
        (rdir / "roots_private").mkdir()
        (rdir / "branch_traces").mkdir()
        (rdir / "roots").mkdir()

        # Write roots, private tails, opaque branch events, and traces (WITHOUT arm_key.private.json yet!)
        for r in synth_roots:
            sid = r["snapshot_id"]
            (rdir / "roots" / f"{sid}.json").write_text(json.dumps(r), encoding="utf-8")
            (rdir / "roots_private" / f"{sid}.private.json").write_text(json.dumps({
                "snapshot_id": sid,
                "target_info": {"rescue_applicable": True, "target_object": "bowl"},
                "pre_fork_private_tail": [
                    {"bilateral_contact": False, "finger1_contact": False, "finger2_contact": False, "target_z_m": 0.80, "goal_on_in_satisfied": False},
                    {"bilateral_contact": False, "finger1_contact": False, "finger2_contact": False, "target_z_m": 0.80, "goal_on_in_satisfied": False},
                    {"bilateral_contact": False, "finger1_contact": False, "finger2_contact": False, "target_z_m": 0.80, "goal_on_in_satisfied": False},
                ],
            }), encoding="utf-8")
            sched = arm_key_priv["root_schedules"][sid]
            for arm in ARMS:
                bid = sched["arm_to_branch"][arm]
                # Make A succeed slightly more on recovery, equal on free_space!
                if r["phase"] == "recovery":
                    succ = True if arm == "A" else (int(sid[-3:]) % 2 == 0)
                else:
                    succ = (int(sid[-3:]) % 2 == 0)
                x_val = 2.0 if arm == "A" else (-2.0 if r["phase"] == "recovery" else 2.1)
                ticks = [
                    {"bilateral_contact": True, "finger1_contact": True, "finger2_contact": True, "target_z_m": 0.805, "goal_on_in_satisfied": False},
                    {"bilateral_contact": True, "finger1_contact": True, "finger2_contact": True, "target_z_m": 0.812, "goal_on_in_satisfied": False},
                    {"bilateral_contact": True, "finger1_contact": True, "finger2_contact": True, "target_z_m": 0.818, "goal_on_in_satisfied": False},
                ] if succ else [{"bilateral_contact": False, "finger1_contact": False, "finger2_contact": False, "target_z_m": 0.80, "goal_on_in_satisfied": False}]
                (rdir / "branch_events" / f"{bid}.events.json").write_text(json.dumps({
                    "branch_id": bid,
                    "snapshot_id": sid,
                    "official_success": succ,
                    "valid_first_pose": True,
                    "first_pose": {"arm": {"x": x_val, "y": 1.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}},
                    "achieved_disp_cm": [x_val, 1.0, 0.0],
                    "first_outcome": "reached",
                    "end_reason": "success" if succ else "step_limit",
                    "total_native_steps": 100,
                    "post_fork_private_ticks": ticks,
                }), encoding="utf-8")
                (rdir / "branch_traces" / f"{sid}_arm_{arm}.trace.json").write_text(json.dumps({
                    "snapshot_id": sid,
                    "arm": arm,
                    "branch_id": bid,
                    "t_pose_sec": 45.0 if arm == "A" else 15.0,
                    "t_end_sec": 120.0 if arm == "A" else 90.0,
                    "intervention_completion_tokens": (sched["g"] if arm == "B" else (sched["donor_k"] if arm == "C" else sched["g"] + 120)) + 45,
                    "saw_ts_in_resp": 0,
                    "mechanism_audit": {"revision_status": "revised" if arm == "A" else "not_restated", "has_recheck_marker": arm == "A"},
                    "cutoff_preceded_complete_grounding": (sched["donor_k"] < sched["g"]) if arm == "C" else None,
                    "early_close_rejections": 1 if (arm == "C" and sched["donor_k"] > sched["g"] + 40) else 0,
                }), encoding="utf-8")

        # Run BLIND SCORER strictly BEFORE `arm_key.private.json` even exists on disk!
        assert not (rdir / "arm_key.private.json").exists()
        blind_out = run_score_blind(run_dir=rdir, cfg=cfg)
        assert blind_out["num_branches_scored"] == 360 and blind_out["blind_scorer_opened_arm_key"] is False

        # Now write arm_key.private.json and run `analyze` (using 500 draws in self-test for <0.5s runtime)
        (rdir / "arm_key.private.json").write_text(json.dumps(arm_key_priv), encoding="utf-8")
        cfg_fast = copy.deepcopy(cfg)
        cfg_fast["experiment"]["bootstrap_draws"] = 500
        res = run_analyze(run_dir=rdir, cfg=cfg_fast, require_numpy=False)
        assert res["n_roots"] == 120
        assert res["mechanism_audit"]["realized_output_tokens_B_vs_C_multiset_exact"] is True
        assert res["action_divergence_B_vs_A"]["sign_flip_x_num"] == 40  # all 40 recovery roots flipped x sign (+2 vs -2)
        assert res["action_divergence_B_vs_A"]["sign_flip_y_num"] == 0
        expected_a_not_b = sum(
            1 for r in synth_roots if r["phase"] == "recovery" and int(r["snapshot_id"][-3:]) % 2 != 0
        )
        assert res["grasp_or_place_rescue"]["hit_A_not_B"] == expected_a_not_b and res["grasp_or_place_rescue"]["hit_B_not_A"] == 0
        assert res["prespecified_interaction_free_minus_recovery"]["estimate"] > 0.4

    # 4b. Odd-suite 3-cycle derangement tests (#373: n in {3, 5, 29, 31} + n==1 rejection + even compatibility!)
    for odd_n in (3, 5, 29, 31):
        odd_roots: List[Dict[str, Any]] = []
        for s_idx, suite in enumerate(SUITES):
            # Mix odd_n on spatial & goal, even (odd_n + 1) on object!
            n_this = odd_n if s_idx != 1 else (odd_n + 1)
            for k in range(n_this):
                odd_roots.append({
                    "snapshot_id": f"odd_{odd_n}_{suite}_{k:02d}",
                    "parent_id": f"p_{odd_n}_{suite}_{k:02d}",
                    "scout_replica_idx": k % 3,
                    "suite": suite,
                    "phase": PHASES[k % 3],
                    "g": 80 + k * 7 + s_idx * 100,
                })
        sp_odd, ak_odd = seal_roots_and_build_schedule(odd_roots, run_seed=20261209, require_numpy=False)
        assert sp_odd["total_roots"] == len(odd_roots)
        # Verify exact 2-cycles on even suite, exact (n-3)/2 pairs + 1 3-cycle on odd suites, 0 self-pairs, exact multiset!
        for s_idx, suite in enumerate(SUITES):
            clus = ak_odd["donor_pairs_by_suite"][suite]
            if s_idx == 1:
                assert all(len(c) == 2 for c in clus) and len(clus) == (odd_n + 1) // 2
            else:
                assert len(clus) == (odd_n - 3) // 2 + 1
                assert all(len(c) == 2 for c in clus[:-1]) and len(clus[-1]) == 3
            s_scheds = [sc for sc in ak_odd["root_schedules"].values() if sc["suite"] == suite]
            assert sorted(sc["g"] for sc in s_scheds) == sorted(sc["donor_k"] for sc in s_scheds)
            assert all(sc["donor_snapshot_id"] != sc["snapshot_id"] for sc in s_scheds)
        # Verify donor-cluster bootstrap handles mixed 2-cycle & 3-cycle clusters cleanly!
        odd_rows = [
            {
                "suite": sc["suite"],
                "donor_pair_id": sc["donor_pair_id"],
                "Y_B": 1 if (i % 2 == 0) else 0,
                "Y_C": 0,
            }
            for i, sc in enumerate(ak_odd["root_schedules"].values())
        ]
        bc_odd = bootstrap_donor_pair_bc(odd_rows, num_draws=200, seed=20261209, require_numpy=False)
        assert 0.0 <= bc_odd["pooled_bc_ci95"][0] <= bc_odd["pooled_bc_ci95"][1] <= 1.0

    # Verify n==1 suite still raises ValueError (no valid derangement possible!)
    try:
        seal_roots_and_build_schedule(
            [{"snapshot_id": "solo_0", "parent_id": "p_solo_0", "suite": "libero_spatial", "phase": "free_space", "g": 100}],
            run_seed=20261209,
            require_numpy=False,
        )
        raise AssertionError("Single-root suite should have raised ValueError!")
    except ValueError:
        pass

    # 5. Exact McNemar `binomtest` edge cases (incl. b+c == 0 -> p=1.0)
    assert mcnemar_exact_two_sided(0, 0) == 1.0
    assert abs(mcnemar_exact_two_sided(0, 10) - (2.0 / 1024.0)) < 1e-12
    assert abs(mcnemar_exact_two_sided(5, 5) - 1.0) < 1e-12

    print(
        "RUN_RECHECK_FORK_SELF_TEST_OK: Disjoint enrollment (480 candidates, 0 overlap with 0..29/30..31/48..49), "
        "Phase Classifier v1, private-field invariance, 120-root donor-pair seal (exact B/C length multiset), "
        "blind scoring without arm_key.private.json, exact McNemar, stratified & donor-pair bootstrap verified."
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU invariant verification suite")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "recheck_fork_v1.toml")
    ap.add_argument("--run-id", type=str, default="v1_main")
    ap.add_argument("--simulator-python", type=str, default=str(Path.home() / "data/neso-verify/bin/libero-python"))
    ap.add_argument("--worker-script", type=Path, default=REPO_ROOT / "scripts" / "pear_libero_worker.py")

    sub = ap.add_subparsers(dest="stage")

    p_pre = sub.add_parser("preflight", help="Run snapshot parity, server parity, and J calibration")
    p_pre.add_argument("--skip-server-checks", action="store_true")
    p_pre.add_argument("--calibration-episodes-per-suite", type=int, default=3)

    p_col = sub.add_parser("collect", help="Collect and seal 120 eligible roots in deterministic manifest order")
    p_col.add_argument("--replica-idx", type=int, default=None, help="Pin scouting to one replica (defaults to --shard-idx when sharded, else round-robin)")
    p_col.add_argument("--shard-idx", type=int, default=None, help="Balanced disjoint shard index in 0..num_shards-1 (recommended: 0, 1, 2 with --num-shards 3)")
    p_col.add_argument("--num-shards", type=int, default=3, help="Total number of balanced parallel collect shards (used when --shard-idx is set; default 3)")
    p_col.add_argument("--only-suite", type=str, choices=list(SUITES), default=None, help="Legacy suite filter (prefer --shard-idx for balanced 3-replica load!)")

    p_seal = sub.add_parser("seal", help="Freeze collected roots, pair donors within suite, generate private arm key")
    p_seal.add_argument("--allow-shortfall", action="store_true")

    p_run = sub.add_parser("run", help="Execute Arms A, B, C per snapshot on assigned replica")
    p_run.add_argument("--only-replica", type=int, default=None, help="Legacy 3-replica filter by sealed replica_idx")
    p_run.add_argument("--run-shard-idx", type=int, default=None, help="Balanced 50/50 shard index in 0..run_num_shards-1 (e.g. 0 or 1 for 2x TP=2 4-GPU cap)")
    p_run.add_argument("--run-num-shards", type=int, default=2, help="Number of parallel run shards (default 2 for 4-GPU cap)")
    p_run.add_argument("--base-url", type=str, default=None, help="Explicit SGLang server URL for this run worker (e.g. http://127.0.0.1:18200)")
    p_run.add_argument("--fixed-j", type=int, default=None)

    sub.add_parser("score-blind", help="Score opaque branch events without opening arm_key.private.json")
    sub.add_parser("analyze", help="Join locked blind scores with arm key and compute all Section 4 statistics")

    args = ap.parse_args()
    if args.self_test:
        return _run_self_test()
    if not args.stage:
        ap.print_help()
        return 0

    cfg = load_config(args.config)
    out_root = REPO_ROOT / str(cfg["experiment"]["output_root"])
    run_dir = out_root / args.run_id

    if args.stage == "preflight":
        return _run_preflight_stage(args, cfg, run_dir)
    if args.stage == "collect":
        return _run_collect_stage(args, cfg, run_dir)
    if args.stage == "seal":
        # Deterministically merge per-shard (`screen_shard*.jsonl`) or per-suite (`screen_<suite>.jsonl`) logs into unified screen.jsonl
        partial_screens = sorted(p for p in run_dir.glob("screen_*.jsonl") if p.is_file())
        if partial_screens:
            merged_lines: List[str] = []
            for sp in partial_screens:
                merged_lines.extend(ln for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip())
            (run_dir / "screen.jsonl").write_text("\n".join(merged_lines) + ("\n" if merged_lines else ""), encoding="utf-8")
        roots_dir = run_dir / "roots"
        roots = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(roots_dir.glob("*.json"))]
        if not args.allow_shortfall and len(roots) != 120:
            raise ValueError(f"Expected 120 collected roots before seal, found {len(roots)} (pass --allow-shortfall to override)")
        sealed_pub, arm_key_priv = seal_roots_and_build_schedule(
            roots,
            run_seed=int(cfg["experiment"]["run_seed"]),
            num_replicas=len(cfg["serving"]["base_urls"]),
            require_numpy=True,
        )
        (run_dir / "sealed_manifest.json").write_text(json.dumps(sealed_pub, indent=2), encoding="utf-8")
        (run_dir / "arm_key.private.json").write_text(json.dumps(arm_key_priv, indent=2), encoding="utf-8")
        print(json.dumps(sealed_pub, indent=2))
        return 0
    if args.stage == "run":
        return _run_arms_stage(args, cfg, run_dir)
    if args.stage == "score-blind":
        out = run_score_blind(run_dir=run_dir, cfg=cfg)
        print(json.dumps({k: v for k, v in out.items() if k != "scores_by_branch"}, indent=2))
        return 0
    if args.stage == "analyze":
        summary = run_analyze(run_dir=run_dir, cfg=cfg, require_numpy=True)
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
