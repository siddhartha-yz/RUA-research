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
import random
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
from train_pear27b_fsdp2_lora import (
    STRICT_ORACLE_LEAK_RE,
    count_oracle_leaks_in_messages,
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
ORACLE_TERM_RE = STRICT_ORACLE_LEAK_RE
HAS_X_OFFSET_RE = re.compile(r"\bx[_ ]?offset\b|\bdelta[_ ]?x\b|\bΔx\b", re.IGNORECASE)
HAS_Y_OFFSET_RE = re.compile(r"\by[_ ]?offset\b|\bdelta[_ ]?y\b|\bΔy\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Grounded CoT v3 deterministic pure-Python selection & quality audit rules
# ---------------------------------------------------------------------------
V3_CUT_RE = re.compile(
    r"\b(?:hm+|wait(?!\s+(?:for|until)\b)|actually|hold on|on second thought|"
    r"(?:double|sanity)[ -]?check|"
    r"re[- ]?(?:check|think|calculat\w*|comput\w*|estimat\w*|verify)|"
    r"let me (?:check|verify|revisit|redo (?:it|this)|re-?evaluate)(?: again)?|"
    r"(?:let me |let's )?(?:look|think) (?:at.{0,35} )?(?:again|more carefully))\b",
    re.IGNORECASE,
)
V3_BOILER_RE = re.compile(
    r"^(?:let me understand|(?:the )?task(?:\s*:|\s+(?:is|says|asks)\b)|"
    r"(?:my|our) (?:task|goal) is|(?:i need to |let's )(?:find|identify) the\b)|"
    r"robot(?:'s)? base is at the top|[+]x points toward|[+]y points (?:toward|to)|"
    r"when the gripper points straight down|with the gripper pointing straight down at yaw",
    re.IGNORECASE,
)
V3_META_RE = re.compile(
    r"\b(?:episode|completion (?:condition|check)|success (?:condition|check)|"
    r"task (?:check|is(?:n't| not| still)? (?:yet )?(?:in)?complete|should be complete)|"
    r"simulator)\b",
    re.IGNORECASE,
)
V3_OFFNAME_RE = re.compile(
    r"\b(?:[xy][ _-]?offset|offset[ _-]?[xy]|delta[ _-]?[xy]|Δ[xy])\b",
    re.IGNORECASE,
)
V3_OFFNAME_X_RE = re.compile(r"\b(?:x[ _-]?offset|offset[ _-]?x|delta[ _-]?x|Δx)\b", re.IGNORECASE)
V3_OFFNAME_Y_RE = re.compile(r"\b(?:y[ _-]?offset|offset[ _-]?y|delta[ _-]?y|Δy)\b", re.IGNORECASE)


def _v3_numeric_axis_re(axis: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<!\w)(?:{axis}[ _-]?offset|offset[ _-]?{axis}|delta[ _-]?{axis}|Δ{axis})"
        rf"\b(?: relative to (?:the )?center)?\s*(?:[:=≈~+−-]|is\b|of\b|\d)"
        rf"[^;!?\n]{{0,64}}?\d|(?<!\w){axis}[ _-]?offset\s+[+−-]?\d",
        re.IGNORECASE,
    )


V3_NUMERIC_X_RE = _v3_numeric_axis_re("x")
V3_NUMERIC_Y_RE = _v3_numeric_axis_re("y")
V3_SHORT_X_RE = re.compile(r"(?<![\w+−-])x\s*(?:[:=≈~]\s*[≈~+−-]?\s*|[+−-]\s*[≈~]?\s*)\d", re.IGNORECASE)
V3_SHORT_Y_RE = re.compile(r"(?<![\w+−-])y\s*(?:[:=≈~]\s*[≈~+−-]?\s*|[+−-]\s*[≈~]?\s*)\d", re.IGNORECASE)
V3_SHORT_EXCL_RE = re.compile(r"\b(?:target|current|position|move|command)\b", re.IGNORECASE)
V3_SHORT_MATH_RE = re.compile(r"(?:\boffset\b|\btan\b|\bpinhole\b|[*/×])", re.IGNORECASE)
V3_CM_RE = re.compile(r"\bcm\b", re.IGNORECASE)
V3_UV_RE = re.compile(r"\(\s*[~≈]?(\d{1,3}(?:\.\d+)?)\s*,\s*[~≈]?(\d{1,3}(?:\.\d+)?)\s*\)")
V3_POSE3_RE = re.compile(r"\(\s*[+−-]?\d+(?:\.\d+)?\s*,\s*[+−-]?\d+(?:\.\d+)?\s*,\s*[+−-]?\d+(?:\.\d+)?\s*\)")
V3_HISTORY_RE = re.compile(r"\b(?:previous(?:ly)?|earlier|first (?:image|view|wrist)|at that time)\b", re.IGNORECASE)
V3_RESET_RE = re.compile(
    r"\b(?:previous(?:ly)?|earlier|first (?:image|view|wrist)|at that time|"
    r"instead|different|wrong|new (?:scale|target)|re[- ]?(?:calculat\w*|comput\w*)|"
    r"focal|fov|depth|scale|agentview)\b",
    re.IGNORECASE,
)
V3_SPATIAL_REL_RE = re.compile(
    r"\b(?:left|right|upper|lower|top|bottom|above|below|under|beside|inside|between|"
    r"near|next to|center(?:ed)?|centre|behind|in front|on top|on (?:it|the|a)|aligned|"
    r"overhead|touching|against)\b",
    re.IGNORECASE,
)
V3_GENERIC_TABLE_RE = re.compile(r"\btable\s+with\s+(?:several|various|multiple)\s+objects\b", re.IGNORECASE)
V3_RAW_PLAN_RE = re.compile(
    r"^\s*(?:so\s+)?(?:let'?s\s+(?:do|try|move|descend|lift|close|open|grasp|release|rotate|turn|push|pull|align)|"
    r"i(?:'ll|\s+will|\s+should)\s+(?:do|try|move|descend|lift|close|open|grasp|release|rotate|turn|push|pull)|"
    r"we\s+(?:should|can|will)\s+(?:do|try|move|descend|lift|close|open|grasp|release|rotate|turn|push|pull)|"
    r"command\s*:|action\s*:|move\s+(?:the\s+)?(?:gripper|arm)\b)",
    re.IGNORECASE,
)
V4_SCALE_OR_CALC_RE = re.compile(
    r"(?:\bcm/px\b|\bscale\b|\bfov\b|\btan\b|\bpinhole\b|[0-9.]+\s*[*×/]\s*[0-9.]+|\bpx\b|\bpixels?\b|\bcm\b)",
    re.IGNORECASE,
)
V3_ARITH_CONT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:(?:px|cm)\s*)?[*×/]", re.IGNORECASE)
V3_TAIL_END_RE = re.compile(r"""[.!?]["'”’)]*\s*$|\n\s*$""")
V3_CUT_BAD_END_RE = re.compile(r"(?:\.\.\.|:|\b(?:but|or|no|not|and|is|was|it|to|the))$", re.IGNORECASE)
V3_PX_HORIZ_RE = re.compile(
    r"(?:\b(?:left|right)\b[^,;.\n]{0,24}?\d+(?:\.\d+)?\s*(?:px|pixels?)\b|"
    r"\d+(?:\.\d+)?\s*(?:px|pixels?)\b[^,;.\n]{0,24}?\b(?:left|right)\b|"
    r"\b(?:left|right)\s+(?:by\s+)?[~≈+−-]?\d+(?:\.\d+)?\s*(?:px|pixels?)\b)",
    re.IGNORECASE,
)
V3_PX_VERT_RE = re.compile(
    r"(?:\b(?:up|down|above|below)\b[^,;.\n]{0,24}?\d+(?:\.\d+)?\s*(?:px|pixels?)\b|"
    r"\d+(?:\.\d+)?\s*(?:px|pixels?)\b[^,;.\n]{0,24}?\b(?:up|down|above|below)\b|"
    r"\b(?:up|down|above|below)\s+(?:by\s+)?[~≈+−-]?\d+(?:\.\d+)?\s*(?:px|pixels?)\b)",
    re.IGNORECASE,
)
V3_FUNC_ACTION_RE = re.compile(r"\b(?:rotate|yaw|pull|push|slot|handle)\b", re.IGNORECASE)

SUITE_NATIVE_STEP_BUDGETS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

DEFAULT_EXCERPT_CAP_BY_SUITE: dict[str, int] = {
    "libero_spatial": 800,
    "libero_object": 3000,
    "libero_goal": 3000,
    "libero_10": 3000,
}

STRICT_TURN_CAMERA_RE = re.compile(r"^t(\d+)_(agentview|wrist)\.png$", re.IGNORECASE)

CANONICAL_LIBERO_SUITES = frozenset({
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
})


def _parse_nonneg_int(val: Any, field_name: str, ep_dir: Path) -> int:
    """Reject booleans, non-integral floats/strings, and negative indices (e.g. trial_id=-50 indexing state 0!)."""
    if isinstance(val, bool):
        raise ValueError(f"EVAL-SPLIT IDENTITY ERROR: {ep_dir / 'result.json'} has boolean {field_name}={val!r}!")
    if isinstance(val, int):
        parsed = val
    elif isinstance(val, str) and re.fullmatch(r"\d+", val.strip()):
        parsed = int(val.strip())
    else:
        raise ValueError(
            f"EVAL-SPLIT IDENTITY ERROR: {ep_dir / 'result.json'} has non-integral {field_name}={val!r}!"
        )
    if parsed < 0:
        raise ValueError(
            f"EVAL-SPLIT IDENTITY ERROR: {ep_dir / 'result.json'} has negative {field_name}={parsed} (< 0 forbidden)!"
        )
    return parsed


def resolve_canonical_episode_identity(res: dict[str, Any], ep_dir: Path) -> tuple[str, int]:
    """Fail-closed canonical `(suite, init_state)` extraction; rejects missing/unknown suite, negative/non-int or conflicting IDs."""
    raw_suite = res.get("suite")
    if not isinstance(raw_suite, str) or not raw_suite.strip():
        raise ValueError(
            f"EVAL-SPLIT IDENTITY ERROR: {ep_dir / 'result.json'} is missing explicit canonical 'suite' field "
            f"(refusing to guess from parent dir {ep_dir.parent.name!r})!"
        )
    suite = raw_suite.strip()
    if suite not in CANONICAL_LIBERO_SUITES:
        raise ValueError(
            f"EVAL-SPLIT IDENTITY ERROR: {ep_dir / 'result.json'} has unknown suite {suite!r}; "
            f"expected one of {sorted(CANONICAL_LIBERO_SUITES)}!"
        )
    raw_trial = res.get("trial_id")
    raw_init = res.get("init_state")
    if raw_trial is not None and raw_init is not None:
        t_i = _parse_nonneg_int(raw_trial, "trial_id", ep_dir)
        s_i = _parse_nonneg_int(raw_init, "init_state", ep_dir)
        if t_i != s_i:
            raise ValueError(
                f"EVAL-SPLIT IDENTITY ERROR: {ep_dir / 'result.json'} has conflicting trial_id={t_i} vs init_state={s_i}!"
            )
        init_state = t_i
    elif raw_trial is not None:
        init_state = _parse_nonneg_int(raw_trial, "trial_id", ep_dir)
    elif raw_init is not None:
        init_state = _parse_nonneg_int(raw_init, "init_state", ep_dir)
    else:
        raise ValueError(
            f"EVAL-SPLIT IDENTITY ERROR: {ep_dir / 'result.json'} ({suite}) is missing both 'trial_id' and 'init_state'!"
        )
    return suite, init_state

CHUNK_PROFILES: dict[str, dict[str, Any]] = {
    "conservative": {
        "min_disp_cm": 4.0,
        "min_dir_cos": -0.25,
        "near_target_z_cm": None,
    },
    "balanced": {
        "min_disp_cm": 2.0,
        "min_dir_cos": -0.50,
        "near_target_z_cm": 8.0,
    },
}


def resolve_chunk_profile(
    chunk_profile: str,
    *,
    min_disp_cm: float | None = None,
    min_dir_cos: float | None = None,
    near_target_z_cm: float | None = None,
) -> tuple[float, float, float | None]:
    """Resolve effective `(min_disp_cm, min_dir_cos, near_target_z_cm)` from profile + explicit CLI overrides."""
    if chunk_profile not in CHUNK_PROFILES:
        raise ValueError(f"Unknown --chunk-profile={chunk_profile!r}; expected one of {sorted(CHUNK_PROFILES)}")
    base = CHUNK_PROFILES[chunk_profile]
    eff_disp = float(base["min_disp_cm"]) if min_disp_cm is None else float(min_disp_cm)
    eff_cos = float(base["min_dir_cos"]) if min_dir_cos is None else float(min_dir_cos)
    eff_z = base["near_target_z_cm"] if near_target_z_cm is None else (
        None if float(near_target_z_cm) <= 0.0 else float(near_target_z_cm)
    )
    return eff_disp, eff_cos, eff_z


def parse_forbid_eval_splits(spec: str | None) -> dict[str, set[int] | None]:
    """Parse `--forbid-eval-splits` like `libero_spatial:0-4,libero_object:0-2,libero_goal:0-2,libero_10:0-99`.

    Returns `{suite: set_of_forbidden_init_states}` (`None` value means ALL init_states forbidden, e.g. `suite:*`).
    """
    out: dict[str, set[int] | None] = {}
    if not spec or not spec.strip():
        return out
    for item in spec.split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid --forbid-eval-splits entry {tok!r}; expected '<suite>:<lo>-<hi>' or '<suite>:*'")
        suite, rng = tok.split(":", 1)
        suite = suite.strip()
        rng = rng.strip()
        if not suite or not rng:
            raise ValueError(f"Invalid --forbid-eval-splits entry {tok!r}")
        if suite not in CANONICAL_LIBERO_SUITES:
            raise ValueError(
                f"Unknown suite {suite!r} in --forbid-eval-splits; expected one of {sorted(CANONICAL_LIBERO_SUITES)}"
            )
        if rng == "*":
            out[suite] = None
            continue
        cur = out.get(suite)
        if suite in out and cur is None:
            continue
        if cur is None:
            cur = set()
            out[suite] = cur
        if "-" in rng:
            lo_s, hi_s = rng.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid range {rng!r} in --forbid-eval-splits")
            cur.update(range(lo, hi + 1))
        else:
            cur.add(int(rng))
    return out


def _check_eval_split_forbidden(
    suite: str,
    init_state: int | None,
    forbidden_map: dict[str, set[int] | None],
    ep_dir: Path,
) -> None:
    if not forbidden_map or suite not in forbidden_map:
        return
    rule = forbidden_map[suite]
    if rule is None:
        raise ValueError(
            f"EVAL-SPLIT CONTAMINATION VIOLATION: {ep_dir} belongs to fully held-out suite '{suite}'!"
        )
    if init_state is None:
        raise ValueError(
            f"EVAL-SPLIT GUARD ERROR: {ep_dir} ({suite}) is missing init_state/trial_id while suite has forbidden range!"
        )
    if int(init_state) in rule:
        raise ValueError(
            f"EVAL-SPLIT CONTAMINATION VIOLATION: {ep_dir} has ({suite}, init_state={init_state}) "
            f"which overlaps --forbid-eval-splits!"
        )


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


def _v3_extract_non_origin_uvs(text: str) -> list[tuple[float, float]]:
    """Return all `(u, v)` pixel tuples excluding standalone camera center `(240,240)/(256,256)` and 3D poses."""
    if not text:
        return []
    # Mask out 3-tuples like (42.4, 21.2, 21.7) so their prefix isn't mistaken for (u,v)
    masked = V3_POSE3_RE.sub(" ", text)
    out: list[tuple[float, float]] = []
    for m in V3_UV_RE.finditer(masked):
        u, v = float(m.group(1)), float(m.group(2))
        if abs(u - 240.0) <= 1.5 and abs(v - 240.0) <= 1.5:
            continue
        if abs(u - 256.0) <= 1.5 and abs(v - 256.0) <= 1.5:
            continue
        if u > 520.0 or v > 520.0:
            continue
        # Reject explicit "center is (u,v)" declarations
        prefix = masked[max(0, m.start() - 28): m.start()].lower()
        if re.search(r"\b(?:image|camera|frame)\s+center\s*(?:is|at|=|:)?\s*$", prefix):
            continue
        out.append((u, v))
    return out


def _v3_balanced_parens(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _v3_build_task_vocab(instruction: str) -> dict[str, Any]:
    """Derive instruction-scoped object names, pickup/destination split, task aliases, landmarks, and functional parts."""
    inst = (instruction or "").lower()
    # Known LIBERO multi-suite objects & receptacles (ordered longest-first)
    known_phrases = [
        "alphabet soup",
        "cream cheese",
        "salad dressing",
        "bbq sauce",
        "tomato sauce",
        "orange juice",
        "chocolate pudding",
        "yellow and white mug",
        "white mug",
        "black bowl",
        "wine bottle",
        "wine rack",
        "wooden cabinet",
        "top drawer",
        "middle drawer",
        "bottom drawer",
        "cookie box",
        "moka pot",
        "ketchup",
        "butter",
        "milk",
        "basket",
        "bowl",
        "plate",
        "bottle",
        "cork",
        "cabinet",
        "drawer",
        "handle",
        "stove",
        "burner",
        "coil",
        "rack",
        "slats",
        "ramekin",
        "mug",
        "caddy",
        "book",
    ]
    named_terms: list[str] = [p for p in known_phrases if p in inst]
    # Include helpful scene sub-names when parent appears
    if "stove" in inst:
        for extra in ("burner", "coil"):
            if extra not in named_terms:
                named_terms.append(extra)
    if "wine bottle" in inst and "cork" not in named_terms:
        named_terms.append("cork")
    if "wine rack" in inst or "rack" in inst:
        for extra in ("rack", "slat", "slats"):
            if extra not in named_terms:
                named_terms.append(extra)
    if "drawer" in inst and "handle" not in named_terms:
        named_terms.append("handle")

    # Split pickup clause vs destination clause for Turn-0 preference & black-bowl landmark disambiguation
    parts = re.split(r"\b(?:and\s+place|and\s+put|onto\s+the|on\s+top\s+of\s+the|into\s+the|in\s+the\s+basket|on\s+the\s+plate|on\s+the\s+stove|on\s+the\s+wine\s+rack)\b", inst, maxsplit=1)
    pickup_clause = parts[0] if parts else inst
    pickup_terms = [p for p in named_terms if p in pickup_clause and p not in ("plate", "basket", "rack", "slat", "slats")]

    # Task-scoped aliases (`the [adj] ALIAS`)
    alias_words: list[str] = []
    if "soup" in inst or "tomato sauce" in inst:
        alias_words.extend(["can", "lid"])
    if "cream cheese" in inst:
        alias_words.extend(["box", "package"])
    if "dressing" in inst or "bbq" in inst or "ketchup" in inst:
        alias_words.append("bottle")
    if "butter" in inst or "pudding" in inst:
        alias_words.append("box")
    if "milk" in inst or "juice" in inst:
        alias_words.append("carton")
    alias_re = (
        re.compile(r"\bthe\s+(?:\w+[ -]){0,2}(?:" + "|".join(sorted(set(alias_words))) + r")\b", re.IGNORECASE)
        if alias_words
        else None
    )

    named_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted(set(named_terms), key=len, reverse=True)) + r")\b", re.IGNORECASE)
        if named_terms
        else None
    )
    pickup_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted(set(pickup_terms), key=len, reverse=True)) + r")\b", re.IGNORECASE)
        if pickup_terms
        else None
    )

    # Landmark for disambiguating competing black bowls
    landmarks = [lm for lm in ("ramekin", "cookie box", "stove", "drawer", "cabinet") if lm in pickup_clause]
    landmark_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(lm) for lm in landmarks) + r")\b", re.IGNORECASE)
        if ("black bowl" in inst and landmarks)
        else None
    )

    # Functional-part regex (task-conditioned per Rule 4)
    func_kind: str | None = None
    func_re: re.Pattern[str] | None = None
    func_pref_re: re.Pattern[str] | None = None
    if re.search(r"\bturn\s+on\s+the\s+stove\b", inst):
        func_kind = "stove_knob"
        func_re = re.compile(r"\b(?:knob|dial|switch)\b", re.IGNORECASE)
    elif "drawer" in inst:
        func_kind = "drawer"
        func_re = re.compile(r"\b(?:handle|drawer)\b", re.IGNORECASE)
        func_pref_re = re.compile(r"\bhandle\b", re.IGNORECASE)
    elif "rack" in inst:
        func_kind = "rack"
        func_re = re.compile(r"\b(?:rack|slats?)\b", re.IGNORECASE)

    return {
        "named_terms": named_terms,
        "named_re": named_re,
        "pickup_re": pickup_re,
        "alias_re": alias_re,
        "landmark_re": landmark_re,
        "func_kind": func_kind,
        "func_re": func_re,
        "func_pref_re": func_pref_re,
    }


def _v3_split_raw_units(raw_excerpt: str, excerpt_cap: int | None) -> list[str]:
    """Rule 1: Respect recording boundary, strip `<think>` tags, split sentences/newlines & boilerplate semicolons."""
    if not raw_excerpt or ORACLE_TERM_RE.search(raw_excerpt):
        return []
    text = raw_excerpt.replace("<think>", " ").replace("</think>", " ").strip()
    if not text:
        return []

    raw_pieces = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]
    units: list[str] = []
    for piece in raw_pieces:
        if ";" in piece and V3_BOILER_RE.search(piece):
            sub_pieces = [sp.strip() for sp in re.split(r"(?<=;)\s*", piece) if sp.strip()]
            units.extend(sub_pieces)
        else:
            units.append(piece)

    # Respect recording cap: drop truncated trailing unit if cap was hit without terminal punctuation
    if excerpt_cap is not None and len(raw_excerpt) >= int(excerpt_cap) and not V3_TAIL_END_RE.search(raw_excerpt):
        if units:
            units.pop()

    # Keep a digitless offset heading attached to a following arithmetic continuation
    merged: list[str] = []
    i = 0
    while i < len(units):
        cur = units[i]
        if (
            i + 1 < len(units)
            and V3_OFFNAME_RE.search(cur)
            and not re.search(r"\d", cur)
            and V3_ARITH_CONT_RE.search(units[i + 1])
        ):
            merged.append(cur + " " + units[i + 1])
            i += 2
        else:
            merged.append(cur)
            i += 1
    return merged


def _v3_mark_doubt_boundaries(orig_units: list[str]) -> list[dict[str, Any]]:
    """Rule 2: Mark doubt boundaries before discarding anything; preserve `(src_idx, doubt_pass, text)`."""
    marked: list[dict[str, Any]] = []
    doubt_pass = 0
    for src_idx, raw_u in enumerate(orig_units):
        m = V3_CUT_RE.search(raw_u)
        if m is None:
            if raw_u.strip():
                marked.append({"src_idx": src_idx, "doubt_pass": doubt_pass, "text": raw_u.strip()})
            continue
        # Discard marker and everything to its right; optionally keep clean left fragment
        prefix_raw = raw_u[: m.start()]
        left = prefix_raw.rstrip()
        if left:
            # Marker must follow `, ; : . ! ? — – -` (ignoring trailing whitespace before marker)
            prev_ch = left[-1]
            keep_left = (
                prev_ch in ",;:.!?—–-"
                and _v3_balanced_parens(left)
                and not V3_CUT_BAD_END_RE.search(left.rstrip(",;—–- "))
            )
            if keep_left:
                cleaned_left = left.rstrip(",;—–- ").strip()
                if cleaned_left and len(cleaned_left) >= 6 and not V3_CUT_BAD_END_RE.search(cleaned_left):
                    marked.append({"src_idx": src_idx, "doubt_pass": doubt_pass, "text": cleaned_left})
        doubt_pass += 1
    return marked


def extract_grounded_visual_v3_with_meta(
    raw_excerpt: str,
    *,
    instruction: str = "",
    orig_turn: int = 0,
    excerpt_cap: int | None = None,
    max_words: int = 180,
) -> tuple[str, dict[str, Any]]:
    """Grounded CoT v3: deterministic pure-Python self-doubt pruner & atomic visual-evidence selector."""
    meta: dict[str, Any] = {
        "has_paired_offsets": False,
        "has_2d_uv": False,
        "has_func_part": False,
        "template_fallback": True,
        "doubt_in_output": False,
        "word_count": 0,
    }
    if not raw_excerpt or ORACLE_TERM_RE.search(raw_excerpt):
        return "", meta

    orig_units = _v3_split_raw_units(raw_excerpt, excerpt_cap)
    if not orig_units:
        return "", meta

    marked = _v3_mark_doubt_boundaries(orig_units)
    if not marked:
        return "", meta

    vocab = _v3_build_task_vocab(instruction)
    named_re = vocab["named_re"]
    pickup_re = vocab["pickup_re"]
    alias_re = vocab["alias_re"]
    landmark_re = vocab["landmark_re"]
    func_re = vocab["func_re"]
    func_pref_re = vocab["func_pref_re"]

    # Annotate every surviving unit
    for u in marked:
        txt = u["text"]
        is_excluded = bool(
            ORACLE_TERM_RE.search(txt)
            or V3_BOILER_RE.search(txt)
            or V3_META_RE.search(txt)
            or V3_GENERIC_TABLE_RE.search(txt)
            or V3_RAW_PLAN_RE.search(txt)
            or V3_HISTORY_RE.search(txt)
        )
        uvs = _v3_extract_non_origin_uvs(txt)
        has_named = bool(named_re.search(txt)) if named_re else False
        has_alias = bool(alias_re.search(txt)) if alias_re else False
        has_pickup = bool(pickup_re.search(txt)) if pickup_re else False
        has_landmark = bool(landmark_re.search(txt)) if landmark_re else False
        has_spatial = bool(V3_SPATIAL_REL_RE.search(txt))
        has_px_h = bool(V3_PX_HORIZ_RE.search(txt))
        has_px_v = bool(V3_PX_VERT_RE.search(txt))
        has_loc_cue = bool(uvs) or has_spatial or has_px_h or has_px_v

        is_target = (not is_excluded) and (has_named or has_alias) and has_loc_cue
        is_func = bool(
            (not is_excluded)
            and func_re is not None
            and func_re.search(txt)
            and (has_loc_cue or bool(V3_FUNC_ACTION_RE.search(txt)))
        )

        # Numeric & shorthand axis classification (Rule 5 & 6)
        axis_ok = not bool(
            ORACLE_TERM_RE.search(txt)
            or V3_BOILER_RE.search(txt)
            or V3_META_RE.search(txt)
            or V3_HISTORY_RE.search(txt)
            or V3_RAW_PLAN_RE.search(txt)
        )
        num_x = axis_ok and bool(V3_NUMERIC_X_RE.search(txt))
        num_y = axis_ok and bool(V3_NUMERIC_Y_RE.search(txt))
        short_ok = axis_ok and not V3_SHORT_EXCL_RE.search(txt) and not V3_POSE3_RE.search(txt)
        short_x = short_ok and bool(V3_SHORT_X_RE.search(txt))
        short_y = short_ok and bool(V3_SHORT_Y_RE.search(txt))

        # Target key for rough target-change detection
        t_key = ""
        if named_re:
            m_n = named_re.search(txt)
            if m_n:
                t_key = m_n.group(0).lower()
        if not t_key and alias_re:
            m_a = alias_re.search(txt)
            if m_a:
                t_key = m_a.group(0).lower()

        u.update({
            "excluded": is_excluded,
            "uvs": uvs,
            "has_named": has_named,
            "has_alias": has_alias,
            "has_pickup": has_pickup,
            "has_landmark": has_landmark,
            "has_px_h": has_px_h,
            "has_px_v": has_px_v,
            "is_target": is_target,
            "is_func": is_func,
            "func_pref": bool(is_func and func_pref_re is not None and func_pref_re.search(txt)),
            "num_x": num_x,
            "num_y": num_y,
            "short_x": short_x,
            "short_y": short_y,
            "target_key": t_key,
        })

    # Find first grounded pass (Rule 2: a marker BEFORE any grounded cue does not end the search)
    grounded_passes = [u["doubt_pass"] for u in marked if u["is_target"] or u["is_func"]]
    if not grounded_passes:
        return "", meta
    first_grounded_pass = min(grounded_passes)

    # Rule 4: Reserve functional part clause (if task has one)
    func_reserved: list[int] = []
    func_candidates = [idx for idx, u in enumerate(marked) if u["is_func"]]
    if func_candidates:
        # Prefer earliest doubt_pass, and prefer `handle` for drawer instructions
        pref_funcs = [i for i in func_candidates if marked[i]["func_pref"]]
        if pref_funcs:
            first_f = min(pref_funcs, key=lambda i: (marked[i]["doubt_pass"], marked[i]["src_idx"]))
        else:
            first_f = min(func_candidates, key=lambda i: (marked[i]["doubt_pass"], marked[i]["src_idx"]))
        func_reserved.append(first_f)
        # Also retain first same-pass part clause containing rotate|yaw|pull|push|slot|handle if distinct
        f_pass = marked[first_f]["doubt_pass"]
        for i in func_candidates:
            if i != first_f and marked[i]["doubt_pass"] == f_pass and V3_FUNC_ACTION_RE.search(marked[i]["text"]):
                func_reserved.append(i)
                break

    # Per-pass check for explicit numeric offset names (Rule 6 guard: don't substitute a 1-named-axis packet
    # when the same pass already has both explicit numeric offset names, without blocking earlier clean passes!)
    explicit_x_passes = {u["doubt_pass"] for u in marked if u["num_x"]}
    explicit_y_passes = {u["doubt_pass"] for u in marked if u["num_y"]}
    both_explicit_passes = explicit_x_passes & explicit_y_passes

    # Rules 5 & 6: Search atomic X/Y packets
    x_idxs = [i for i, u in enumerate(marked) if u["num_x"] or u["short_x"]]
    y_idxs = [i for i, u in enumerate(marked) if u["num_y"] or u["short_y"]]

    valid_packets: list[tuple[tuple[int, int, int, int, int], list[int], int]] = []
    for ix in x_idxs:
        ux = marked[ix]
        for iy in y_idxs:
            uy = marked[iy]
            i1, i2 = (ix, iy) if ix <= iy else (iy, ix)
            u1, u2 = marked[i1], marked[i2]
            s1, s2 = u1["src_idx"], u2["src_idx"]
            if s2 - s1 > 8:
                continue

            named_axes = int(ux["num_x"]) + int(uy["num_y"])
            if named_axes == 1 and u2["doubt_pass"] in both_explicit_passes:
                continue
            if named_axes < 2:
                # Shorthand rules (Rule 6)
                if s2 - s1 > 1:
                    continue
                if named_axes == 0:
                    comb = u1["text"] + " " + u2["text"]
                    if not (V3_SHORT_MATH_RE.search(comb) and V3_CM_RE.search(comb)):
                        continue

            dp_xy = u2["doubt_pass"] - u1["doubt_pass"]
            if dp_xy > 1:
                continue
            if dp_xy == 1:
                # Bridge a doubt marker between X and Y ONLY if both explicitly named & no RESET in intervening original text
                if named_axes < 2:
                    continue
                intervening_orig = " ".join(orig_units[s1 : s2 + 1])
                if V3_RESET_RE.search(intervening_orig):
                    continue

            # Reject intervening conflicting named offset between strictly separated axis units
            if i2 > i1 + 1:
                intervening_marked = marked[i1 + 1 : i2]
                if any(V3_OFFNAME_RE.search(m["text"]) for m in intervening_marked):
                    continue

            # Find compatible observed target sighting t <= i1 within 24 original units and <= 1 doubt boundary
            t_cands = [
                it
                for it in range(i1 + 1)
                if marked[it]["is_target"]
                and (s1 - marked[it]["src_idx"]) <= 24
                and (u1["doubt_pass"] - marked[it]["doubt_pass"]) <= 1
            ]
            if not t_cands:
                continue

            # Latest compatible target sighting, preferring target-attached (u,v) within 6 original units of latest
            latest_t = t_cands[-1]
            latest_s = marked[latest_t]["src_idx"]
            latest_key = marked[latest_t]["target_key"]

            uv_near = [
                it
                for it in t_cands
                if marked[it]["uvs"]
                and (latest_s - marked[it]["src_idx"]) <= 6
                and (not latest_key or not marked[it]["target_key"] or marked[it]["target_key"] == latest_key)
            ]
            if uv_near:
                chosen_t = uv_near[-1]
            else:
                # On Turn 0 prefer pickup object / landmark if within 6 units
                near_t = [it for it in t_cands if (latest_s - marked[it]["src_idx"]) <= 6]
                if orig_turn == 0:
                    near_t.sort(
                        key=lambda it: (
                            int(marked[it]["has_landmark"]),
                            int(marked[it]["has_pickup"]),
                            int(marked[it]["has_named"]),
                            marked[it]["src_idx"],
                        )
                    )
                chosen_t = near_t[-1] if near_t else latest_t

            ut = marked[chosen_t]
            st = ut["src_idx"]

            # Reject target change between chosen_t and i1
            if any(
                marked[k]["is_target"]
                and marked[k]["target_key"]
                and ut["target_key"]
                and marked[k]["target_key"] != ut["target_key"]
                for k in range(chosen_t + 1, i2 + 1)
            ):
                continue

            # Across a doubt boundary between chosen_t and i2, reject newly introduced differing non-origin (u,v)
            if u2["doubt_pass"] > ut["doubt_pass"]:
                t_uv_set = {(round(u), round(v)) for (u, v) in ut["uvs"]}
                cross_orig = " ".join(orig_units[st + 1 : s2 + 1])
                cross_uvs = _v3_extract_non_origin_uvs(cross_orig)
                if any((round(u), round(v)) not in t_uv_set for (u, v) in cross_uvs):
                    continue
                if u1["doubt_pass"] > ut["doubt_pass"] and V3_RESET_RE.search(cross_orig):
                    continue

            # Gather packet indices + up to 2 immediately adjacent same-pass arithmetic continuations
            pkt_set = {chosen_t, i1, i2}
            cont_added = 0
            for k in range(i2 + 1, min(len(marked), i2 + 3)):
                uk = marked[k]
                if (
                    uk["doubt_pass"] == u2["doubt_pass"]
                    and uk["src_idx"] == marked[k - 1]["src_idx"] + 1
                    and not uk["excluded"]
                    and V3_ARITH_CONT_RE.search(uk["text"])
                    and not (V3_OFFNAME_RE.search(uk["text"]) and (uk["num_x"] or uk["num_y"]))
                ):
                    pkt_set.add(k)
                    cont_added += 1
                    if cont_added >= 2:
                        break
                else:
                    break

            rank_key = (u2["doubt_pass"], -named_axes, s2, -st, s1)
            valid_packets.append((rank_key, sorted(pkt_set), named_axes))

    selected_idxs: list[int] = []
    used_packet_mode = False
    if valid_packets:
        valid_packets.sort(key=lambda x: x[0])
        _, pkt_idxs, pkt_named_axes = valid_packets[0]
        selected_idxs = list(pkt_idxs)
        used_packet_mode = True
        meta["has_paired_offsets"] = True
        if any(marked[i]["uvs"] for i in selected_idxs):
            meta["has_2d_uv"] = True
    else:
        # Rule 7: Best literal 2-D observation fallback (within first grounded pass if available)
        pass_targets = [i for i, u in enumerate(marked) if u["is_target"] and u["doubt_pass"] == first_grounded_pass]
        all_targets = [i for i, u in enumerate(marked) if u["is_target"]]
        search_pool = pass_targets if pass_targets else all_targets

        def _t_priority(i: int) -> tuple[int, int, int, int]:
            u = marked[i]
            return (
                0 if (orig_turn == 0 and u["has_landmark"]) else (1 if (orig_turn == 0 and u["has_pickup"]) else 2),
                0 if u["has_named"] else 1,
                u["doubt_pass"],
                u["src_idx"],
            )

        named_uv = [i for i in search_pool if marked[i]["has_named"] and marked[i]["uvs"]]
        alias_uv = [i for i in search_pool if marked[i]["has_alias"] and marked[i]["uvs"]]
        px_both = [i for i in search_pool if marked[i]["has_px_h"] and marked[i]["has_px_v"]]

        if named_uv:
            best_i = min(named_uv, key=_t_priority)
            selected_idxs = [best_i]
            meta["has_2d_uv"] = True
        elif alias_uv:
            best_i = min(alias_uv, key=_t_priority)
            selected_idxs = [best_i]
            meta["has_2d_uv"] = True
        elif px_both:
            best_i = min(px_both, key=_t_priority)
            selected_idxs = [best_i]
            meta["has_2d_uv"] = True
        else:
            # Check if a nearby 2-unit span in first grounded pass has both horizontal + vertical pixel displacements
            h_idxs = [i for i in search_pool if marked[i]["has_px_h"]]
            v_idxs = [i for i in search_pool if marked[i]["has_px_v"]]
            pair_px: list[int] = []
            for ih in h_idxs:
                for iv in v_idxs:
                    if abs(marked[ih]["src_idx"] - marked[iv]["src_idx"]) <= 3:
                        pair_px = sorted({ih, iv})
                        break
                if pair_px:
                    break
            if pair_px:
                selected_idxs = pair_px
                meta["has_2d_uv"] = True
            else:
                # Up to 3 localized clauses from first grounded pass
                ordered_pool = sorted(pass_targets, key=_t_priority)[:3]
                selected_idxs = sorted(ordered_pool)

    # Merge reserved functional-part clauses (Rule 4)
    mandatory_set = set(selected_idxs)
    if func_reserved:
        meta["has_func_part"] = True
        mandatory_set.add(func_reserved[0])
        for fi in func_reserved:
            if fi not in selected_idxs:
                selected_idxs.append(fi)

    selected_idxs = sorted(set(selected_idxs), key=lambda i: marked[i]["src_idx"])
    if not selected_idxs:
        return "", meta

    # Apply max_words to WHOLE units; deduplicate normalized spans in original order
    chosen_units: list[tuple[int, str]] = []
    seen_norm: set[str] = set()
    used_words = 0
    for idx in selected_idxs:
        span = marked[idx]["text"]
        norm = re.sub(r"\W+", " ", span.lower()).strip()
        if not norm or norm in seen_norm:
            continue
        w_cnt = len(span.split())
        if used_words + w_cnt > max_words:
            if idx in mandatory_set:
                # Rule 7: if mandatory packet cannot fit, emit NO visual excerpt rather than truncated prefix
                return "", meta
            continue
        seen_norm.add(norm)
        chosen_units.append((idx, span))
        used_words += w_cnt

    if not chosen_units:
        return "", meta

    out_text = "\n".join(span for _, span in chosen_units).strip()

    # Final integrity guard: never emit an orphaned named axis (explicit X without any Y, or explicit Y without any X)
    out_has_nx = bool(V3_NUMERIC_X_RE.search(out_text))
    out_has_ny = bool(V3_NUMERIC_Y_RE.search(out_text))
    out_has_any_x = out_has_nx or (used_packet_mode and bool(V3_SHORT_X_RE.search(out_text)))
    out_has_any_y = out_has_ny or (used_packet_mode and bool(V3_SHORT_Y_RE.search(out_text)))
    if (out_has_nx and not out_has_any_y) or (out_has_ny and not out_has_any_x):
        if used_packet_mode:
            return "", meta
        # In fallback mode, drop any single orphaned named-axis clause rather than emitting a half-calculation
        pruned = [
            span for _, span in chosen_units
            if not (V3_NUMERIC_X_RE.search(span) or V3_NUMERIC_Y_RE.search(span))
        ]
        if not pruned:
            return "", meta
        out_text = "\n".join(pruned).strip()
        used_words = len(out_text.split())

    # Never emit explicit doubt markers in v3 output
    if V3_CUT_RE.search(out_text):
        return "", meta

    meta["template_fallback"] = False
    meta["doubt_in_output"] = bool(V3_CUT_RE.search(out_text))
    meta["word_count"] = used_words
    return out_text, meta


def extract_grounded_visual_v3(
    raw_excerpt: str,
    *,
    instruction: str = "",
    orig_turn: int = 0,
    excerpt_cap: int | None = None,
    max_words: int = 180,
) -> str:
    """Grounded CoT v3 public wrapper returning clean native visual spans (or empty string on fallback)."""
    text, _ = extract_grounded_visual_v3_with_meta(
        raw_excerpt,
        instruction=instruction,
        orig_turn=orig_turn,
        excerpt_cap=excerpt_cap,
        max_words=max_words,
    )
    return text


def extract_grounded_visual_v4_with_meta(
    raw_excerpt: str,
    *,
    instruction: str = "",
    orig_turn: int = 0,
    excerpt_cap: int | None = None,
    max_words: int = 160,
    strip_raw_plan: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Grounded CoT v4: Prefix-Preserving First-Pass Cutoff.

    Unlike v3's sparse sentence extraction (which stripped intermediate pixel->scale->cm arithmetic
    on 79% of turns), v4 preserves the ENTIRE unbroken native first-pass reasoning chain
    `(u,v) sighting -> pixel offset -> depth/FOV scale -> (x,y) cm derivation` in original narrative
    order, stripping ONLY opening boilerplate/meta/raw single-step plan sentences, and cutting
    cleanly right BEFORE the first self-doubt / recomputation loop (`Wait`, `Actually`, `Double check`,
    `Hmm`, `Recalculate`, etc.) once the first-pass visual+metric reasoning is complete!
    """
    meta: dict[str, Any] = {
        "has_paired_offsets": False,
        "has_2d_uv": False,
        "has_func_part": False,
        "has_calc": False,
        "template_fallback": True,
        "doubt_in_output": False,
        "word_count": 0,
    }
    if not raw_excerpt or ORACLE_TERM_RE.search(raw_excerpt):
        return "", meta

    orig_units = _v3_split_raw_units(raw_excerpt, excerpt_cap)
    if not orig_units:
        return "", meta

    vocab = _v3_build_task_vocab(instruction)
    named_re = vocab["named_re"]
    alias_re = vocab["alias_re"]
    func_re = vocab["func_re"]

    # Pre-scan whether the remaining raw excerpt contains a complete (x, y) metric derivation
    unit_has_x = [bool(V3_NUMERIC_X_RE.search(u) or V3_SHORT_X_RE.search(u)) for u in orig_units]
    unit_has_y = [bool(V3_NUMERIC_Y_RE.search(u) or V3_SHORT_Y_RE.search(u)) for u in orig_units]
    remaining_has_x = [any(unit_has_x[i + 1 :]) for i in range(len(orig_units))]
    remaining_has_y = [any(unit_has_y[i + 1 :]) for i in range(len(orig_units))]

    chosen: list[str] = []
    seen_norm: set[str] = set()
    used_words = 0
    seen_visual = False
    seen_calc = False
    seen_x = False
    seen_y = False
    doubt_hits_after_visual = 0

    for idx, raw_u in enumerate(orig_units):
        m_cut = V3_CUT_RE.search(raw_u)
        hit_doubt = m_cut is not None
        piece = raw_u
        if hit_doubt:
            # If the doubt marker is ONLY a leading transition word (e.g. "Wait: ..." or "Actually, ...")
            # AND we haven't completed the first (x, y) derivation yet while one still lies ahead,
            # strip ONLY the leading discourse marker so the first-pass math sentence survives cleanly!
            need_more_for_xy = not (seen_x and seen_y) and (
                (not seen_x and (unit_has_x[idx] or remaining_has_x[idx]))
                or (not seen_y and (unit_has_y[idx] or remaining_has_y[idx]))
            )
            left = raw_u[: m_cut.start()].rstrip()
            if (
                left
                and left[-1] in ",;:.!?—–-"
                and _v3_balanced_parens(left)
                and not V3_CUT_BAD_END_RE.search(left.rstrip(",;—–- "))
            ):
                piece = left.rstrip(",;—–- ").strip()
            elif need_more_for_xy and m_cut.start() <= 16:
                after = raw_u[m_cut.end() :].lstrip(",;:.!?—–- ").strip()
                piece = after if (after and not V3_CUT_RE.search(after)) else ""
            else:
                piece = ""

        if piece and not (
            ORACLE_TERM_RE.search(piece)
            or V3_BOILER_RE.search(piece)
            or V3_META_RE.search(piece)
            or V3_GENERIC_TABLE_RE.search(piece)
            or (strip_raw_plan and V3_RAW_PLAN_RE.search(piece))
        ):
            norm = re.sub(r"\W+", " ", piece.lower()).strip()
            w_cnt = len(piece.split())
            if norm and norm not in seen_norm:
                if used_words + w_cnt <= max_words:
                    chosen.append(piece)
                    seen_norm.add(norm)
                    used_words += w_cnt
                    if (
                        _v3_extract_non_origin_uvs(piece)
                        or (named_re and named_re.search(piece))
                        or (alias_re and alias_re.search(piece))
                        or (func_re and func_re.search(piece))
                        or re.search(
                            r"\b(?:wrist|agentview|gripper|bowl|plate|basket|stove|drawer|bottle|can|box|mug)\b",
                            piece,
                            re.IGNORECASE,
                        )
                    ):
                        seen_visual = True
                    if V4_SCALE_OR_CALC_RE.search(piece):
                        seen_calc = True
                    if V3_NUMERIC_X_RE.search(piece) or V3_SHORT_X_RE.search(piece):
                        seen_x = True
                    if V3_NUMERIC_Y_RE.search(piece) or V3_SHORT_Y_RE.search(piece):
                        seen_y = True
                else:
                    break

        if hit_doubt:
            if not seen_visual:
                continue
            # If the FIRST (x, y) derivation is ALREADY complete, STOP IMMEDIATELY at first self-doubt!
            if seen_x and seen_y:
                break
            # If an (x, y) calculation is STILL ahead (first pass hasn't finished yet), keep going until it completes!
            still_awaiting_first_xy = (not seen_x and remaining_has_x[idx]) or (not seen_y and remaining_has_y[idx])
            if still_awaiting_first_xy and used_words < max_words - 20:
                continue
            # Otherwise (no x/y math ahead, e.g. grasp/lift/Turn-0 turn), stop cleanly once grounded first pass is present
            if (seen_calc and used_words >= 25) or used_words >= 45:
                break
            doubt_hits_after_visual += 1
            if doubt_hits_after_visual >= 2:
                break

    out_text = " ".join(chosen).strip()
    if not out_text or V3_CUT_RE.search(out_text):
        return "", meta

    meta["has_paired_offsets"] = bool(
        (V3_NUMERIC_X_RE.search(out_text) or V3_SHORT_X_RE.search(out_text))
        and (V3_NUMERIC_Y_RE.search(out_text) or V3_SHORT_Y_RE.search(out_text))
    )
    meta["has_2d_uv"] = bool(_v3_extract_non_origin_uvs(out_text))
    meta["has_func_part"] = bool(func_re and func_re.search(out_text))
    meta["has_calc"] = bool(V4_SCALE_OR_CALC_RE.search(out_text))
    meta["template_fallback"] = False
    meta["doubt_in_output"] = False
    meta["word_count"] = len(out_text.split())
    return out_text, meta


def extract_grounded_visual_v4(
    raw_excerpt: str,
    *,
    instruction: str = "",
    orig_turn: int = 0,
    excerpt_cap: int | None = None,
    max_words: int = 160,
) -> str:
    """Grounded CoT v4 public wrapper returning prefix-preserving first-pass native reasoning."""
    text, _ = extract_grounded_visual_v4_with_meta(
        raw_excerpt,
        instruction=instruction,
        orig_turn=orig_turn,
        excerpt_cap=excerpt_cap,
        max_words=max_words,
    )
    return text


def _step_arm_xyz(state: dict[str, Any] | None) -> tuple[float, float, float] | None:
    if not isinstance(state, dict) or not isinstance(state.get("arm"), dict):
        return None
    arm = state["arm"]
    if all(arm.get(k) is not None for k in ("x", "y", "z")):
        return float(arm["x"]), float(arm["y"]), float(arm["z"])
    return None


def _step_gripper_gap(state: dict[str, Any] | None) -> float | None:
    if not isinstance(state, dict) or not isinstance(state.get("gripper"), dict):
        return None
    w = state["gripper"].get("width")
    return float(w) if w is not None else None


def audit_episode_steps(
    steps: list[dict[str, Any]],
    suite: str,
    *,
    total_native_steps: int | None = None,
) -> dict[str, Any]:
    """Compute Section 4 deterministic seven-type trajectory quality audit flags & high-confidence target mask.

    All thresholds are cm / rad from validated executed actions and measured observable states.
    Returns mask indices (original step indices) for ONLY the two high-confidence noise patterns:
      1. `failed_close_empty_lift` (masks indices `i, i+1`)
      2. `repeated_saturated_open` (masks index `i`)
    All other five categories are flag-only (zero automatic deletions).
    """
    n = len(steps)
    masked_reasons: dict[int, list[str]] = {}
    failed_close_windows: list[int] = []
    repeated_open_turns: list[int] = []
    oscillation_windows: list[int] = []
    micro_step_runs: list[tuple[int, int]] = []
    contact_proxy_turns: list[int] = []

    def _grip_cmd(s: dict[str, Any]) -> float:
        return float(s["action"]["gripper"]["width"])

    def _is_close(s: dict[str, Any]) -> bool:
        return _grip_cmd(s) < 0.0

    def _is_open(s: dict[str, Any]) -> bool:
        return _grip_cmd(s) > 0.0

    def _is_hold(s: dict[str, Any]) -> bool:
        return _grip_cmd(s) == 0.0

    def _single_action_turn(idx: int) -> bool:
        # Confirm this step is the sole executed action of its original turn
        t = steps[idx]["orig_turn"]
        return sum(1 for s in steps if s["orig_turn"] == t) == 1

    # 1. Mask failed close + empty lift: 5 consecutive original single-action turns: close, hold, open, hold, close
    for i in range(n - 4):
        if not all(_single_action_turn(i + k) for k in range(5)):
            continue
        s0, s1, s2, s3, s4 = steps[i : i + 5]
        if not (_is_close(s0) and _is_hold(s1) and _is_open(s2) and _is_hold(s3) and _is_close(s4)):
            continue
        p0_b = _step_arm_xyz(s0.get("state_before"))
        p1_b = _step_arm_xyz(s1.get("state_before"))
        p1_a = _step_arm_xyz(s1.get("state_after"))
        g2_b = _step_gripper_gap(s2.get("state_before"))
        g2_a = _step_gripper_gap(s2.get("state_after"))
        p3_b = _step_arm_xyz(s3.get("state_before"))
        p3_a = _step_arm_xyz(s3.get("state_after"))
        p4_b = _step_arm_xyz(s4.get("state_before"))
        g4_a = _step_gripper_gap(s4.get("state_after"))
        if any(v is None for v in (p0_b, p1_b, p1_a, g2_b, g2_a, p3_b, p3_a, p4_b, g4_a)):
            continue
        dz1 = p1_a[2] - p1_b[2]
        dz3 = p3_a[2] - p3_b[2]
        xy_dist = math.hypot(p4_b[0] - p0_b[0], p4_b[1] - p0_b[1])
        if dz1 >= 5.0 and g2_b <= 0.5 and g2_a >= 6.0 and dz3 <= -5.0 and g4_a >= 2.0 and xy_dist <= 4.0:
            failed_close_windows.append(i)
            for mi in (i, i + 1):
                masked_reasons.setdefault(mi, []).append("failed_close_empty_lift")

    # 2. Mask repeated saturated open (nonterminal)
    for i in range(1, n - 1):
        s_prev, s_cur = steps[i - 1], steps[i]
        if not (_is_open(s_prev) and _is_open(s_cur)):
            continue
        arm = s_cur["action"]["arm"]
        if any(float(arm[k]) != 0.0 for k in ("x", "y", "z", "roll", "pitch", "yaw")):
            continue
        gb = _step_gripper_gap(s_cur.get("state_before"))
        ga = _step_gripper_gap(s_cur.get("state_after"))
        if gb is None or ga is None:
            continue
        if gb >= 7.5 and abs(ga - gb) <= 0.25:
            repeated_open_turns.append(i)
            masked_reasons.setdefault(i, []).append("repeated_saturated_open")

    # 3. Oscillation (flag only): 3 consecutive holds with rot < 0.05, |dz| <= 0.5, 0 < hypot(dx,dy) <= 6, adjacent cos <= -0.75
    for i in range(n - 2):
        trip = steps[i : i + 3]
        if not all(_is_hold(s) for s in trip):
            continue
        vecs = []
        ok = True
        for s in trip:
            rot = _arm_rot_rad(s["action"])
            dx, dy, dz = float(s["action"]["arm"]["x"]), float(s["action"]["arm"]["y"]), float(s["action"]["arm"]["z"])
            xy = math.hypot(dx, dy)
            if not (rot < 0.05 and abs(dz) <= 0.5 and 0.0 < xy <= 6.0):
                ok = False
                break
            vecs.append((dx / xy, dy / xy))
        if ok:
            c01 = vecs[0][0] * vecs[1][0] + vecs[0][1] * vecs[1][1]
            c12 = vecs[1][0] * vecs[2][0] + vecs[1][1] * vecs[2][1]
            if c01 <= -0.75 and c12 <= -0.75:
                oscillation_windows.append(i)

    # 4. Micro-step maximal runs (flag only): >=3 consecutive holds with rot < 0.05, |dz| <= 0.5, 0 < hypot(dx,dy) <= 3.5
    run_start: int | None = None
    for i in range(n + 1):
        is_micro = False
        if i < n and _is_hold(steps[i]):
            rot = _arm_rot_rad(steps[i]["action"])
            dx, dy, dz = float(steps[i]["action"]["arm"]["x"]), float(steps[i]["action"]["arm"]["y"]), float(steps[i]["action"]["arm"]["z"])
            xy = math.hypot(dx, dy)
            is_micro = rot < 0.05 and abs(dz) <= 0.5 and 0.0 < xy <= 3.5
        if is_micro:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and (i - run_start) >= 3:
                micro_step_runs.append((run_start, i - 1))
            run_start = None

    # 5. Contact proxy (flag only): hold, commanded dz <= -5, achieved |Δz| <= 1
    for i, s in enumerate(steps):
        if not _is_hold(s):
            continue
        cmd_dz = float(s["action"]["arm"]["z"])
        if cmd_dz > -5.0:
            continue
        pb = _step_arm_xyz(s.get("state_before"))
        pa = _step_arm_xyz(s.get("state_after"))
        if pb is not None and pa is not None and abs(pa[2] - pb[2]) <= 1.0:
            contact_proxy_turns.append(i)

    # 6. Post-release finish (flag only)
    post_release_finish = False
    if n >= 2:
        has_prior_open = any(
            _is_open(steps[i]) and ((_step_gripper_gap(steps[i].get("state_after")) or 0.0) >= 7.5)
            for i in range(n - 1)
        )
        term = steps[-1]
        term_pre_gap = _step_gripper_gap(term.get("state_before"))
        term_cmd_dz = float(term["action"]["arm"]["z"])
        has_final3_desc = any(
            _is_hold(s) and float(s["action"]["arm"]["z"]) <= -5.0
            for s in steps[max(0, n - 3) :]
        )
        if has_prior_open and term_pre_gap is not None and term_pre_gap >= 7.5 and _is_hold(term) and abs(term_cmd_dz) >= 5.0 and has_final3_desc:
            post_release_finish = True

    # 7. Length & native-step budget flags (flag only)
    n_orig_turns = len({s["orig_turn"] for s in steps})
    budget = SUITE_NATIVE_STEP_BUDGETS.get(suite, 300)
    eff_native = total_native_steps if total_native_steps is not None else sum(int(s.get("executed_steps", 0)) for s in steps)
    near_budget = eff_native >= int(math.ceil(0.9 * budget))

    return {
        "masked_step_indices": sorted(masked_reasons.keys()),
        "masked_orig_turns": {steps[i]["orig_turn"]: masked_reasons[i] for i in masked_reasons},
        "masked_reasons": {str(i): reasons for i, reasons in sorted(masked_reasons.items())},
        "failed_close_windows": failed_close_windows,
        "repeated_open_turns": repeated_open_turns,
        "oscillation_windows": oscillation_windows,
        "micro_step_runs": micro_step_runs,
        "contact_proxy_turns": contact_proxy_turns,
        "post_release_finish": post_release_finish,
        "long_episode": n_orig_turns >= 12,
        "near_native_budget": near_budget,
        "orig_turns": n_orig_turns,
        "total_native_steps": eff_native,
    }


def _arm_disp_cm(action: dict[str, dict[str, float]]) -> tuple[float, tuple[float, float, float]]:
    arm = action["arm"]
    dx, dy, dz = float(arm["x"]), float(arm["y"]), float(arm["z"])
    return math.sqrt(dx * dx + dy * dy + dz * dz), (dx, dy, dz)


def _arm_rot_rad(action: dict[str, dict[str, float]]) -> float:
    arm = action["arm"]
    r, p, y = float(arm["roll"]), float(arm["pitch"]), float(arm["yaw"])
    return math.sqrt(r * r + p * p + y * y)


def _is_gripper_transition(action: dict[str, dict[str, float]]) -> bool:
    """Match exact MotionController semantics: ANY nonzero gripper width (`abs(width) > 0.0`) actuates the gripper."""
    return abs(float(action["gripper"]["width"])) > 0.0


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


TURN_PREFIX_RE = re.compile(r"^t(\d+)_", re.IGNORECASE)


def _validate_and_order_turn_cameras(
    abs_paths: list[str],
    orig_turn: int,
    *,
    strict_camera_names: bool = False,
) -> tuple[list[str], bool]:
    """Validate 2 distinct current-turn cameras and return canonically ordered `[agentview, wrist]` paths.

    Rejects:
      - fewer/more than 2 distinct files (e.g. duplicate agentview copies),
      - cross-turn mismatches (`t000_agentview` paired with `t001_wrist`, or wrong `orig_turn`),
      - duplicate camera roles (two agentviews or two wrists),
      - when `strict_camera_names=True`: ANY filename not full-matching `^t(\\d+)_(agentview|wrist)\\.png$`
        (case-insensitive) with turn == `orig_turn` and exact `{agentview, wrist}` roles.
    Always orders `[agentview_path, wrist_path]` by camera identity rather than list position!
    """
    if len(abs_paths) != 2 or len(set(abs_paths)) != 2:
        return list(abs_paths), False

    if strict_camera_names:
        role_map: dict[str, str] = {}
        for p in abs_paths:
            bn = Path(p).name
            m = STRICT_TURN_CAMERA_RE.fullmatch(bn)
            if m is None:
                return list(abs_paths), False
            turn_num = int(m.group(1))
            role = m.group(2).lower()
            if turn_num != int(orig_turn) or role in role_map:
                return list(abs_paths), False
            role_map[role] = p
        if set(role_map.keys()) != {"agentview", "wrist"}:
            return list(abs_paths), False
        return [role_map["agentview"], role_map["wrist"]], True

    av_paths: list[str] = []
    wr_paths: list[str] = []
    other_paths: list[str] = []
    for p in abs_paths:
        bn = Path(p).name.lower()
        m_turn = TURN_PREFIX_RE.match(bn)
        if m_turn is not None and int(m_turn.group(1)) != int(orig_turn):
            return list(abs_paths), False
        has_av = "agentview" in bn
        has_wr = "wrist" in bn
        if has_av and has_wr:
            return list(abs_paths), False
        if has_av:
            av_paths.append(p)
        elif has_wr:
            wr_paths.append(p)
        else:
            other_paths.append(p)

    if av_paths or wr_paths:
        if len(av_paths) == 1 and len(wr_paths) == 1 and not other_paths:
            return [av_paths[0], wr_paths[0]], True
        return list(abs_paths), False
    return list(abs_paths), True


def _has_distinct_two_cameras(abs_paths: list[str], orig_turn: int | None = None) -> bool:
    """Backward-compatible boolean check for 2 distinct, role-valid current-turn cameras."""
    if orig_turn is None:
        if len(abs_paths) != 2 or len(set(abs_paths)) != 2:
            return False
        n0, n1 = Path(abs_paths[0]).name.lower(), Path(abs_paths[1]).name.lower()
        if ("agentview" in n0 and "agentview" in n1) or ("wrist" in n0 and "wrist" in n1):
            return False
        return True
    _, ok = _validate_and_order_turn_cameras(abs_paths, orig_turn)
    return ok


def _resolve_exec_limit(
    trace_exec: Any,
    result_exec: Any,
    orig_turn: int,
    ep_id: str,
) -> int | None:
    """Corroborate `actions_executed` from `trace.jsonl` and `result.turns`; reject negative or conflicting values."""
    vals: list[int] = []
    for raw in (trace_exec, result_exec):
        if raw is None:
            continue
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ValueError(f"INVALID actions_executed={raw!r} on {ep_id} turn {orig_turn} (must be int >= 0)!")
        vals.append(raw)
    if len(vals) == 2 and vals[0] != vals[1]:
        raise ValueError(
            f"CONFLICTING actions_executed on {ep_id} turn {orig_turn}: trace={vals[0]} vs result.turns={vals[1]}!"
        )
    return vals[0] if vals else None


def _extract_atomic_steps(
    trace_rows: list[dict[str, Any]],
    ep_dir: Path,
    ep_id: str,
    result_turns_map: dict[int, list[str]],
    result_exec_map: dict[int, int] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Flatten trace.jsonl turns into ordered executed atomic transitions; returns `(steps, missing_images, orig_decision_turns)`."""
    steps: list[dict[str, Any]] = []
    missing_images = 0
    orig_decision_turns = 0
    exec_map = result_exec_map or {}
    for row in trace_rows:
        if row.get("parse_error"):
            continue
        orig_turn = int(row.get("turn", len(steps)))
        turn_imgs, miss = _resolve_turn_images(ep_dir, ep_id, orig_turn, row.get("images"), result_turns_map)
        missing_images += miss

        exec_limit = _resolve_exec_limit(row.get("actions_executed"), exec_map.get(orig_turn), orig_turn, ep_id)
        sub_res = row.get("subaction_results") or []
        actions = row.get("actions") or []
        if sub_res:
            used_sub = sub_res[:exec_limit] if exec_limit is not None else sub_res
            if used_sub:
                orig_decision_turns += 1
            prev_state = row.get("state_before")
            for s_i, sr in enumerate(used_sub):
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
                    "orig_completion_tokens": int(row.get("completion_tokens", 0)) // max(1, len(used_sub)),
                })
                prev_state = st_after
        elif actions:
            # CRITICAL #7: Require corroborated `actions_executed` on multi-action or interrupted turns without subaction_results!
            if exec_limit is None and (len(actions) > 1 or bool(row.get("interrupted"))):
                raise ValueError(
                    f"UNCORROBORATED EXECUTION PROVENANCE on {ep_id} turn {orig_turn}: "
                    f"len(actions)={len(actions)}, interrupted={bool(row.get('interrupted'))} "
                    f"with neither subaction_results nor actions_executed!"
                )
            used_acts = actions[:exec_limit] if exec_limit is not None else actions
            if used_acts:
                orig_decision_turns += 1
            for s_i, act in enumerate(used_acts):
                valid_act = validate_pear_action(act)
                is_last = s_i == len(used_acts) - 1
                steps.append({
                    "orig_turn": orig_turn,
                    "state_before": row.get("state_before") if s_i == 0 else None,
                    "state_after": row.get("state_after") if is_last else None,
                    "action": valid_act,
                    "outcome": "stopped" if (row.get("interrupted") and is_last) else "reached",
                    "executed_steps": int(row.get("chunk_native_steps", 0)) // max(1, len(used_acts)),
                    "done": bool(row.get("done", False)) and is_last,
                    "images": list(turn_imgs) if s_i == 0 else [],
                    "reasoning_excerpt": str(row.get("reasoning_excerpt") or "") if s_i == 0 else "",
                    "orig_completion_tokens": int(row.get("completion_tokens", 0)) // max(1, len(used_acts)),
                })
    return steps, missing_images, orig_decision_turns


def group_steps_into_adaptive_chunks(
    steps: list[dict[str, Any]],
    *,
    max_chunk_k: int = 4,
    min_disp_cm: float = 4.0,
    min_rot_rad: float = 0.25,
    min_dir_cos: float = -0.25,
    near_target_z_cm: float | None = None,
) -> list[dict[str, Any]]:
    """Group atomic single-step transitions into adaptive 1..K action chunks.

    CRITICAL #6: Gripper transitions (`|width| > 1e-9`), contact/stall (`outcome not in ('reached','done')`),
    fine alignment (`< min_disp_cm`), and near-target final descent (`dz <= -0.5` with `z_after <= near_target_z_cm`
    or unknown `z`) are ALL isolated BEFORE appending to `cur_buf` so they are NEVER bundled into a multi-pose chunk!
    """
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

        # Near-target final descend guard: ANY descent `dz < 0.0` when `z_after` is unknown or `<= near_target_z_cm`!
        is_near_target_descend = False
        if near_target_z_cm is not None and vec[2] < 0.0:
            st_after = step.get("state_after") or {}
            st_before = step.get("state_before") or {}
            z_after = (st_after.get("arm") or {}).get("z") if isinstance(st_after, dict) else None
            if z_after is None and isinstance(st_before, dict):
                z_before = (st_before.get("arm") or {}).get("z")
                if z_before is not None:
                    z_after = float(z_before) + vec[2]
            if z_after is None or float(z_after) <= float(near_target_z_cm):
                is_near_target_descend = True

        # Isolate ALL safety/precision/contact steps BEFORE appending to free-space buffer!
        if is_grip or is_non_reached or is_fine or is_near_target_descend:
            flush_buf("free_space_single")
            if is_grip:
                reason = "precision_gripper"
            elif is_non_reached:
                reason = "contact_boundary"
            elif is_near_target_descend:
                reason = "precision_near_target_descend"
            else:
                reason = "precision_fine_align"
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

        if step.get("done"):
            flush_buf("free_space_single")

    flush_buf("free_space_single")
    return chunks


def _classify_chunk_phase(net_dx: float, net_dy: float, net_dz: float, grip_w: float, kind: str) -> tuple[str, str]:
    """Classify kinematic phase & gripper command strictly from executed chunk (zero-oracle, exact nonzero controller sign)."""
    if grip_w < 0.0:
        return "close", "grasp"
    if grip_w > 0.0:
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


def _actions_value_equal(a: dict[str, Any], b: dict[str, Any], *, tol: float = 1e-6) -> bool:
    for k in ("x", "y", "z", "roll", "pitch", "yaw"):
        if not math.isclose(float(a["arm"][k]), float(b["arm"][k]), rel_tol=0.0, abs_tol=tol):
            return False
    return math.isclose(float(a["gripper"]["width"]), float(b["gripper"]["width"]), rel_tol=0.0, abs_tol=tol)


def _format_concise_assistant_turn_with_meta(
    chunk: dict[str, Any],
    *,
    cot_mode: str = "grounded",
    max_grounded_words: int = 180,
    always_list: bool = False,
    instruction: str = "",
    excerpt_cap: int | None = None,
) -> tuple[str, bool, dict[str, Any]]:
    """Emit a Grounded CoT v2/v3 or template <think>...</think> + PEAR ```json block; returns `(text, used_grounded_cot, v3_meta)`."""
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
        f"Plan: chunk_k={k}, commanded net Δ=({net_dx:+.1f}, {net_dy:+.1f}, {net_dz:+.1f}) cm, "
        f"gripper={g_str}, phase={phase}."
    )

    used_grounded = False
    cot_meta: dict[str, Any] = {
        "has_paired_offsets": False,
        "has_2d_uv": False,
        "has_func_part": False,
        "template_fallback": True,
        "doubt_in_output": False,
        "word_count": 0,
    }
    if cot_mode == "grounded-v4":
        visual_cue, cot_meta = extract_grounded_visual_v4_with_meta(
            str(chunk.get("reasoning_excerpt") or ""),
            instruction=instruction,
            orig_turn=int(chunk.get("obs_orig_turn", 0)),
            excerpt_cap=excerpt_cap,
            max_words=max_grounded_words,
            strip_raw_plan=True,
        )
        if visual_cue:
            thought = f"{visual_cue}\n{plan_line}"
            used_grounded = True
        else:
            thought = plan_line
    elif cot_mode == "grounded-v3":
        # Only the chunk's first observed turn supplies native visual text (`chunk["reasoning_excerpt"]` comes from `steps[0]`)
        visual_cue, cot_meta = extract_grounded_visual_v3_with_meta(
            str(chunk.get("reasoning_excerpt") or ""),
            instruction=instruction,
            orig_turn=int(chunk.get("obs_orig_turn", 0)),
            excerpt_cap=excerpt_cap,
            max_words=max_grounded_words,
        )
        if visual_cue:
            thought = f"{visual_cue}\n{plan_line}"
            used_grounded = True
        else:
            thought = plan_line
    elif cot_mode == "grounded":
        visual_cue = extract_grounded_visual_sentences(
            str(chunk.get("reasoning_excerpt") or ""),
            max_words=max_grounded_words,
        )
        if visual_cue:
            # If raw 800-char excerpt stopped after x_offset without y_offset, add accurately labeled commanded motion
            if HAS_X_OFFSET_RE.search(visual_cue) and not HAS_Y_OFFSET_RE.search(visual_cue):
                plan_line = (
                    f"Commanded net Δ: Δx={net_dx:+.1f} cm, Δy={net_dy:+.1f} cm, Δz={net_dz:+.1f} cm. "
                    + plan_line
                )
            thought = f"{visual_cue} {plan_line}"
            used_grounded = True
            cot_meta["template_fallback"] = False
            cot_meta["has_paired_offsets"] = bool(V3_NUMERIC_X_RE.search(visual_cue) and V3_NUMERIC_Y_RE.search(visual_cue))
            cot_meta["doubt_in_output"] = bool(V3_CUT_RE.search(visual_cue))
            cot_meta["word_count"] = len(visual_cue.split())
        else:
            thought = plan_line
    else:
        thought = plan_line

    return f"<think>{thought}</think>\n```json\n{json.dumps(payload)}\n```", used_grounded, cot_meta


def _format_concise_assistant_turn(
    chunk: dict[str, Any],
    *,
    cot_mode: str = "grounded",
    max_grounded_words: int = 180,
    always_list: bool = False,
    instruction: str = "",
    excerpt_cap: int | None = None,
) -> tuple[str, bool]:
    """Backward-compatible 2-tuple wrapper around `_format_concise_assistant_turn_with_meta`."""
    txt, used_grounded, _ = _format_concise_assistant_turn_with_meta(
        chunk,
        cot_mode=cot_mode,
        max_grounded_words=max_grounded_words,
        always_list=always_list,
        instruction=instruction,
        excerpt_cap=excerpt_cap,
    )
    return txt, used_grounded


def _sanitize_observable_state(state: dict[str, Any] | None) -> dict[str, Any]:
    """Allowlist ONLY non-privileged observable robot state keys (`arm`, `gripper`) before serializing user prompt."""
    if not isinstance(state, dict):
        return {}
    clean: dict[str, Any] = {}
    if isinstance(state.get("arm"), dict):
        clean["arm"] = {
            k: state["arm"][k]
            for k in ("x", "y", "z", "roll", "pitch", "yaw")
            if k in state["arm"]
        }
    if isinstance(state.get("gripper"), dict):
        clean["gripper"] = {
            k: state["gripper"][k]
            for k in ("width",)
            if k in state["gripper"]
        }
    return clean


def _make_multimodal_user_msg(
    state: dict[str, dict[str, float]] | None,
    images: list[str],
    *,
    reminder: str,
    turn_idx: int,
    prev_chunk_summary: str,
) -> dict[str, Any]:
    safe_state = _sanitize_observable_state(state)
    text = json.dumps(safe_state) + "\n\n" + reminder
    fold_summary = (
        f"[Folded Turn {turn_idx}: executed {prev_chunk_summary}, "
        f"resulting {format_pear_state_compact(safe_state)}]"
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
    """Extract ordered image paths from clean messages and scan with unified strict oracle-leak validator."""
    imgs: list[str] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") in ("image_url", "image"):
                    p = blk.get("image") or (blk.get("image_url") or {}).get("url")
                    if p:
                        imgs.append(str(p))
    leaks = count_oracle_leaks_in_messages(messages)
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


def parse_excerpt_cap_map(spec: str | None) -> dict[str, int]:
    """Parse `--excerpt-cap-by-suite` like `libero_spatial:800,libero_object:3000,libero_goal:3000`."""
    out = dict(DEFAULT_EXCERPT_CAP_BY_SUITE)
    if not spec or not spec.strip():
        return out
    for item in spec.split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid --excerpt-cap-by-suite entry {tok!r}; expected '<suite>:<int>'")
        s_name, cap_s = tok.split(":", 1)
        s_name = s_name.strip()
        cap_v = int(cap_s.strip())
        if cap_v <= 0:
            raise ValueError(f"Invalid excerpt cap {cap_v} for {s_name!r}")
        out[s_name] = cap_v
    return out


def synthesize_episode_samples(
    ep_dir: Path,
    *,
    max_chunk_k: int = 4,
    min_disp_cm: float = 4.0,
    min_rot_rad: float = 0.25,
    min_dir_cos: float = -0.25,
    near_target_z_cm: float | None = None,
    visual_window: int = 2,
    fold_mode: str = "periodic",
    fold_period: int = 4,
    sample_granularity: str = "turn",
    cot_mode: str = "grounded",
    max_grounded_words: int = 180,
    only_success: bool = True,
    always_list: bool = False,
    strict_camera_names: bool = False,
    mask_noisy_targets: bool = False,
    excerpt_cap_by_suite: dict[str, int] | None = None,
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
    suite, init_state = resolve_canonical_episode_identity(res, ep_dir)
    result_turns_map: dict[int, list[str]] = {}
    result_exec_map: dict[int, int] = {}
    for tr_meta in (res.get("turns") or []):
        if isinstance(tr_meta, dict) and tr_meta.get("turn") is not None:
            t_k = int(tr_meta["turn"])
            if tr_meta.get("images"):
                result_turns_map[t_k] = list(tr_meta["images"])
            if tr_meta.get("actions_executed") is not None:
                result_exec_map[t_k] = tr_meta["actions_executed"]

    trace_rows = [json.loads(line) for line in tr_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps, missing_imgs, orig_decision_turns = _extract_atomic_steps(
        trace_rows, ep_dir, ep_id, result_turns_map, result_exec_map=result_exec_map
    )
    if not steps:
        return None, [], missing_imgs

    # Run deterministic seven-type trajectory quality audit on the UNCHANGED executed sequence
    total_native_steps_res = res.get("total_native_steps")
    audit = audit_episode_steps(
        steps,
        suite,
        total_native_steps=int(total_native_steps_res) if total_native_steps_res is not None else None,
    )
    masked_orig_turn_map: dict[int, list[str]] = audit["masked_orig_turns"] if (mask_noisy_targets and sample_granularity == "turn") else {}

    # Always group on the UNCHANGED sequence so we NEVER splice across a masked hole!
    chunks = group_steps_into_adaptive_chunks(
        steps,
        max_chunk_k=max_chunk_k,
        min_disp_cm=min_disp_cm,
        min_rot_rad=min_rot_rad,
        min_dir_cos=min_dir_cos,
        near_target_z_cm=near_target_z_cm,
    )

    cap_map = excerpt_cap_by_suite or DEFAULT_EXCERPT_CAP_BY_SUITE
    excerpt_cap = cap_map.get(suite)

    instruction = str(res.get("instruction") or str(res.get("task_name", "")).replace("_", " "))
    sys_prompt, reminder = build_pear_prompts(instruction, chunk_mode="adaptive", chunk_k=max_chunk_k)

    raw_history: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    folder = VisualFoldTracker(visual_window=visual_window, fold_mode=fold_mode, fold_period=fold_period)

    samples: list[dict[str, Any]] = []
    synth_est_tokens = 0
    total_leaks = 0
    grounded_turns = 0
    template_fallback_emitted = 0
    paired_offset_emitted = 0
    doubt_in_emitted = 0
    emitted_visual_words = 0
    masked_chunks_omitted = 0
    mask_reason_counts: Counter[str] = Counter()
    turns_missing_cur_frames = 0
    has_all_turn_images = True
    prev_summary = "init"

    for ci, ch in enumerate(chunks):
        raw_cur_imgs = list(ch.get("images") or [])
        cur_imgs, cams_ok = _validate_and_order_turn_cameras(
            raw_cur_imgs,
            int(ch["obs_orig_turn"]),
            strict_camera_names=strict_camera_names,
        )
        if not cams_ok:
            turns_missing_cur_frames += 1
            has_all_turn_images = False
        user_msg = _make_multimodal_user_msg(
            ch.get("state_before"),
            cur_imgs,
            reminder=reminder,
            turn_idx=ci,
            prev_chunk_summary=prev_summary,
        )
        raw_history.append(user_msg)

        # Apply exact Block-Periodic KV-Friendly Folding BEFORE emitting this decision turn!
        # ALWAYS advance folder & raw_history even if this target is masked (mask emission, not history!).
        folded_prefix, imgs_kept, prefix_mutated = folder.apply(raw_history)

        asst_txt, used_grounded, cot_meta = _format_concise_assistant_turn_with_meta(
            ch,
            cot_mode=cot_mode,
            max_grounded_words=max_grounded_words,
            always_list=always_list,
            instruction=instruction,
            excerpt_cap=excerpt_cap,
        )
        parsed = parse_pear_action_chunk(asst_txt, max_k=max_chunk_k)
        assert len(parsed) == len(ch["actions"]), "Synthesized chunk parse length mismatch"
        for p_act, orig_act in zip(parsed, ch["actions"]):
            assert _actions_value_equal(p_act, orig_act), (
                f"Synthesized action value mismatch on {ep_id} chunk {ci}: {p_act} vs {orig_act}"
            )

        asst_msg = {"role": "assistant", "content": asst_txt}
        raw_history.append(asst_msg)
        prev_summary = format_pear_chunk_compact([
            {"action": s["action"], "outcome": s.get("outcome", "reached")} for s in ch["steps"]
        ])

        # Check whether ANY step in this chunk was flagged for high-confidence target masking
        chunk_mask_reasons: list[str] = []
        for s in ch["steps"]:
            rs = masked_orig_turn_map.get(int(s["orig_turn"]))
            if rs:
                chunk_mask_reasons.extend(rs)

        if sample_granularity == "turn":
            turn_msgs = _normalize_messages_for_vlm(folded_prefix + [asst_msg])
            img_list, leaks = _collect_message_images_and_check_leaks(turn_msgs)
            total_leaks += leaks
            if chunk_mask_reasons:
                masked_chunks_omitted += 1
                for r in set(chunk_mask_reasons):
                    mask_reason_counts[r] += 1
                continue
            synth_est_tokens += max(1, len(asst_txt) // 4)
            if used_grounded:
                grounded_turns += 1
            else:
                template_fallback_emitted += 1
            if cot_meta.get("has_paired_offsets"):
                paired_offset_emitted += 1
            if cot_meta.get("doubt_in_output"):
                doubt_in_emitted += 1
            emitted_visual_words += int(cot_meta.get("word_count", 0))
            samples.append({
                "sample_id": f"{suite}_{ep_id}_c{ci:02d}",
                "episode_id": ep_id,
                "suite": suite,
                "task_id": res.get("task_id"),
                "trial_id": init_state,
                "init_state": init_state,
                "task_name": res.get("task_name", ""),
                "instruction": instruction,
                "chunk_turn": ci,
                "obs_orig_turn": ch["obs_orig_turn"],
                "source_orig_turns": [int(s["orig_turn"]) for s in ch["steps"]],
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
        else:
            synth_est_tokens += max(1, len(asst_txt) // 4)
            if used_grounded:
                grounded_turns += 1
            else:
                template_fallback_emitted += 1
            if cot_meta.get("has_paired_offsets"):
                paired_offset_emitted += 1
            if cot_meta.get("doubt_in_output"):
                doubt_in_emitted += 1
            emitted_visual_words += int(cot_meta.get("word_count", 0))

    if sample_granularity == "episode":
        ep_msgs = _normalize_messages_for_vlm([
            {k: v for k, v in m.items() if not k.startswith("_")} for m in raw_history
        ])
        img_list, leaks = _collect_message_images_and_check_leaks(ep_msgs)
        total_leaks += leaks
        samples.append({
            "sample_id": f"{suite}_{ep_id}",
            "episode_id": ep_id,
            "suite": suite,
            "task_id": res.get("task_id"),
            "trial_id": init_state,
            "init_state": init_state,
            "task_name": res.get("task_name", ""),
            "instruction": instruction,
            "orig_decision_calls": orig_decision_turns,
            "orig_atomic_actions": len(steps),
            "synth_decision_calls": len(chunks),
            "chunk_sizes": [len(c["actions"]) for c in chunks],
            "chunk_kinds": [c["kind"] for c in chunks],
            "num_images": len(img_list),
            "images": img_list,
            "messages": ep_msgs,
        })

    orig_tokens = sum(int(r.get("completion_tokens", 0)) for r in trace_rows)
    emitted_chunks = len(samples) if sample_granularity == "turn" else len(chunks)
    eligible_orig_decisions = orig_decision_turns - len(masked_orig_turn_map)
    ep_meta = {
        "episode_id": ep_id,
        "suite": suite,
        "task_id": res.get("task_id"),
        "init_state": init_state,
        "orig_decision_calls": orig_decision_turns,
        "eligible_orig_decisions": eligible_orig_decisions,
        "orig_atomic_actions": len(steps),
        "synth_decision_calls": len(chunks),
        "emitted_chunk_targets": emitted_chunks,
        "masked_orig_decisions": len(masked_orig_turn_map),
        "masked_chunks_omitted": masked_chunks_omitted,
        "mask_reason_counts": dict(mask_reason_counts),
        "audit_flags": {
            "failed_close_windows": len(audit["failed_close_windows"]),
            "repeated_open_turns": len(audit["repeated_open_turns"]),
            "oscillation_windows": len(audit["oscillation_windows"]),
            "micro_step_runs": len(audit["micro_step_runs"]),
            "contact_proxy_turns": len(audit["contact_proxy_turns"]),
            "post_release_finish": bool(audit["post_release_finish"]),
            "long_episode": bool(audit["long_episode"]),
            "near_native_budget": bool(audit["near_native_budget"]),
        },
        "chunk_sizes": [len(c["actions"]) for c in chunks],
        "chunk_kinds": [c["kind"] for c in chunks],
        "orig_output_tokens": orig_tokens,
        "synth_est_output_tokens": synth_est_tokens,
        "grounded_turns": grounded_turns,
        "template_fallback_turns": template_fallback_emitted,
        "paired_offset_turns": paired_offset_emitted,
        "doubt_in_emitted_turns": doubt_in_emitted,
        "emitted_visual_words": emitted_visual_words,
        "multimodal": has_all_turn_images,
        "turns_missing_cur_frames": turns_missing_cur_frames,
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


def compute_task_balanced_weights(samples: list[dict[str, Any]]) -> tuple[list[float], dict[str, Any]]:
    """Compute exact Section 4 task-balanced row draw probabilities `P_row`:

      Z_s = sum(n[s, t] ** 0.5 for t in nonempty_tasks[s])
      P_row = (1 / |S|) * (n[s, t] ** 0.5 / Z_s) / n[s, t] / m[e]

    where `n[s, t]` is unique eligible episodes for `(suite, task_id)` and `m[e]` is eligible emitted chunk targets in episode `e`.
    """
    if not samples:
        return [], {}
    ep_row_counts: Counter[tuple[str, str]] = Counter()
    suite_task_eps: dict[str, dict[str, set[str]]] = {}
    for s in samples:
        suite = str(s["suite"])
        task_k = str(s.get("task_id") if s.get("task_id") is not None else s.get("task_name", ""))
        ep_id = str(s["episode_id"])
        ep_row_counts[(suite, ep_id)] += 1
        suite_task_eps.setdefault(suite, {}).setdefault(task_k, set()).add(ep_id)

    num_suites = len(suite_task_eps)
    z_by_suite: dict[str, float] = {
        suite: sum(math.sqrt(len(eps)) for eps in tasks.values() if eps)
        for suite, tasks in suite_task_eps.items()
    }
    weights: list[float] = []
    for s in samples:
        suite = str(s["suite"])
        task_k = str(s.get("task_id") if s.get("task_id") is not None else s.get("task_name", ""))
        ep_id = str(s["episode_id"])
        n_st = len(suite_task_eps[suite][task_k])
        m_e = ep_row_counts[(suite, ep_id)]
        p_row = (1.0 / num_suites) * (math.sqrt(n_st) / z_by_suite[suite]) / n_st / m_e
        weights.append(p_row)

    total_w = sum(weights)
    if total_w > 0.0:
        weights = [w / total_w for w in weights]

    # Summarize per-suite & per-task mass
    suite_mass: dict[str, float] = Counter()
    task_mass: dict[str, dict[str, float]] = {}
    for s, w in zip(samples, weights):
        suite = str(s["suite"])
        task_k = str(s.get("task_id") if s.get("task_id") is not None else s.get("task_name", ""))
        suite_mass[suite] = suite_mass.get(suite, 0.0) + w
        task_mass.setdefault(suite, {})[task_k] = task_mass.get(suite, {}).get(task_k, 0.0) + w

    info = {
        "num_suites": num_suites,
        "suite_draw_mass": {k: round(v, 6) for k, v in sorted(suite_mass.items())},
        "task_draw_mass": {
            s: {t: round(v, 6) for t, v in sorted(tm.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 999, kv[0]))}
            for s, tm in sorted(task_mass.items())
        },
    }
    return weights, info


def systematic_balanced_resample(
    samples: list[dict[str, Any]],
    weights: list[float],
    *,
    seed: int = 42,
    target_size: int | None = None,
) -> list[dict[str, Any]]:
    """Deterministic seeded low-variance systematic resampling matching `P_row` on sorted manifest."""
    if not samples:
        return []
    n_out = len(samples) if target_size is None else int(target_size)
    order = sorted(
        range(len(samples)),
        key=lambda i: (
            str(samples[i].get("suite", "")),
            str(samples[i].get("task_id", "")),
            str(samples[i].get("episode_id", "")),
            int(samples[i].get("chunk_turn", 0)),
        ),
    )
    rng = random.Random(seed)
    u0 = rng.random() / n_out
    out: list[dict[str, Any]] = []
    cum = 0.0
    pos = 0
    for k in range(n_out):
        thresh = u0 + k / n_out
        while pos < len(order) - 1 and cum + weights[order[pos]] < thresh:
            cum += weights[order[pos]]
            pos += 1
        row_copy = dict(samples[order[pos]])
        row_copy["balanced_draw_idx"] = k
        out.append(row_copy)
    return out


def synthesize_dataset(
    input_dirs: list[Path],
    *,
    output_jsonl: Path | None = None,
    balanced_output_jsonl: Path | None = None,
    balanced_seed: int = 42,
    summary_json: Path | None = None,
    chunk_profile: str = "conservative",
    max_chunk_k: int = 4,
    min_disp_cm: float | None = None,
    min_rot_rad: float = 0.25,
    min_dir_cos: float | None = None,
    near_target_z_cm: float | None = None,
    forbid_eval_splits: str | None = None,
    require_forbid_eval_splits: bool = False,
    visual_window: int = 2,
    fold_mode: str = "periodic",
    fold_period: int = 4,
    sample_granularity: str = "turn",
    cot_mode: str = "grounded",
    max_grounded_words: int = 180,
    only_success: bool = True,
    always_list: bool = False,
    require_images: bool = False,
    strict_camera_names: bool = False,
    mask_noisy_targets: bool = False,
    excerpt_cap_by_suite: str | None = None,
) -> dict[str, Any]:
    eff_min_disp_cm, eff_min_dir_cos, eff_near_target_z_cm = resolve_chunk_profile(
        chunk_profile,
        min_disp_cm=min_disp_cm,
        min_dir_cos=min_dir_cos,
        near_target_z_cm=near_target_z_cm,
    )
    forbidden_map = parse_forbid_eval_splits(forbid_eval_splits)
    if require_forbid_eval_splits and not forbidden_map:
        raise ValueError(
            "EVAL-SPLIT GUARD ERROR: --require-forbid-eval-splits was set, "
            "but --forbid-eval-splits is empty/None!"
        )
    cap_map = parse_excerpt_cap_map(excerpt_cap_by_suite)

    # CRITICAL #5 & MODERATE #5: Fail-closed canonical `(suite, ep_id)` discovery;
    # on same-suite duplicates, prefer succeeded episode over failed rather than blind first-wins!
    ep_dirs_by_key: dict[tuple[str, str], tuple[Path, bool]] = {}
    duplicate_ep_keys = 0
    for root in input_dirs:
        for res_p in sorted(root.rglob("result.json")):
            ep_dir = res_p.parent
            if "frames" in ep_dir.parts:
                continue
            res_hdr = json.loads(res_p.read_text(encoding="utf-8"))
            suite, _init_s = resolve_canonical_episode_identity(res_hdr, ep_dir)
            ep_id = str(res_hdr.get("episode_id") or ep_dir.name)
            is_succ = bool(res_hdr.get("task_success"))
            key = (suite, ep_id)
            if key not in ep_dirs_by_key:
                ep_dirs_by_key[key] = (ep_dir, is_succ)
            else:
                duplicate_ep_keys += 1
                prev_dir, prev_succ = ep_dirs_by_key[key]
                if is_succ and not prev_succ:
                    ep_dirs_by_key[key] = (ep_dir, is_succ)

    ep_metas: list[dict[str, Any]] = []
    all_samples: list[dict[str, Any]] = []
    suite_scanned: Counter[str] = Counter()
    suite_succeeded: Counter[str] = Counter()
    suite_init_states: dict[str, set[int]] = {}
    scanned = 0
    succeeded = 0
    skipped_no_actions = 0
    total_missing_images = 0

    for (suite, _ep_id) in sorted(ep_dirs_by_key):
        ep_dir, _ = ep_dirs_by_key[(suite, _ep_id)]
        scanned += 1
        suite_scanned[suite] += 1
        res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        suite_c, init_state = resolve_canonical_episode_identity(res, ep_dir)
        _check_eval_split_forbidden(suite_c, init_state, forbidden_map, ep_dir)
        suite_init_states.setdefault(suite_c, set()).add(init_state)

        if res.get("task_success"):
            succeeded += 1
            suite_succeeded[suite_c] += 1
        meta, samples, miss = synthesize_episode_samples(
            ep_dir,
            max_chunk_k=max_chunk_k,
            min_disp_cm=eff_min_disp_cm,
            min_rot_rad=min_rot_rad,
            min_dir_cos=eff_min_dir_cos,
            near_target_z_cm=eff_near_target_z_cm,
            visual_window=visual_window,
            fold_mode=fold_mode,
            fold_period=fold_period,
            sample_granularity=sample_granularity,
            cot_mode=cot_mode,
            max_grounded_words=max_grounded_words,
            only_success=only_success,
            always_list=always_list,
            strict_camera_names=strict_camera_names,
            mask_noisy_targets=mask_noisy_targets,
            excerpt_cap_by_suite=cap_map,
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
        raise RuntimeError(f"ZERO-LEAK VIOLATION: detected {total_leaks} oracle-leak occurrences in synthesized SFT!")
    if total_missing_images > 0:
        raise RuntimeError(f"MISSING IMAGES VIOLATION: {total_missing_images} referenced PNGs missing or empty on disk!")

    multimodal_eps = sum(1 for m in ep_metas if m["multimodal"])
    total_turns_missing_cur_frames = sum(int(m.get("turns_missing_cur_frames", 0)) for m in ep_metas)
    if require_images and ep_metas and (multimodal_eps < len(ep_metas) or total_turns_missing_cur_frames > 0):
        raise RuntimeError(
            f"--require-images VIOLATION: {total_turns_missing_cur_frames} emitted decision turn(s) lack both current "
            f"RGB views ({multimodal_eps}/{len(ep_metas)} fully multimodal episodes)!"
        )

    # Compute Section 4 task-balanced sampling weights AFTER split validation & masking
    row_weights, balance_info = compute_task_balanced_weights(all_samples)
    for row, w in zip(all_samples, row_weights):
        row["sample_weight"] = round(w, 10)

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output_jsonl.write_text(
            "\n".join(json.dumps(s) for s in all_samples) + ("\n" if all_samples else ""),
            encoding="utf-8",
        )

    balanced_emitted = 0
    if balanced_output_jsonl is not None:
        balanced_rows = systematic_balanced_resample(all_samples, row_weights, seed=balanced_seed)
        balanced_emitted = len(balanced_rows)
        balanced_output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        balanced_output_jsonl.write_text(
            "\n".join(json.dumps(s) for s in balanced_rows) + ("\n" if balanced_rows else ""),
            encoding="utf-8",
        )

    orig_calls = sum(m["orig_decision_calls"] for m in ep_metas)
    eligible_orig_decisions = sum(m["eligible_orig_decisions"] for m in ep_metas)
    orig_atomic = sum(m["orig_atomic_actions"] for m in ep_metas)
    synth_calls = sum(m["synth_decision_calls"] for m in ep_metas)
    emitted_chunks = sum(m["emitted_chunk_targets"] for m in ep_metas)
    masked_orig_total = sum(m["masked_orig_decisions"] for m in ep_metas)
    masked_chunks_total = sum(m["masked_chunks_omitted"] for m in ep_metas)
    mask_reason_hist: Counter[str] = Counter()
    audit_flag_totals: Counter[str] = Counter()
    for m in ep_metas:
        mask_reason_hist.update(m.get("mask_reason_counts") or {})
        af = m.get("audit_flags") or {}
        for k, v in af.items():
            audit_flag_totals[k] += int(v)

    size_hist = Counter(k for m in ep_metas for k in m["chunk_sizes"])
    kind_hist = Counter(k for m in ep_metas for k in m["chunk_kinds"])
    orig_toks = sum(m["orig_output_tokens"] for m in ep_metas)
    synth_toks = sum(m["synth_est_output_tokens"] for m in ep_metas)
    grounded_turns = sum(int(m.get("grounded_turns", 0)) for m in ep_metas)
    template_fallback_turns = sum(int(m.get("template_fallback_turns", 0)) for m in ep_metas)
    paired_offset_turns = sum(int(m.get("paired_offset_turns", 0)) for m in ep_metas)
    doubt_in_emitted = sum(int(m.get("doubt_in_emitted_turns", 0)) for m in ep_metas)
    total_visual_words = sum(int(m.get("emitted_visual_words", 0)) for m in ep_metas)
    total_img_refs = sum(int(s.get("num_images", 0)) for s in all_samples)

    # Per-suite breakdown for multi-suite auditing
    per_suite: dict[str, dict[str, Any]] = {}
    for s_name in sorted(suite_scanned.keys()):
        s_metas = [m for m in ep_metas if m.get("suite") == s_name]
        s_orig = sum(m["orig_decision_calls"] for m in s_metas)
        s_elig = sum(m["eligible_orig_decisions"] for m in s_metas)
        s_atomic = sum(m["orig_atomic_actions"] for m in s_metas)
        s_synth = sum(m["synth_decision_calls"] for m in s_metas)
        s_emit = sum(m["emitted_chunk_targets"] for m in s_metas)
        s_sizes = Counter(k for m in s_metas for k in m["chunk_sizes"])
        s_samples = sum(1 for s in all_samples if s.get("suite") == s_name)
        s_inits = sorted(suite_init_states.get(s_name, set()))
        s_grounded = sum(int(m.get("grounded_turns", 0)) for m in s_metas)
        s_fallback = sum(int(m.get("template_fallback_turns", 0)) for m in s_metas)
        s_paired = sum(int(m.get("paired_offset_turns", 0)) for m in s_metas)
        s_doubt = sum(int(m.get("doubt_in_emitted_turns", 0)) for m in s_metas)
        s_vwords = sum(int(m.get("emitted_visual_words", 0)) for m in s_metas)
        per_suite[s_name] = {
            "episodes_scanned": int(suite_scanned[s_name]),
            "episodes_succeeded": int(suite_succeeded[s_name]),
            "episodes_synthesized": len(s_metas),
            "source_decisions": s_orig,
            "eligible_orig_decisions": s_elig,
            "samples_emitted": s_samples,
            "emitted_chunk_targets": s_emit,
            "masked_chunks_omitted": sum(m["masked_chunks_omitted"] for m in s_metas),
            "orig_decision_calls": s_orig,
            "orig_atomic_actions": s_atomic,
            "synth_decision_calls": s_synth,
            "decision_call_reduction_pct": round(100.0 * (1.0 - s_synth / s_orig), 2) if s_orig else 0.0,
            "avg_chunk_size": round(s_atomic / s_synth, 4) if s_synth else 0.0,
            "chunk_size_histogram": {str(k): int(v) for k, v in sorted(s_sizes.items())},
            "grounded_turns": s_grounded,
            "template_fallback_turns": s_fallback,
            "paired_offset_turns": s_paired,
            "doubt_in_emitted_turns": s_doubt,
            "avg_visual_words_per_emitted": round(s_vwords / max(1, s_emit), 2),
            "init_states_min": s_inits[0] if s_inits else None,
            "init_states_max": s_inits[-1] if s_inits else None,
            "init_states_count": len(s_inits),
        }

    summary = {
        "input_dirs": [str(p) for p in input_dirs],
        "chunk_profile": chunk_profile,
        "max_chunk_k": max_chunk_k,
        "min_disp_cm": eff_min_disp_cm,
        "min_dir_cos": eff_min_dir_cos,
        "near_target_z_cm": eff_near_target_z_cm,
        "forbid_eval_splits": forbid_eval_splits or "",
        "require_forbid_eval_splits": require_forbid_eval_splits,
        "strict_camera_names": strict_camera_names,
        "mask_noisy_targets": mask_noisy_targets,
        "excerpt_cap_by_suite": cap_map,
        "eval_split_overlap": 0 if forbidden_map else "unchecked",
        "duplicate_ep_keys_resolved": duplicate_ep_keys,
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
        "turns_missing_cur_frames": total_turns_missing_cur_frames,
        "source_decisions": orig_calls,
        "eligible_orig_decisions": eligible_orig_decisions,
        "masked_orig_decisions": masked_orig_total,
        "synth_decision_calls": synth_calls,
        "emitted_chunk_targets": emitted_chunks,
        "masked_chunks_omitted": masked_chunks_total,
        "mask_reason_histogram": dict(sorted(mask_reason_hist.items())),
        "audit_flag_totals": dict(sorted(audit_flag_totals.items())),
        "samples_emitted": len(all_samples),
        "balanced_samples_emitted": balanced_emitted,
        "sampling_balance": balance_info,
        "grounded_turns": grounded_turns,
        "template_fallback_turns": template_fallback_turns,
        "paired_offset_turns": paired_offset_turns,
        "doubt_in_emitted_turns": doubt_in_emitted,
        "avg_visual_words_per_emitted": round(total_visual_words / max(1, emitted_chunks), 2),
        "total_image_refs": total_img_refs,
        "missing_images": total_missing_images,
        "oracle_leaks": total_leaks,
        "skipped_missing_actions": skipped_no_actions,
        "orig_decision_calls": orig_calls,
        "orig_atomic_actions": orig_atomic,
        "decision_call_reduction_pct": round(100.0 * (1.0 - synth_calls / orig_calls), 2) if orig_calls else 0.0,
        "avg_chunk_size": round(orig_atomic / synth_calls, 4) if synth_calls else 0.0,
        "chunk_size_histogram": {str(k): int(v) for k, v in sorted(size_hist.items())},
        "chunk_kind_histogram": dict(sorted(kind_hist.items())),
        "orig_output_tokens_total": orig_toks,
        "synth_est_output_tokens_total": synth_toks,
        "avg_synth_tokens_per_turn": round(synth_toks / max(1, emitted_chunks), 1),
        "token_reduction_factor": round(orig_toks / synth_toks, 2) if synth_toks else 0.0,
        "per_suite": per_suite,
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

        # Shard 1, Ep 2 (FAILED): skipped cleanly (with canonical suite & trial_id)
        ep2 = shard1 / "ep_libero_spatial_t01_s05"
        ep2.mkdir()
        (ep2 / "result.json").write_text(
            json.dumps({
                "episode_id": "ep_libero_spatial_t01_s05",
                "suite": "libero_spatial",
                "task_id": 1,
                "trial_id": 5,
                "task_success": False,
            }),
            encoding="utf-8",
        )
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
        assert summ["eval_split_overlap"] == "unchecked", "Omitted --forbid-eval-splits must report 'unchecked'!"
        # With CRITICAL #6 isolation of `stopped` step 6, 10 steps -> 8 chunks: [3, 1, 1, 1, 1(contact), 1, 1, 1]
        assert summ["orig_decision_calls"] == 10 and summ["synth_decision_calls"] == 8
        assert summ["samples_emitted"] == 8 and summ["decision_call_reduction_pct"] == 20.0
        assert summ["grounded_turns"] == 8 and summ["template_fallback_turns"] == 0

        samples = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(samples) == 8
        t0_asst = samples[0]["messages"][-1]["content"]
        t1_asst = samples[1]["messages"][-1]["content"]
        # Verify Turn-0 boilerplate is STRIPPED while scene layout + Plan anchor are PRESERVED!
        assert "Let me understand" not in t0_asst and "+x points toward" not in t0_asst
        assert "Top-left: black bowl" in t0_asst and "Bottom-left: white plate" in t0_asst
        assert "Plan: chunk_k=3, commanded net Δ=" in t0_asst
        # Verify Turn 1+ preserves BOTH x offset AND y offset + analytical Plan anchor!
        assert "(365, 175)" in t1_asst and "x offset" in t1_asst and "y offset" in t1_asst
        assert "Plan: chunk_k=1, commanded net Δ=" in t1_asst
        # Verify x-only truncated excerpt triggers accurately labeled Commanded net Δ (NOT misleading target offset)!
        x_only_chunk = {
            "kind": "free_space_single",
            "actions": [_mk_act(-4.4, 24.0, 0.0, 0.0)],
            "state_before": st,
            "reasoning_excerpt": "In the wrist camera, bowl at (460, 280). x offset = -4.4 cm.",
        }
        x_only_txt, _ = _format_concise_assistant_turn(x_only_chunk, cot_mode="grounded")
        assert "Commanded net Δ: Δx=-4.4 cm, Δy=+24.0 cm" in x_only_txt
        assert "Full target offset" not in x_only_txt
        # Verify truncated char-800 fragment stripping & template mode backward compatibility
        trunc_raw = "In the agentview camera, the black bowl is top-left near the ramekin. " + ("word " * 160) + "incomp"
        cleaned_g = extract_grounded_visual_sentences(trunc_raw)
        assert "incomp" not in cleaned_g and "black bowl" in cleaned_g
        summ_tpl = synthesize_dataset(dirs, cot_mode="template", require_images=True)
        assert summ_tpl["grounded_turns"] == 0 and summ_tpl["samples_emitted"] == 8

        # Turn 0 has 2 imgs (init), Turn 5 has 12 imgs (0..5 unfolded, W+M-1=5), Turn 6 triggers fold -> 6 imgs ([init + last 2])!
        assert samples[0]["num_images"] == 2
        assert samples[5]["num_images"] == 12 and samples[5]["folded_cutoff"] == 0
        assert samples[6]["num_images"] == 6 and samples[6]["folded_cutoff"] == 4 and samples[6]["prefix_mutated"]
        assert all(Path(p).is_file() for s in samples for p in s["images"])

        # CRITICAL #6 Counterexamples:
        st_hi = {"arm": {"x": 40.0, "y": 0.0, "z": 18.0, "roll": -3.14, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 8.0}}
        st_lo = {"arm": {"x": 40.0, "y": 0.0, "z": 6.5, "roll": -3.14, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 8.0}}

        # 6a. `[reached, stopped, reached]` MUST produce `[[reached], [stopped], [reached]]`!
        rsr_steps = [
            {"orig_turn": 0, "state_before": st_hi, "state_after": st_hi, "action": _mk_act(5.0, 0.0, 0.0, 0.0), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},
            {"orig_turn": 1, "state_before": st_hi, "state_after": st_hi, "action": _mk_act(5.0, 0.0, 0.0, 0.0), "outcome": "stopped", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},
            {"orig_turn": 2, "state_before": st_hi, "state_after": st_hi, "action": _mk_act(5.0, 0.0, 0.0, 0.0), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},
        ]
        c_rsr = group_steps_into_adaptive_chunks(rsr_steps, min_disp_cm=2.0, min_dir_cos=-0.50, near_target_z_cm=8.0)
        assert [len(c["actions"]) for c in c_rsr] == [1, 1, 1] and c_rsr[1]["kind"] == "contact_boundary", f"Failed [reached,stopped,reached]: {c_rsr}"

        # 6b. `width=-1e-9` (exact nonzero controller sign!) MUST isolate as standalone `precision_gripper`!
        grip_tiny_steps = [
            {"orig_turn": 0, "state_before": st_hi, "state_after": st_hi, "action": _mk_act(5.0, 0.0, 0.0, 0.0), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},
            {"orig_turn": 1, "state_before": st_hi, "state_after": st_hi, "action": _mk_act(5.0, 0.0, 0.0, -1e-9), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},
            {"orig_turn": 2, "state_before": st_hi, "state_after": st_hi, "action": _mk_act(5.0, 0.0, 0.0, 0.0), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},
        ]
        c_gt = group_steps_into_adaptive_chunks(grip_tiny_steps, min_disp_cm=2.0, min_dir_cos=-0.50, near_target_z_cm=8.0)
        assert [len(c["actions"]) for c in c_gt] == [1, 1, 1] and c_gt[1]["kind"] == "precision_gripper", f"Failed width=-1e-9 isolation: {c_gt}"

        # 6c. `balanced` merges 2.5cm + cos=-0.40 free space, splits ANY low/unknown-z descent (incl. dz=-0.49)!
        bal_steps = [
            {"orig_turn": 0, "state_before": st_hi, "state_after": st_hi, "action": _mk_act(2.5, 0.0, 0.0, 0.0), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},
            {"orig_turn": 1, "state_before": st_hi, "state_after": st_hi, "action": _mk_act(-1.0, 2.3, 0.0, 0.0), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},
            {"orig_turn": 2, "state_before": st_hi, "state_after": st_lo, "action": _mk_act(3.0, 0.0, -0.49, 0.0), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},  # dz=-0.49 at z<=8cm -> MUST stay k=1!
            {"orig_turn": 3, "state_before": None, "state_after": None, "action": _mk_act(3.0, 0.0, -0.1, 0.0), "outcome": "reached", "executed_steps": 8, "done": False, "images": [], "reasoning_excerpt": ""},  # unknown z descent -> MUST stay k=1!
        ]
        c_bal = group_steps_into_adaptive_chunks(bal_steps, min_disp_cm=2.0, min_dir_cos=-0.50, near_target_z_cm=8.0)
        assert [len(c["actions"]) for c in c_bal] == [2, 1, 1], f"Balanced merge/split mismatch: {c_bal}"
        assert c_bal[1]["kind"] == "precision_near_target_descend" and c_bal[2]["kind"] == "precision_near_target_descend"

        # CRITICAL #7 Counterexamples:
        # 7a. `actions_executed=1` present ONLY in `result.turns` -> emits ONLY 1 step; negative count raises ValueError!
        ex_steps, _, ex_turns = _extract_atomic_steps(
            [{
                "turn": 0,
                "actions": [_mk_act(5, 0, 0), _mk_act(5, 0, 0), _mk_act(5, 0, 0)],
                "interrupted": True,
                "state_before": st_hi,
                "state_after": st_hi,
            }],
            ep1,
            ep1_id,
            {},
            result_exec_map={0: 1},
        )
        assert len(ex_steps) == 1 and ex_turns == 1 and ex_steps[0]["outcome"] == "stopped", f"Emitted unexecuted actions: {ex_steps}"
        try:
            _extract_atomic_steps(
                [{"turn": 0, "actions": [_mk_act(5, 0, 0)], "actions_executed": -1}],
                ep1,
                ep1_id,
                {},
            )
            raise AssertionError("Negative actions_executed=-1 should have raised ValueError!")
        except ValueError as exc:
            assert "INVALID actions_executed" in str(exc)
        # 7a-ii. Multi-action or interrupted turn WITHOUT subaction_results or actions_executed MUST fail closed!
        try:
            _extract_atomic_steps(
                [{"turn": 0, "actions": [_mk_act(5, 0, 0), _mk_act(5, 0, 0)]}],
                ep1,
                ep1_id,
                {},
            )
            raise AssertionError("Multi-action turn without execution provenance should have raised ValueError!")
        except ValueError as exc:
            assert "UNCORROBORATED EXECUTION PROVENANCE" in str(exc)
        # 7b. Distinct current-turn camera check: reject duplicate agentview, reject cross-turn pair, canonically order [agentview, wrist]!
        dup_av = str((frames_dir / "t000_agentview.png").resolve())
        real_wr = str((frames_dir / "t000_wrist.png").resolve())
        next_wr = str((frames_dir / "t001_wrist.png").resolve())
        ordered_cams, ok_swapped = _validate_and_order_turn_cameras([real_wr, dup_av], orig_turn=0)
        assert ok_swapped and ordered_cams == [dup_av, real_wr], f"Failed canonical [agentview, wrist] reorder: {ordered_cams}"
        assert _validate_and_order_turn_cameras([dup_av, dup_av], orig_turn=0)[1] is False
        assert _validate_and_order_turn_cameras([dup_av, next_wr], orig_turn=0)[1] is False, "Cross-turn pair must be rejected!"

        # CRITICAL #8 Counterexamples: `"reward": 1` stripped by state allowlist AND caught by unified leak scanner!
        dirty_st = {**st_hi, "reward": 1, "task_success": True}
        clean_st = _sanitize_observable_state(dirty_st)
        assert "reward" not in clean_st and "task_success" not in clean_st and set(clean_st.keys()) == {"arm", "gripper"}
        assert count_oracle_leaks_in_messages([{"role": "assistant", "content": "Task success reported."}]) > 0
        assert count_oracle_leaks_in_messages([{"role": "assistant", "content": "The simulator returned reward=1."}]) > 0
        assert count_oracle_leaks_in_messages([{"role": "user", "content": '{"arm": {"x": 0}, "reward": 1}'}]) > 0
        assert extract_grounded_visual_sentences("Task success reported. The simulator returned reward=1.") == ""

        # CRITICAL #5 Counterexample: negative trial_id=-50 MUST be rejected!
        bad_neg = root / "bad_neg" / "t00_sneg"
        bad_neg.mkdir(parents=True)
        (bad_neg / "result.json").write_text(
            json.dumps({"episode_id": "t00_sneg", "suite": "libero_spatial", "trial_id": -50, "task_success": True}),
            encoding="utf-8",
        )
        (bad_neg / "trace.jsonl").write_text("", encoding="utf-8")
        try:
            synthesize_dataset([root / "bad_neg"], forbid_eval_splits="libero_spatial:0-4")
            raise AssertionError("Negative trial_id=-50 should have failed closed!")
        except ValueError as exc:
            assert "negative" in str(exc)

        # CRITICAL #5 Counterexamples: Multi-suite mixing + fail-closed `shard_0` missing suite + conflicting trial_id/init_state!
        ms_sp = root / "ms_spatial"
        ms_ob = root / "ms_object"
        for s_root, s_name, init_s in ((ms_sp, "libero_spatial", 5), (ms_ob, "libero_object", 3)):
            ep_d = s_root / "t00_s05"
            fr_d = s_root / "frames" / "t00_s05"
            ep_d.mkdir(parents=True)
            fr_d.mkdir(parents=True)
            for cam in ("agentview", "wrist"):
                (fr_d / f"t000_{cam}.png").write_bytes(b"\x89PNG\r\n\x1a\nMOCKPNGDATA")
            rels = ["frames/t00_s05/t000_agentview.png", "frames/t00_s05/t000_wrist.png"]
            (ep_d / "result.json").write_text(
                json.dumps({
                    "episode_id": "t00_s05",
                    "suite": s_name,
                    "task_id": 0,
                    "trial_id": init_s,
                    "instruction": f"task on {s_name}",
                    "task_success": True,
                    "turns": [{"turn": 0, "images": rels}],
                }),
                encoding="utf-8",
            )
            (ep_d / "trace.jsonl").write_text(
                json.dumps({
                    "turn": 0,
                    "images": rels,
                    "completion_tokens": 300,
                    "state_before": st_hi,
                    "state_after": st_hi,
                    "actions": [_mk_act(5.0, 0.0, 0.0, 0.0)],
                    "reasoning_excerpt": "Object at (200, 200), x offset = +5.0 cm, y offset = +0.0 cm.",
                    "subaction_results": [{"action": _mk_act(5.0, 0.0, 0.0, 0.0), "outcome": "done", "executed_steps": 10, "done": True, "state_after": st_hi}],
                    "done": True,
                    "success": True,
                }) + "\n",
                encoding="utf-8",
            )
        forbid_spec = "libero_spatial:0-4,libero_object:0-2,libero_goal:0-2,libero_10:0-99"
        ms_summ = synthesize_dataset(
            [ms_sp, ms_ob],
            chunk_profile="balanced",
            forbid_eval_splits=forbid_spec,
            require_images=True,
        )
        assert ms_summ["episodes_synthesized"] == 2, f"Multi-suite colliding dir name dropped: {ms_summ}"
        assert set(ms_summ["per_suite"].keys()) == {"libero_spatial", "libero_object"}
        assert ms_summ["eval_split_overlap"] == 0 and ms_summ["chunk_profile"] == "balanced"

        # Missing `suite` under `shard_0` at trial_id=1 MUST fail closed!
        bad_nosuite = root / "bad_shard_0" / "t00_s01"
        bad_nosuite.mkdir(parents=True)
        (bad_nosuite / "result.json").write_text(
            json.dumps({"episode_id": "t00_s01", "task_id": 0, "trial_id": 1, "task_success": True}),
            encoding="utf-8",
        )
        (bad_nosuite / "trace.jsonl").write_text("", encoding="utf-8")
        try:
            synthesize_dataset([root / "bad_shard_0"], forbid_eval_splits=forbid_spec)
            raise AssertionError("Missing suite under shard_0 should have failed closed!")
        except ValueError as exc:
            assert "EVAL-SPLIT IDENTITY ERROR" in str(exc)

        # Conflicting trial_id=1 vs init_state=9 MUST fail closed!
        bad_conf = root / "bad_conf" / "t00_s01"
        bad_conf.mkdir(parents=True)
        (bad_conf / "result.json").write_text(
            json.dumps({"episode_id": "t00_s01", "suite": "libero_spatial", "trial_id": 1, "init_state": 9, "task_success": True}),
            encoding="utf-8",
        )
        (bad_conf / "trace.jsonl").write_text("", encoding="utf-8")
        try:
            synthesize_dataset([root / "bad_conf"], forbid_eval_splits=forbid_spec)
            raise AssertionError("Conflicting trial_id/init_state should have failed closed!")
        except ValueError as exc:
            assert "conflicting" in str(exc)

        # Overlapping init_state=2 on libero_object raises ValueError!
        bad_ob = root / "bad_object" / "t00_s02"
        bad_ob.mkdir(parents=True)
        (bad_ob / "result.json").write_text(
            json.dumps({"episode_id": "t00_s02", "suite": "libero_object", "task_id": 0, "trial_id": 2, "task_success": True}),
            encoding="utf-8",
        )
        (bad_ob / "trace.jsonl").write_text("", encoding="utf-8")
        try:
            synthesize_dataset([root / "bad_object"], forbid_eval_splits=forbid_spec)
            raise AssertionError("libero_object init_state=2 should have triggered --forbid-eval-splits!")
        except ValueError as exc:
            assert "EVAL-SPLIT CONTAMINATION" in str(exc)

        # ------------------------------------------------------------------
        # Grounded CoT v3 + Section 4 Masking + Section 5.4 Strict Gate Tests
        # ------------------------------------------------------------------
        # 1) Soup-can X / doubt-interrupt / Y bridge (object_t00_s11 T3 style)
        soup_raw = (
            "In the wrist camera, the alphabet soup can lid is centered at (240, 225). "
            "x offset = 1.64 cm. "
            "Wait, let me double check the center. "
            "y offset: (240 - 240) = 0 cm."
        )
        soup_v3 = extract_grounded_visual_v3(
            soup_raw,
            instruction="pick up the alphabet soup and place it in the basket",
            orig_turn=3,
            excerpt_cap=3000,
        )
        assert "(240, 225)" in soup_v3 and "1.64" in soup_v3 and "y offset" in soup_v3.lower(), soup_v3
        assert not V3_CUT_RE.search(soup_v3), soup_v3

        # 2) Stove corrected coordinates & cross-scale rejection (goal_t01_s26 T7 style)
        stove_raw = (
            "The stove is at (375, 300) in the wrist image. "
            "Using offset math: x = -4.8 cm, y = +11 cm. "
            "Wait, actually with a new scale the stove is at (390, 315). "
            "x offset = -9.2 cm. y offset = +15.0 cm."
        )
        stove_v3 = extract_grounded_visual_v3(
            stove_raw,
            instruction="put the bowl on the stove",
            orig_turn=7,
            excerpt_cap=3000,
        )
        assert "(375, 300)" in stove_v3 and "-4.8" in stove_v3 and "+11" in stove_v3, stove_v3
        assert "(390, 315)" not in stove_v3 and "-9.2" not in stove_v3, stove_v3

        # 3) Stove knob + yaw cue preserved on 'turn on the stove'
        knob_raw = (
            "The stove knob is at (260, 210) in the wrist camera. "
            "Rotate yaw +1.57 rad on the knob to turn it on. "
            "Wait, let me check again if it turned."
        )
        knob_v3 = extract_grounded_visual_v3(
            knob_raw,
            instruction="turn on the stove",
            orig_turn=5,
            excerpt_cap=3000,
        )
        assert "knob" in knob_v3.lower() and "yaw" in knob_v3.lower() and not V3_CUT_RE.search(knob_v3), knob_v3

        # 4) Wine rack slats cue preserved
        rack_raw = (
            "The wine rack slats are visible at (290, 180) in the wrist view. "
            "Align the wine bottle slot over the rack. Hold on, check height."
        )
        rack_v3 = extract_grounded_visual_v3(
            rack_raw,
            instruction="put the wine bottle on top of the wine rack",
            orig_turn=6,
            excerpt_cap=3000,
        )
        assert "rack" in rack_v3.lower() and not V3_CUT_RE.search(rack_v3), rack_v3

        # 5) Cap-cut partial Y rejected (never emit orphaned X without Y!)
        cap_raw = (
            "The black bowl is at (300, 180) in the wrist camera. "
            "x offset = +4.2 cm. y offset = +3."
        )
        cap_v3 = extract_grounded_visual_v3(
            cap_raw,
            instruction="pick up the black bowl and place it on the plate",
            orig_turn=2,
            excerpt_cap=len(cap_raw),
        )
        assert not (bool(V3_NUMERIC_X_RE.search(cap_v3)) != bool(V3_NUMERIC_Y_RE.search(cap_v3))), cap_v3
        assert "(300, 180)" in cap_v3, cap_v3

        # 6) Mixed calibration + handle semicolon split survives
        mix_raw = (
            "+x points toward the bottom of the image; the top drawer handle is centered at (255, 190). "
            "Pull the handle straight back."
        )
        mix_v3 = extract_grounded_visual_v3(
            mix_raw,
            instruction="open the top drawer and put the bowl inside",
            orig_turn=1,
            excerpt_cap=3000,
        )
        assert "handle" in mix_v3.lower() and "(255, 190)" in mix_v3 and "+x points toward" not in mix_v3.lower(), mix_v3

        # 7) Strict camera filename validation rejects opaque ["A.png", "B.png"] while keeping legacy default compat
        assert _validate_and_order_turn_cameras(["A.png", "B.png"], 2, strict_camera_names=False)[1] is True
        assert _validate_and_order_turn_cameras(["A.png", "B.png"], 2, strict_camera_names=True)[1] is False
        ord_strict, ok_strict = _validate_and_order_turn_cameras(
            ["/tmp/t002_wrist.png", "/tmp/t002_agentview.png"], 2, strict_camera_names=True
        )
        assert ok_strict is True and ord_strict == ["/tmp/t002_agentview.png", "/tmp/t002_wrist.png"]

        # 8) `--require-forbid-eval-splits` rejects empty/None
        try:
            synthesize_dataset([shard0], forbid_eval_splits=None, require_forbid_eval_splits=True)
            raise AssertionError("Expected require_forbid_eval_splits to reject None!")
        except ValueError as exc:
            assert "EVAL-SPLIT GUARD ERROR" in str(exc)

        # 9) Mask failed close + empty lift while keeping recovery observation, action JSON, index & folding intact
        retry_ep = root / "retry_shard" / "ep_libero_object_t01_s16"
        retry_ep.mkdir(parents=True)
        retry_frames = root / "retry_shard" / "frames" / "ep_libero_object_t01_s16"
        retry_frames.mkdir(parents=True)
        def _st(x: float, y: float, z: float, w: float) -> dict[str, Any]:
            return {"arm": {"x": x, "y": y, "z": z, "roll": -3.14, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": w}}
        retry_seq = [
            (_mk_act(0.0, 0.0, 0.0, -8.0), _st(40.0, 10.0, 5.0, 8.0), _st(40.0, 10.0, 5.0, 0.3)),  # 0: failed close (MASK)
            (_mk_act(0.0, 0.0, 10.0, 0.0), _st(40.0, 10.0, 5.0, 0.3), _st(40.0, 10.0, 15.0, 0.2)), # 1: empty lift (MASK)
            (_mk_act(0.0, 0.0, 0.0, 8.0), _st(40.0, 10.0, 15.0, 0.2), _st(40.0, 10.0, 15.0, 8.0)), # 2: recovery reopen (KEEP)
            (_mk_act(1.0, 0.0, -10.0, 0.0), _st(40.0, 10.0, 15.0, 8.0), _st(41.0, 10.0, 5.0, 8.0)), # 3: recovery descend (KEEP)
            (_mk_act(0.0, 0.0, 0.0, -8.0), _st(41.0, 10.0, 5.0, 8.0), _st(41.0, 10.0, 5.0, 4.3)), # 4: second close grasps (KEEP)
            (_mk_act(0.0, 0.0, 10.0, 0.0), _st(41.0, 10.0, 5.0, 4.3), _st(41.0, 10.0, 15.0, 4.3)), # 5: real lift (KEEP)
        ]
        r_turns_meta, r_trace_lines = [], []
        for idx, (act, sb, sa) in enumerate(retry_seq):
            rels = []
            for cam in ("agentview", "wrist"):
                fn = f"t{idx:03d}_{cam}.png"
                (retry_frames / fn).write_bytes(b"\x89PNG\r\n\x1a\nMOCKPNGDATA")
                rels.append(f"frames/ep_libero_object_t01_s16/{fn}")
            r_turns_meta.append({"turn": idx, "images": rels, "actions_executed": 1})
            r_trace_lines.append(json.dumps({
                "turn": idx, "images": rels, "completion_tokens": 300,
                "state_before": sb, "state_after": sa, "actions": [act], "actions_executed": 1,
                "reasoning_excerpt": "The ketchup bottle is at (245, 230) in the wrist view. Wait, let me double check.",
                "subaction_results": [{"action": act, "outcome": "reached", "executed_steps": 10, "done": idx == 5, "state_after": sa}],
                "done": idx == 5, "success": idx == 5,
            }))
        (retry_ep / "result.json").write_text(json.dumps({
            "episode_id": "ep_libero_object_t01_s16", "suite": "libero_object", "task_id": 1, "trial_id": 16,
            "instruction": "pick up the ketchup and place it in the basket", "task_success": True, "turns": r_turns_meta,
        }), encoding="utf-8")
        (retry_ep / "trace.jsonl").write_text("\n".join(r_trace_lines) + "\n", encoding="utf-8")

        retry_meta, retry_samples, _ = synthesize_episode_samples(
            retry_ep,
            max_chunk_k=4,
            min_disp_cm=2.0,
            min_dir_cos=-0.50,
            near_target_z_cm=8.0,
            cot_mode="grounded-v3",
            strict_camera_names=True,
            mask_noisy_targets=True,
        )
        assert retry_meta is not None
        assert retry_meta["masked_orig_decisions"] == 2 and retry_meta["masked_chunks_omitted"] == 2
        assert [s["obs_orig_turn"] for s in retry_samples] == [2, 3, 4, 5], [s["obs_orig_turn"] for s in retry_samples]
        # Recovery reopen (orig turn 2) MUST still carry prior 2 turns in history (system + 3 user + 3 assistant = 7 msgs!)
        assert len(retry_samples[0]["messages"]) == 7, len(retry_samples[0]["messages"])
        assert retry_samples[0]["chunk_turn"] == 2

        # 10) Grounded CoT v4 prefix-preserving first-pass cutoff preserves full (u,v)->px->scale->cm chain & cuts self-doubt!
        v4_raw = (
            "In the wrist camera (pointing down), the black bowl next to the ramekin is at (255, 240). "
            "The center is (240, 240). So the target is right (+y) by 15 px, vertically centered. "
            "Scale at z=30 cm: ~0.125 cm/px. 15 px * 0.125 = 1.9 cm. So y +2, x ~0. "
            "Actually, let me double check the pixel coordinates and recalculate from scratch."
        )
        v4_out = extract_grounded_visual_v4(
            v4_raw,
            instruction="pick up the black bowl next to the ramekin and place it on the plate",
            orig_turn=3,
            excerpt_cap=800,
            max_words=160,
        )
        assert "(255, 240)" in v4_out and "0.125 cm/px" in v4_out and "1.9 cm" in v4_out, v4_out
        assert "double check" not in v4_out.lower() and not V3_CUT_RE.search(v4_out), v4_out

    print(
        "SYNTHESIZE_CHUNK_SFT_SELF_TEST_OK: ALL Phase 16 audit + Grounded CoT v3/v4 counterexamples verified — "
        "v3 self-doubt cutoff, atomic X/Y bridge & cross-scale rejection, stove-knob/rack/handle cues, "
        "emission-only failed-close masking, strict camera filename & holdout manifest gates, and task-balanced weights."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", action="append", default=[], help="Shard directory or glob (repeatable)")
    ap.add_argument("--input-dirs", nargs="+", default=[], help="One or more shard directories or globs")
    ap.add_argument("--output-jsonl", type=Path, default=None, help="Output canonical multimodal SFT JSONL (with sample_weight)")
    ap.add_argument("--balanced-output-jsonl", type=Path, default=None, help="Optional deterministic task-balanced resampled SFT JSONL")
    ap.add_argument("--balanced-seed", type=int, default=42, help="Seed for systematic task-balanced resampling")
    ap.add_argument("--summary-json", type=Path, default=None, help="Output synthesis statistics JSON")
    ap.add_argument(
        "--chunk-profile",
        choices=("conservative", "balanced"),
        default="conservative",
        help="Chunking aggressiveness: 'conservative' (4cm/-0.25) or 'balanced' (2cm/-0.50 + z<=8cm descend k=1 split)",
    )
    ap.add_argument("--max-chunk-k", type=int, default=4)
    ap.add_argument("--min-disp-cm", type=float, default=None, help="Override profile min 3D arm displacement (cm)")
    ap.add_argument("--min-rot-rad", type=float, default=0.25)
    ap.add_argument("--min-dir-cos", type=float, default=None, help="Override profile min direction cosine")
    ap.add_argument("--near-target-z-cm", type=float, default=None, help="Override profile near-target descend z cap (cm; <=0 disables)")
    ap.add_argument(
        "--forbid-eval-splits",
        type=str,
        default=None,
        help="Comma-separated held-out eval guard, e.g. 'libero_spatial:0-4,libero_object:0-2,libero_goal:0-2,libero_10:0-99'",
    )
    ap.add_argument(
        "--require-forbid-eval-splits",
        action="store_true",
        help="Fail closed if --forbid-eval-splits is omitted or empty (recommended for all Phase 16 builds)",
    )
    ap.add_argument("--visual-window", type=int, default=2, help="W recent visual turns to keep alongside init frame")
    ap.add_argument("--fold-mode", choices=("periodic", "sliding"), default="periodic")
    ap.add_argument("--fold-period", type=int, default=4, help="Block-periodic fold period M")
    ap.add_argument("--sample-granularity", choices=("turn", "episode"), default="turn", help="'turn' emits exact Block-Periodic-Folded per-decision samples")
    ap.add_argument(
        "--cot-mode",
        choices=("grounded", "grounded-v3", "grounded-v4", "template"),
        default="grounded",
        help="'grounded-v4' preserves full unbroken first-pass visual->metric derivation & cuts at first self-doubt; 'grounded-v3' is sparse extraction; 'grounded' is v2; 'template' is kinematic-only",
    )
    ap.add_argument("--max-grounded-words", type=int, default=180, help="Word budget for Grounded CoT v2/v3 visual-grounding sentences")
    ap.add_argument(
        "--excerpt-cap-by-suite",
        type=str,
        default=None,
        help="Suite recording caps for v3 cap-cut detection, e.g. 'libero_spatial:800,libero_object:3000,libero_goal:3000'",
    )
    ap.add_argument("--require-images", action="store_true", help="Fail if any synthesized episode lacks PNG frames")
    ap.add_argument("--strict-camera-names", action="store_true", help="Require exact tNNN_{agentview,wrist}.png filenames matching obs_orig_turn")
    ap.add_argument("--mask-noisy-targets", action="store_true", help="Mask high-confidence failed-close/empty-lift and repeated-saturated-open targets (emission only, history intact)")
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
        balanced_output_jsonl=args.balanced_output_jsonl,
        balanced_seed=args.balanced_seed,
        summary_json=args.summary_json,
        chunk_profile=args.chunk_profile,
        max_chunk_k=args.max_chunk_k,
        min_disp_cm=args.min_disp_cm,
        min_rot_rad=args.min_rot_rad,
        min_dir_cos=args.min_dir_cos,
        near_target_z_cm=args.near_target_z_cm,
        forbid_eval_splits=args.forbid_eval_splits,
        require_forbid_eval_splits=args.require_forbid_eval_splits,
        visual_window=args.visual_window,
        fold_mode=args.fold_mode,
        fold_period=args.fold_period,
        sample_granularity=args.sample_granularity,
        cot_mode=args.cot_mode,
        max_grounded_words=args.max_grounded_words,
        only_success=not args.include_failures,
        always_list=args.always_list,
        require_images=args.require_images,
        strict_camera_names=args.strict_camera_names,
        mask_noisy_targets=args.mask_noisy_targets,
        excerpt_cap_by_suite=args.excerpt_cap_by_suite,
    )
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
