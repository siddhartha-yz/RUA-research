#!/usr/bin/env python3
"""Request-Scoped SGLang CustomLogitProcessor, GroundingFSM-v1 & Fixed-Length PEAR Pose Grammar.

Implements Section 3 of the 120-Snapshot Paired Recheck Causal Fork specification:
  1. `GroundingFSM` (`GroundingFSM-v1`): Online token-by-token detector for the first complete,
     explicitly grounded 2D metric estimate in an open `<think>` block, with strict pre-completion
     recheck disqualification, equation RHS extraction, unambiguous terminator check, and
     `boundary_not_representable` rejection (never splits a token, never peeks at the next token).
  2. `PearPoseGrammar`: Tokenizer-level finite-state grammar for ONE compact ordered PEAR JSON pose
     `{"arm":{"x":...,"y":...,"z":...,"roll":...,"pitch":...,"yaw":...},"gripper":{"width":...}}`
     with optional exact fixed-token length `J` via backward DP `reachable[state, remaining_ids]`.
  3. `RecheckForkLogitProcessor`: Self-contained `dill`-serializable SGLang `CustomLogitProcessor`
     for `sglang 0.5.21` (`--enable-custom-logit-processor --disable-overlap-schedule --sampling-backend pytorch`)
     implementing request-local deterministic random tapes keyed by `(run_seed, root, absolute_turn, stage)`
     (NEVER arm or replica!), Arms A (`permit_recheck`), B (`cutoff_after_grounding`), and C
     (`matched_length_phase_blind`), with forced exact Qwen3.8-27B-PEAR handoff delimiter IDs
     `[198, 248069, 271, 71093, 2164, 198]` (`"\n</think>\n\n```json\n"`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Exact verified Qwen3.8-27B-PEAR token IDs (probed live on the compute node)
PEAR_THINK_OPEN_ID = 248068
PEAR_THINK_CLOSE_ID = 248069
PEAR_IM_END_ID = 248046
PEAR_HANDOFF_DELIM_STR = "\n</think>\n\n```json\n"
PEAR_HANDOFF_DELIM_IDS = [198, 248069, 271, 71093, 2164, 198]
PEAR_POST_NATURAL_THINK_JSON_STR = "\n\n```json\n"
PEAR_POST_NATURAL_THINK_JSON_IDS = [271, 71093, 2164, 198]
PEAR_CLOSING_FENCE_STR = "\n```"
PEAR_CLOSING_FENCE_IDS = [198, 71093, 248046]

# ---------------------------------------------------------------------------
# Deterministic Request-Local Random Tape (Keyed by (run_seed, root, turn, stage, pos))
# ---------------------------------------------------------------------------


def tape_uniform_draw(
    *,
    run_seed: int,
    root_id: str,
    absolute_turn: int,
    stage: str,
    position: int,
) -> float:
    """Deterministic uniform draw in (0, 1) keyed ONLY by `(run_seed, root_id, absolute_turn, stage, position)`.

    Strictly independent of arm (`A`/`B`/`C`), replica, or forced delimiter tokens.
    """
    key = f"{int(run_seed)}|{root_id}|{int(absolute_turn)}|{stage}|{int(position)}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    val = int.from_bytes(digest, "big")
    # Map uniformly into (1e-12, 1 - 1e-12)
    return (val + 0.5) / float(1 << 64)


# ---------------------------------------------------------------------------
# GroundingFSM-v2: Token-by-Token Grounded Estimate & Commitment Detector
# ---------------------------------------------------------------------------

GROUNDING_FSM_VERSION = "v2"

RECHECK_MARKER_RE = re.compile(
    r"\b(?:wait|double[- ]?check(?:ing|ed|s)?|actually|recheck(?:ing|ed|s)?|recalculat(?:e|ed|ing|ion|ions))\b",
    re.IGNORECASE,
)
VIEW_MENTION_RE = re.compile(
    r"\b(?P<view>wrist(?:\s+(?:camera|view|image|frame))?|eye[- ]in[- ]hand(?:\s+(?:camera|view))?|agent\s*view(?:\s+(?:camera|view|image))?|fixed\s+(?:camera|view))\b",
    re.IGNORECASE,
)
# Pixel pair `(u, v)` with integers in [0, 640], optionally prefixed by `~` or followed by px/pixels
PIXEL_PAIR_RE = re.compile(
    r"(?P<ctx>[^\n.;!?]{0,90}?)\(\s*(?:pixel\s*)?~?(?P<u>\d{1,3})\s*,\s*~?(?P<v>\d{1,3})\s*\)(?P<post>\s*(?:px|pixels?)?)",
    re.IGNORECASE,
)
# Pixel-to-metric calculation expression e.g. `(240 - 175) / 240`, `10/240*25`, `15 * (28/240)`
PIXEL_CALC_RE = re.compile(
    r"(?:\(\s*\d{2,3}\s*[-+]\s*\d{2,3}\s*\)|\b\d{1,3}(?:\.\d+)?)\s*/\s*(?:240|256|480|512)(?:\.0)?\b"
)
# Exclusions for non-target pixel/state mentions (reject camera/image center or clause-initial bare "the center is", NOT "<object>'s center is (u,v)"!)
CAMERA_CENTER_CTX_RE = re.compile(
    r"(?:\b(?:image|camera|frame|view|optical)\s+center|\bprincipal\s+point|\bresolution|\bsize|(?:^|[:;,.]\s*)(?:the\s+)?center)\s*(?:is|at|=)?\s*[:=]?\s*$",
    re.IGNORECASE,
)
ROBOT_STATE_CTX_RE = re.compile(
    r"\b(?:current\s+(?:arm|eef|gripper|state|pos|position)|robot\s+(?:arm|eef|pose|state)|eef\s*(?:pos|position|at))\b",
    re.IGNORECASE,
)
COPIED_INSTR_CTX_RE = re.compile(r"^\s*(?:task|instruction)\s*:\s*[\"']", re.IGNORECASE)

# Explicit visual spatial-alignment / contact-state grounding inside a named camera view (Path 2B for near-contact/recovery)
VISUAL_ALIGN_CTX_RE = re.compile(
    r"(?:"
    r"\b(?:directly|almost\s+directly|essentially|roughly|right)\s+(?:below|above|over|overhead|centered|at\s+the\s+center|at\s+the\s+rim|around|above/near|above/around)\b"
    r"|\bcentered\s+(?:over|above|on|in\s+the)\b"
    r"|\bbetween\s+(?:the\s+)?(?:two\s+)?fingers\b"
    r"|\b(?:holding|gripping)\s+(?:the\s+)?[a-z][a-z\s-]{1,28}\b"
    r"|\bright\s+(?:above|over)\s+the\s+(?:basket|plate|bowl|stove|drawer|rim|opening|knob|can|bottle|box|mug|ramekin|cabinet)\b"
    r")",
    re.IGNORECASE,
)

NUM_PAT = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
UNIT_PAT = r"(?:mm|cm|m)"
# Unambiguous terminator proving both number AND unit finished (no partial numeral or `m`->`mm` ambiguity!)
TERM_PAT = r"(?:[\s.,;:)\]!?\n])"
# Declarative sentence/clause terminator for unit-OPTIONAL numbers (NEVER bare `.` right after a digit, which could be a decimal point like `0.5` or `-17.0`!)
UNIT_OPT_TERM_PAT = r"(?:\.\s|\.\n|[,;:)\n!])"
# Declarative sentence/clause terminator (excludes `?` so uncertain questions never commit!)
DECL_TERM_PAT = r"(?:[.,;:)\n!])"

# Labelled metric scalar (explicit unit mm/cm/m): supports `x offset`, `offset x`, `dx`, `Δx`, `target x`, `x_target`, `+x:`, `-x:`
# and multi-step equation RHS (`+x: 15 * (28/240) ≈ 1.75 cm.`) -> extracts FINAL stated RHS!
_EQ_CHAIN_PAT = rf"(?:\s*(?:[:=≈~]|=>|->)\s*(?:[^.,;\n]|\.\d){{1,80}})*\s*(?:[:=≈~]|=>|->)\s*(?:[~≈]\s*)?"

SCALAR_X_RE = re.compile(
    rf"(?:(?P<sign_lbl>(?<![A-Za-z0-9_])[+-]x)\b|\b(?P<label>x[_ -]?offset|offset[_ -]?x|delta[_ -]?x|Δx|dx|target[_ -]?x|x[_ -]?target)\b)"
    rf"(?P<eq>{_EQ_CHAIN_PAT})"
    rf"(?P<val>{NUM_PAT})\s*(?P<unit>{UNIT_PAT})(?P<term>{TERM_PAT})",
    re.IGNORECASE,
)
SCALAR_Y_RE = re.compile(
    rf"(?:(?P<sign_lbl>(?<![A-Za-z0-9_])[+-]y)\b|\b(?P<label>y[_ -]?offset|offset[_ -]?y|delta[_ -]?y|Δy|dy|target[_ -]?y|y[_ -]?target)\b)"
    rf"(?P<eq>{_EQ_CHAIN_PAT})"
    rf"(?P<val>{NUM_PAT})\s*(?P<unit>{UNIT_PAT})(?P<term>{TERM_PAT})",
    re.IGNORECASE,
)

# Directional metric form: `1.4 cm in +y direction` / `0.7 cm in -x` / `1.2cm downward = -x`
DIR_SCALAR_X_RE = re.compile(
    rf"(?P<val>{NUM_PAT})\s*(?P<unit>{UNIT_PAT})\s+(?:in\s+(?:the\s+)?|along\s+(?:the\s+)?|downward\s*=\s*|upward\s*=\s*)(?P<sign>[+-])x\b(?:\s+direction)?(?P<term>{TERM_PAT})",
    re.IGNORECASE,
)
DIR_SCALAR_Y_RE = re.compile(
    rf"(?P<val>{NUM_PAT})\s*(?P<unit>{UNIT_PAT})\s+(?:in\s+(?:the\s+)?|along\s+(?:the\s+)?|left\s*=\s*|right\s*=\s*)(?P<sign>[+-])y\b(?:\s+direction)?(?P<term>{TERM_PAT})",
    re.IGNORECASE,
)

# Unit-inherited PEAR-cm paired action/move/target statements inside an ALREADY-OPEN visual pixel/calc group:
# e.g. `So y +1.5, x +0.5.`, `Move: x +4, y +5,`, `Slight adjustment: x -0.5, y +1.`
MOVE_PAIR_XY_RE = re.compile(
    r"\b(?P<kind>move|adjust(?:ment)?|shift|so|target)\b[^.\n!?]{0,20}?"
    rf"(?:"
    rf"\bx\s*(?:[:=≈~]\s*(?:[~≈]\s*)?|\s+)(?P<x1>[+-]\d+(?:\.\d+)?)\s*(?:cm)?\s*,\s*y\s*(?:[:=≈~]\s*(?:[~≈]\s*)?|\s+)(?P<y1>[+-]\d+(?:\.\d+)?)(?:\s*cm{DECL_TERM_PAT}|{UNIT_OPT_TERM_PAT})"
    rf"|\by\s*(?:[:=≈~]\s*(?:[~≈]\s*)?|\s+)(?P<y2>[+-]\d+(?:\.\d+)?)\s*(?:cm)?\s*,\s*x\s*(?:[:=≈~]\s*(?:[~≈]\s*)?|\s+)(?P<x2>[+-]\d+(?:\.\d+)?)(?:\s*cm{DECL_TERM_PAT}|{UNIT_OPT_TERM_PAT})"
    rf")",
    re.IGNORECASE,
)
TARGET_SCALAR_X_CM_RE = re.compile(
    rf"\b(?P<label>x[_ -]?target|target[_ -]?x)\b{_EQ_CHAIN_PAT}(?P<val>{NUM_PAT})(?:\s*(?P<unit>{UNIT_PAT}){DECL_TERM_PAT}|{UNIT_OPT_TERM_PAT})",
    re.IGNORECASE,
)
TARGET_SCALAR_Y_CM_RE = re.compile(
    rf"\b(?P<label>y[_ -]?target|target[_ -]?y)\b{_EQ_CHAIN_PAT}(?P<val>{NUM_PAT})(?:\s*(?P<unit>{UNIT_PAT}){DECL_TERM_PAT}|{UNIT_OPT_TERM_PAT})",
    re.IGNORECASE,
)

# Path 3C: Vertical `z` or Gripper action commitment inside a visually-aligned named-view group (for near-contact / recovery!)
Z_ACTION_COMMIT_RE = re.compile(
    r"\b(?:"
    rf"(?:move|set|change|lower|raise|lift|descend|adjust)\s+z\s*(?:by|to)?\s*[:=≈~]?\s*(?:[~≈]\s*)?(?P<val1>{NUM_PAT})(?:\s*(?P<unit1>{UNIT_PAT}){DECL_TERM_PAT}|{UNIT_OPT_TERM_PAT})"
    rf"|(?:descend|lower|drop|lift|raise)\s+(?:to\s+z\s*[:=≈~]?|z\s+by|by)\s*(?:[~≈]\s*)?(?P<val2>{NUM_PAT})(?:\s*(?P<unit2>{UNIT_PAT}){DECL_TERM_PAT}|{UNIT_OPT_TERM_PAT})"
    r")",
    re.IGNORECASE,
)
GRIPPER_ACTION_COMMIT_RE = re.compile(
    r"(?:"
    r"\b(?:next|now|so|therefore|let'?s|i\s+(?:should|will|need\s+to)|we\s+(?:should|can))\b[^.\n!?]{0,24}?"
    r"\b(?P<gact>close|open)\s+(?:the\s+)?gripper(?:\s+(?:to\s+(?:grasp|grab|pick\s+up|hold|release|drop|place|(?:about\s+)?~?\d+(?:\.\d+)?(?:\s*(?:cm|mm))?)|fully|completely)[^.\n!?]{0,30})?(?P<gt1>[.!\n])"
    rf"|\bgripper\s+(?:width\s+)?(?:change|delta|command|action)\s*[:=≈~]\s*(?:[~≈]\s*)?(?P<gval>{NUM_PAT})\s*(?P<gunit>mm|cm)?(?P<gt2>{DECL_TERM_PAT})"
    r")",
    re.IGNORECASE,
)

# Labelled metric tuple: `(dx, dy) = (+7.1, +13.6) cm.` OR `offset in cm: (+7.1, +13.6)` OR `target (x, y) = (+7.1 cm, +13.6 cm)`
_TUPLE_KIND_PAT = r"(?P<kind>\b(?:offset|delta|target(?:\s+(?:pos|position|coords?|coordinates?))?)\b|\(\s*(?:dx|Δx|x)\s*,\s*(?:dy|Δy|y)\s*\))"
TUPLE_UNIT_AFTER_RE = re.compile(
    rf"{_TUPLE_KIND_PAT}"
    rf"[^\n.;!?]{{0,35}}?\(\s*(?P<x>{NUM_PAT})\s*,\s*(?P<y>{NUM_PAT})\s*\)\s*(?P<unit>{UNIT_PAT})(?P<term>{TERM_PAT})",
    re.IGNORECASE,
)
TUPLE_UNIT_INSIDE_RE = re.compile(
    rf"{_TUPLE_KIND_PAT}"
    rf"[^\n.;!?]{{0,35}}?\(\s*(?P<x>{NUM_PAT})\s*(?P<ux>{UNIT_PAT})\s*,\s*(?P<y>{NUM_PAT})\s*(?P<uy>{UNIT_PAT})\s*\)",
    re.IGNORECASE,
)
TUPLE_UNIT_DECLARED_RE = re.compile(
    rf"{_TUPLE_KIND_PAT}"
    rf"[^\n.;!?]{{0,25}}?\b(?:in\s+)?(?P<unit>{UNIT_PAT})\s*[:=≈~]\s*(?:[~≈]\s*)?\(\s*(?P<x>{NUM_PAT})\s*,\s*(?P<y>{NUM_PAT})\s*\)",
    re.IGNORECASE,
)
DEPTH_RE = re.compile(
    rf"\b(?:depth|height|distance|z)\s*[:=≈]\s*(?P<val>{NUM_PAT})\s*(?P<unit>{UNIT_PAT})\b",
    re.IGNORECASE,
)


def _unit_to_cm(val: float, unit: str) -> float:
    u = unit.lower().strip()
    if u == "cm":
        return val
    if u == "mm":
        return val / 10.0
    if u == "m":
        return val * 100.0
    raise ValueError(f"Unsupported metric unit: {unit!r}")


def _canonical_view(raw_view: str) -> str:
    lv = raw_view.lower()
    if "wrist" in lv or "eye" in lv:
        return "wrist"
    return "agentview"


def _classify_scalar_type(label: Optional[str]) -> str:
    ll = (label or "").lower()
    if "target" in ll:
        return "absolute_target"
    return "relative_offset"


def _extract_target_phrase(ctx: str) -> str:
    s = re.sub(r"\s+", " ", ctx).strip()
    # Keep trailing descriptive clause (e.g. "the black bowl is at")
    for sep in (":", ",", "—", " - "):
        if sep in s:
            tail = s.rsplit(sep, 1)[-1].strip()
            if len(tail) >= 3:
                s = tail
    s = re.sub(r"\b(?:is|are|appears?|visible|located|centered|positioned)\s+(?:at|near|around|approximately|roughly)?\s*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\b(?:at|near|around)\s*$", "", s, flags=re.IGNORECASE).strip()
    return s[-80:].strip()


@dataclass
class GroundingEstimate:
    camera: str
    target_phrase: str
    pixel_uv: Optional[Tuple[int, int]]
    depth_cm: Optional[float]
    depth_unit: Optional[str]
    estimate_type: str  # "relative_offset" | "absolute_target"
    x_cm: float
    y_cm: float
    x_unit: str
    y_unit: str
    commit_token_idx: int  # 1-indexed token count g (so G = output_ids[:g])
    commit_char_end: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera": self.camera,
            "target_phrase": self.target_phrase,
            "pixel_uv": list(self.pixel_uv) if self.pixel_uv is not None else None,
            "depth_cm": round(self.depth_cm, 4) if self.depth_cm is not None else None,
            "depth_unit": self.depth_unit,
            "estimate_type": self.estimate_type,
            "x_cm": round(self.x_cm, 4),
            "y_cm": round(self.y_cm, 4),
            "x_unit": self.x_unit,
            "y_unit": self.y_unit,
            "commit_token_idx": self.commit_token_idx,
            "commit_char_end": self.commit_char_end,
        }


@dataclass
class GroundingFSM:
    """Online token-by-token GroundingFSM-v1 per Section 3 (`codex_causal_fork_spec.md`)."""

    group_max_tokens: int = 256
    think_close_token_id: int = PEAR_THINK_CLOSE_ID

    tokens_seen: int = 0
    full_text: str = ""
    status: str = "scanning"  # scanning | committed | ineligible_pre_completion_recheck | boundary_not_representable | natural_close_before_grounding
    reject_reason: Optional[str] = None
    first_recheck_token_idx: Optional[int] = None
    first_recheck_match: Optional[str] = None
    estimate: Optional[GroundingEstimate] = None

    # Active estimate group state
    active_view: Optional[str] = None
    group_open: bool = False
    group_has_pixel_or_calc: bool = False
    group_has_visual_align: bool = False
    group_start_char: int = 0
    group_open_token: int = 0
    group_target_phrase: str = ""
    group_pixel_uv: Optional[Tuple[int, int]] = None
    group_depth_cm: Optional[float] = None
    group_depth_unit: Optional[str] = None
    group_x: Optional[Tuple[float, str, str, int]] = None  # relative_offset (val_cm, unit, est_type, end_char)
    group_y: Optional[Tuple[float, str, str, int]] = None
    group_abs_x: Optional[Tuple[float, str, str, int]] = None  # absolute_target (tracked separately so it never clobbers rel!)
    group_abs_y: Optional[Tuple[float, str, str, int]] = None

    def _reset_group(self, *, view: Optional[str] = None, start_char: Optional[int] = None) -> None:
        if view is not None:
            self.active_view = view
        self.group_open = False
        self.group_has_pixel_or_calc = False
        self.group_has_visual_align = False
        self.group_start_char = len(self.full_text) if start_char is None else start_char
        self.group_open_token = self.tokens_seen
        self.group_target_phrase = ""
        self.group_pixel_uv = None
        self.group_depth_cm = None
        self.group_depth_unit = None
        self.group_x = None
        self.group_y = None
        self.group_abs_x = None
        self.group_abs_y = None

    def _check_group_expiry(self) -> None:
        if self.group_open and (self.tokens_seen - self.group_open_token) > self.group_max_tokens:
            self._reset_group(view=self.active_view)

    def _scan_open_and_metrics(self, prev_len: int) -> Optional[Tuple[GroundingEstimate, int]]:
        """Scan current buffer up to `len(full_text)` for group opens and completed metric pairs."""
        # 1. Track latest named view (resets group if view switched!)
        view_matches = list(VIEW_MENTION_RE.finditer(self.full_text))
        if view_matches:
            last_vm = view_matches[-1]
            v_name = _canonical_view(last_vm.group("view"))
            if last_vm.start() >= prev_len - 20:
                if self.active_view is not None and v_name != self.active_view:
                    self._reset_group(view=v_name, start_char=last_vm.start())
                else:
                    self.active_view = v_name
                    if not self.group_open:
                        self.group_start_char = last_vm.start()

        self._check_group_expiry()
        if self.active_view is None:
            return None

        # 2. Check for visually attributed target (pixel pair OR pixel-to-metric calculation) in current view window
        window = self.full_text[self.group_start_char :]
        for pm in PIXEL_PAIR_RE.finditer(window):
            u, v = int(pm.group("u")), int(pm.group("v"))
            if not (0 <= u <= 640 and 0 <= v <= 640):
                continue
            ctx = pm.group("ctx")
            if CAMERA_CENTER_CTX_RE.search(ctx) or ROBOT_STATE_CTX_RE.search(ctx) or COPIED_INSTR_CTX_RE.search(ctx):
                continue
            # Also exclude bare `(240, 240)` / `(256, 256)` when context mentions center
            if (u, v) in ((240, 240), (256, 256)) and "center" in ctx.lower():
                continue
            target_phrase = _extract_target_phrase(ctx)
            if not target_phrase:
                continue
            abs_pos = self.group_start_char + pm.start()
            uv_abs_pos = self.group_start_char + pm.start("u")
            # Open new group or reset if a distinct new target pixel pair just completed in the latest token
            if not self.group_open:
                self.group_open = True
                self.group_has_pixel_or_calc = True
                self.group_open_token = self.tokens_seen
                self.group_target_phrase = target_phrase
                self.group_pixel_uv = (u, v)
                self.group_start_char = max(self.group_start_char, abs_pos)
            elif not self.group_has_pixel_or_calc:
                # Upgrade visual-align group with pixel coordinates (don't drop align flag)
                self.group_has_pixel_or_calc = True
                self.group_pixel_uv = (u, v)
                if not self.group_target_phrase or self.group_target_phrase == "visual_align_target":
                    self.group_target_phrase = target_phrase
            elif (u, v) != self.group_pixel_uv and uv_abs_pos >= prev_len - 16:
                # Start new group strictly AFTER any prior group's matched scalars so old x/y can never cross-pair!
                min_after_old = max(
                    abs_pos,
                    self.group_x[3] if self.group_x is not None else 0,
                    self.group_y[3] if self.group_y is not None else 0,
                    self.group_abs_x[3] if self.group_abs_x is not None else 0,
                    self.group_abs_y[3] if self.group_abs_y is not None else 0,
                )
                self._reset_group(view=self.active_view, start_char=min_after_old)
                self.group_open = True
                self.group_has_pixel_or_calc = True
                self.group_open_token = self.tokens_seen
                self.group_target_phrase = target_phrase
                self.group_pixel_uv = (u, v)

        if not self.group_has_pixel_or_calc:
            # Fallback visual attribution via explicit pixel-to-metric formula
            cm = PIXEL_CALC_RE.search(window)
            if cm is not None:
                ctx_before = window[max(0, cm.start() - 90) : cm.start()]
                if not ROBOT_STATE_CTX_RE.search(ctx_before) and not COPIED_INSTR_CTX_RE.search(ctx_before):
                    self.group_open = True
                    self.group_has_pixel_or_calc = True
                    self.group_open_token = self.tokens_seen
                    self.group_target_phrase = _extract_target_phrase(ctx_before) or "pixel_calc_target"
                    self.group_pixel_uv = None

        # Path 2B: Visual spatial-alignment / contact-state grounding inside named view (for near-contact / recovery!)
        am = VISUAL_ALIGN_CTX_RE.search(window)
        if am is not None:
            ctx_a = window[max(0, am.start() - 80) : am.end()]
            if not COPIED_INSTR_CTX_RE.search(ctx_a):
                self.group_has_visual_align = True
                if not self.group_open:
                    self.group_open = True
                    self.group_open_token = self.tokens_seen
                    self.group_target_phrase = _extract_target_phrase(ctx_a) or "visual_align_target"

        if not self.group_open:
            return None

        g_text = self.full_text[self.group_start_char :]

        # Record optional depth mention inside active group
        dm = DEPTH_RE.search(g_text)
        if dm is not None:
            self.group_depth_unit = dm.group("unit").lower()
            self.group_depth_cm = _unit_to_cm(float(dm.group("val")), self.group_depth_unit)

        # 3a. Check labelled metric tuples first (unambiguously closed with units!)
        if self.group_has_pixel_or_calc:
            for tup_re in (TUPLE_UNIT_AFTER_RE, TUPLE_UNIT_INSIDE_RE, TUPLE_UNIT_DECLARED_RE):
                tm = tup_re.search(g_text)
                if tm is None:
                    continue
                kind_s = tm.group("kind").lower()
                est_type = "absolute_target" if "target" in kind_s else "relative_offset"
                if tup_re is TUPLE_UNIT_INSIDE_RE:
                    ux, uy = tm.group("ux").lower(), tm.group("uy").lower()
                else:
                    ux = uy = tm.group("unit").lower()
                x_cm = _unit_to_cm(float(tm.group("x")), ux)
                y_cm = _unit_to_cm(float(tm.group("y")), uy)
                end_char = self.group_start_char + tm.end()
                est = GroundingEstimate(
                    camera=self.active_view,
                    target_phrase=self.group_target_phrase,
                    pixel_uv=self.group_pixel_uv,
                    depth_cm=self.group_depth_cm,
                    depth_unit=self.group_depth_unit,
                    estimate_type=est_type,
                    x_cm=x_cm,
                    y_cm=y_cm,
                    x_unit=ux,
                    y_unit=uy,
                    commit_token_idx=self.tokens_seen,
                    commit_char_end=end_char,
                )
                return est, end_char

            # 3b-i. Explicit unit-inherited paired move/adjustment/target statement (`Move: x +4, y +5.` / `So y +1.5, x +0.5.`)
            mpm = MOVE_PAIR_XY_RE.search(g_text)
            if mpm is not None:
                est_type = "absolute_target" if mpm.group("kind").lower() == "target" else "relative_offset"
                if mpm.group("x1") is not None:
                    xv, yv = float(mpm.group("x1")), float(mpm.group("y1"))
                else:
                    xv, yv = float(mpm.group("x2")), float(mpm.group("y2"))
                end_char = self.group_start_char + mpm.end()
                est = GroundingEstimate(
                    camera=self.active_view,
                    target_phrase=self.group_target_phrase,
                    pixel_uv=self.group_pixel_uv,
                    depth_cm=self.group_depth_cm,
                    depth_unit=self.group_depth_unit,
                    estimate_type=est_type,
                    x_cm=xv,
                    y_cm=yv,
                    x_unit="cm",
                    y_unit="cm",
                    commit_token_idx=self.tokens_seen,
                    commit_char_end=end_char,
                )
                return est, end_char

            # 3b-ii. Labelled metric scalars (`x_offset`, `offset x`, `+x:`, `-x:`, `1.4 cm in +y`, `x_target`, etc.)
            for xm in SCALAR_X_RE.finditer(g_text):
                ux = xm.group("unit").lower()
                lbl = xm.group("label") or xm.group("sign_lbl") or "x_offset"
                val_f = float(xm.group("val"))
                eq_s = xm.group("eq") or ""
                neg_hint = (xm.group("sign_lbl") and xm.group("sign_lbl").startswith("-")) or bool(re.search(r"(?<![A-Za-z0-9_])-x\b", eq_s, re.IGNORECASE))
                if neg_hint and val_f > 0 and not xm.group("val").startswith(("+", "-")):
                    val_f = -val_f
                et = _classify_scalar_type(lbl)
                slot = (_unit_to_cm(val_f, ux), ux, et, self.group_start_char + xm.end())
                if et == "absolute_target":
                    self.group_abs_x = slot
                else:
                    self.group_x = slot
            for xm in DIR_SCALAR_X_RE.finditer(g_text):
                ux = xm.group("unit").lower()
                val_f = abs(float(xm.group("val"))) * (-1.0 if xm.group("sign") == "-" else 1.0)
                self.group_x = (_unit_to_cm(val_f, ux), ux, "relative_offset", self.group_start_char + xm.end())
            for xm in TARGET_SCALAR_X_CM_RE.finditer(g_text):
                ux = (xm.group("unit") or "cm").lower()
                self.group_abs_x = (_unit_to_cm(float(xm.group("val")), ux), ux, "absolute_target", self.group_start_char + xm.end())

            for ym in SCALAR_Y_RE.finditer(g_text):
                uy = ym.group("unit").lower()
                lbl = ym.group("label") or ym.group("sign_lbl") or "y_offset"
                val_f = float(ym.group("val"))
                eq_s = ym.group("eq") or ""
                neg_hint = (ym.group("sign_lbl") and ym.group("sign_lbl").startswith("-")) or bool(re.search(r"(?<![A-Za-z0-9_])-y\b", eq_s, re.IGNORECASE))
                if neg_hint and val_f > 0 and not ym.group("val").startswith(("+", "-")):
                    val_f = -val_f
                et = _classify_scalar_type(lbl)
                slot = (_unit_to_cm(val_f, uy), uy, et, self.group_start_char + ym.end())
                if et == "absolute_target":
                    self.group_abs_y = slot
                else:
                    self.group_y = slot
            for ym in DIR_SCALAR_Y_RE.finditer(g_text):
                uy = ym.group("unit").lower()
                val_f = abs(float(ym.group("val"))) * (-1.0 if ym.group("sign") == "-" else 1.0)
                self.group_y = (_unit_to_cm(val_f, uy), uy, "relative_offset", self.group_start_char + ym.end())
            for ym in TARGET_SCALAR_Y_CM_RE.finditer(g_text):
                uy = (ym.group("unit") or "cm").lower()
                self.group_abs_y = (_unit_to_cm(float(ym.group("val")), uy), uy, "absolute_target", self.group_start_char + ym.end())

            # Commit on whichever same-type (relative or absolute) pair completes first (never mixing types!)
            ready_pairs: List[Tuple[int, Tuple[float, str, str, int], Tuple[float, str, str, int]]] = []
            if self.group_x is not None and self.group_y is not None:
                ready_pairs.append((max(self.group_x[3], self.group_y[3]), self.group_x, self.group_y))
            if self.group_abs_x is not None and self.group_abs_y is not None:
                ready_pairs.append((max(self.group_abs_x[3], self.group_abs_y[3]), self.group_abs_x, self.group_abs_y))
            if ready_pairs:
                ready_pairs.sort(key=lambda t: t[0])
                end_char, gx, gy = ready_pairs[0]
                est = GroundingEstimate(
                    camera=self.active_view,
                    target_phrase=self.group_target_phrase,
                    pixel_uv=self.group_pixel_uv,
                    depth_cm=self.group_depth_cm,
                    depth_unit=self.group_depth_unit,
                    estimate_type=gx[2],
                    x_cm=gx[0],
                    y_cm=gy[0],
                    x_unit=gx[1],
                    y_unit=gy[1],
                    commit_token_idx=self.tokens_seen,
                    commit_char_end=end_char,
                )
                return est, end_char

        # 3c. Near-contact / recovery aligned vertical `z` or gripper commitment (strictly after visual alignment!)
        if self.group_has_visual_align:
            zm = Z_ACTION_COMMIT_RE.search(g_text)
            if zm is not None:
                val_s = zm.group("val1") if zm.group("val1") is not None else zm.group("val2")
                u_s = (zm.group("unit1") or zm.group("unit2") or "cm").lower()
                z_cm = _unit_to_cm(float(val_s), u_s)
                end_char = self.group_start_char + zm.end()
                est = GroundingEstimate(
                    camera=self.active_view,
                    target_phrase=self.group_target_phrase,
                    pixel_uv=self.group_pixel_uv,
                    depth_cm=z_cm,
                    depth_unit=u_s,
                    estimate_type="aligned_vertical_z",
                    x_cm=0.0,
                    y_cm=0.0,
                    x_unit="cm",
                    y_unit="cm",
                    commit_token_idx=self.tokens_seen,
                    commit_char_end=end_char,
                )
                return est, end_char

            gm = GRIPPER_ACTION_COMMIT_RE.search(g_text)
            if gm is not None:
                end_char = self.group_start_char + gm.end()
                est = GroundingEstimate(
                    camera=self.active_view,
                    target_phrase=self.group_target_phrase,
                    pixel_uv=self.group_pixel_uv,
                    depth_cm=self.group_depth_cm,
                    depth_unit=self.group_depth_unit,
                    estimate_type="aligned_gripper_action",
                    x_cm=0.0,
                    y_cm=0.0,
                    x_unit="cm",
                    y_unit="cm",
                    commit_token_idx=self.tokens_seen,
                    commit_char_end=end_char,
                )
                return est, end_char

        return None

    def step(self, token_id: int, token_text: str) -> str:
        """Advance FSM by ONE committed token; returns current status (never splits tokens or peeks ahead)."""
        if self.status != "scanning":
            return self.status

        if token_id == self.think_close_token_id or "</think>" in token_text:
            self.status = "natural_close_before_grounding"
            self.reject_reason = "natural_close_before_grounding"
            return self.status

        prev_len = len(self.full_text)
        self.tokens_seen += 1
        self.full_text += token_text

        # Check for grounding completion BEFORE checking recheck markers that might appear AFTER completion in same token
        res = self._scan_open_and_metrics(prev_len)
        if res is not None:
            est, end_char = res
            # Did a recheck marker appear STRICTLY BEFORE completion?
            pre_m = RECHECK_MARKER_RE.search(self.full_text[:end_char])
            if pre_m is not None:
                self.status = "ineligible_pre_completion_recheck"
                self.reject_reason = f"pre_completion_recheck:{pre_m.group(0).lower()}"
                self.first_recheck_match = pre_m.group(0)
                self.first_recheck_token_idx = self.tokens_seen
                return self.status

            # Does the completing token contain trailing lexical material after completion (unsplitable boundary)?
            trailing = self.full_text[end_char:]
            if re.search(r"[A-Za-z0-9]", trailing):
                self.status = "boundary_not_representable"
                self.reject_reason = f"trailing_lexical_in_commit_token:{trailing.strip()[:40]!r}"
                return self.status

            self.estimate = est
            self.status = "committed"
            return self.status

        # No completion yet: check if a whole-word recheck marker already occurred!
        # Only check complete words (if current buffer ends mid-word, wait for next token unless preceded by boundary)
        rm = RECHECK_MARKER_RE.search(self.full_text)
        if rm is not None and rm.end() < len(self.full_text):
            # Whole word definitively terminated before end-of-buffer
            self.status = "ineligible_pre_completion_recheck"
            self.reject_reason = f"pre_completion_recheck:{rm.group(0).lower()}"
            self.first_recheck_match = rm.group(0)
            self.first_recheck_token_idx = self.tokens_seen
            return self.status

        return self.status

    def finalize_if_eos(self, *, remaining_tokens: int = 999, min_readout_room: int = 64) -> str:
        """Finalize rejection reason if generation ended or lacked readout room."""
        if self.status == "committed":
            if remaining_tokens < min_readout_room:
                self.status = "insufficient_remaining_room"
                self.reject_reason = f"remaining_tokens={remaining_tokens}<{min_readout_room}"
            return self.status
        if self.status == "scanning":
            rm = RECHECK_MARKER_RE.search(self.full_text)
            if rm is not None:
                self.status = "ineligible_pre_completion_recheck"
                self.reject_reason = f"pre_completion_recheck:{rm.group(0).lower()}"
            else:
                self.status = "no_grounding_estimate"
                self.reject_reason = "no_grounding_estimate"
        return self.status


def scan_tokens_with_grounding_fsm(
    token_ids: Sequence[int],
    token_texts: Sequence[str],
    *,
    max_output_tokens: int = 16384,
    min_readout_room: int = 64,
    group_max_tokens: int = 256,
) -> Dict[str, Any]:
    """Run `GroundingFSM-v1` offline over a committed token sequence (exact parity with online stepping)."""
    fsm = GroundingFSM(group_max_tokens=group_max_tokens)
    for tid, ttxt in zip(token_ids, token_texts):
        st = fsm.step(int(tid), str(ttxt))
        if st != "scanning":
            break
    rem = max_output_tokens - fsm.tokens_seen
    final_st = fsm.finalize_if_eos(remaining_tokens=rem, min_readout_room=min_readout_room)
    return {
        "status": final_st,
        "eligible": final_st == "committed",
        "reject_reason": fsm.reject_reason,
        "commit_token_idx": fsm.estimate.commit_token_idx if fsm.estimate else None,
        "estimate": fsm.estimate.to_dict() if fsm.estimate else None,
    }


def extract_mechanism_audit_estimates(full_think_text: str) -> Dict[str, Any]:
    """Mechanism audit helper: extract first and last explicitly stated metric estimates & recheck marker."""
    text = full_think_text or ""
    rm = RECHECK_MARKER_RE.search(text)
    marker_char = rm.start() if rm is not None else None
    marker_word = rm.group(0) if rm is not None else None

    # Find all scalar (x, y) pairs and labelled tuples in chronological order
    all_ests: List[Dict[str, Any]] = []
    # Scan line/sentence segments keeping rolling view/pixel/depth context
    cur_view: Optional[str] = None
    cur_target: str = ""
    cur_uv: Optional[List[int]] = None
    cur_depth: Optional[float] = None
    cur_x: Optional[Tuple[float, str, str, int]] = None
    cur_y: Optional[Tuple[float, str, str, int]] = None

    for seg in re.split(r"(?<=[.!?\n])\s+", text):
        vm = VIEW_MENTION_RE.search(seg)
        if vm:
            cur_view = _canonical_view(vm.group("view"))
        for pm in PIXEL_PAIR_RE.finditer(seg):
            u, v = int(pm.group("u")), int(pm.group("v"))
            if 0 <= u <= 640 and 0 <= v <= 640 and not CAMERA_CENTER_CTX_RE.search(pm.group("ctx")):
                tp = _extract_target_phrase(pm.group("ctx"))
                if tp:
                    cur_target = tp
                    cur_uv = [u, v]
        dm = DEPTH_RE.search(seg)
        if dm:
            cur_depth = _unit_to_cm(float(dm.group("val")), dm.group("unit"))

        matched_tuple = False
        for tup_re in (TUPLE_UNIT_AFTER_RE, TUPLE_UNIT_INSIDE_RE, TUPLE_UNIT_DECLARED_RE):
            tm = tup_re.search(seg + " ")
            if tm:
                ux = tm.group("ux").lower() if tup_re is TUPLE_UNIT_INSIDE_RE else tm.group("unit").lower()
                uy = tm.group("uy").lower() if tup_re is TUPLE_UNIT_INSIDE_RE else ux
                all_ests.append({
                    "camera": cur_view,
                    "target_phrase": cur_target,
                    "pixel_uv": cur_uv,
                    "depth_cm": round(cur_depth, 4) if cur_depth is not None else None,
                    "x_cm": round(_unit_to_cm(float(tm.group("x")), ux), 4),
                    "y_cm": round(_unit_to_cm(float(tm.group("y")), uy), 4),
                })
                cur_x = cur_y = None
                matched_tuple = True
                break
        if matched_tuple:
            continue

        xm = SCALAR_X_RE.search(seg + " ")
        ym = SCALAR_Y_RE.search(seg + " ")
        if xm:
            ux = (xm.group("unit") or "cm").lower()
            xlbl = xm.group("label") or xm.group("sign_lbl") or "x_offset"
            xval = float(xm.group("val"))
            xeq = xm.group("eq") or ""
            xneg = bool(xm.group("sign_lbl") and xm.group("sign_lbl").startswith("-")) or bool(
                re.search(r"(?<![A-Za-z0-9_])-x\b", xeq, re.IGNORECASE)
            )
            if xneg and xval > 0 and not xm.group("val").startswith(("+", "-")):
                xval = -xval
            cur_x = (_unit_to_cm(xval, ux), ux, _classify_scalar_type(xlbl), 0)
        if ym:
            uy = (ym.group("unit") or "cm").lower()
            ylbl = ym.group("label") or ym.group("sign_lbl") or "y_offset"
            yval = float(ym.group("val"))
            yeq = ym.group("eq") or ""
            yneg = bool(ym.group("sign_lbl") and ym.group("sign_lbl").startswith("-")) or bool(
                re.search(r"(?<![A-Za-z0-9_])-y\b", yeq, re.IGNORECASE)
            )
            if yneg and yval > 0 and not ym.group("val").startswith(("+", "-")):
                yval = -yval
            cur_y = (_unit_to_cm(yval, uy), uy, _classify_scalar_type(ylbl), 0)
        if cur_x is not None and cur_y is not None and cur_x[2] == cur_y[2]:
            all_ests.append({
                "camera": cur_view,
                "target_phrase": cur_target,
                "pixel_uv": cur_uv,
                "depth_cm": round(cur_depth, 4) if cur_depth is not None else None,
                "x_cm": round(cur_x[0], 4),
                "y_cm": round(cur_y[0], 4),
            })
            cur_x = cur_y = None

    first_est = all_ests[0] if all_ests else None
    if len(all_ests) <= 1:
        revision_status = "not_restated"
        last_est = None
    else:
        last_est = all_ests[-1]
        dx_diff = abs(last_est["x_cm"] - first_est["x_cm"])
        dy_diff = abs(last_est["y_cm"] - first_est["y_cm"])
        revision_status = "unchanged" if (dx_diff < 1e-6 and dy_diff < 1e-6) else "revised"

    return {
        "has_recheck_marker": marker_word is not None,
        "first_recheck_marker": marker_word,
        "first_recheck_char": marker_char,
        "num_metric_estimates": len(all_ests),
        "first_estimate": first_est,
        "last_revised_estimate": last_est,
        "revision_status": revision_status,
    }


# ---------------------------------------------------------------------------
# Tokenizer-Level Ordered PEAR JSON Pose Grammar (Exact Fixed-Length J DP!)
# ---------------------------------------------------------------------------

# Fixed ordered literal template with 7 finite JSON number slots:
# {"arm":{"x":<0>,"y":<1>,"z":<2>,"roll":<3>,"pitch":<4>,"yaw":<5>},"gripper":{"width":<6>}}
PEAR_JSON_SEGMENTS: Tuple[str, ...] = (
    '{"arm":{"x":',
    ',"y":',
    ',"z":',
    ',"roll":',
    ',"pitch":',
    ',"yaw":',
    '},"gripper":{"width":',
    "}}",
)

# Character-level deterministic finite automaton (DFA) for compact ordered PEAR JSON body.
# States:
#   ("lit", seg_idx, char_offset)  -> matching exact character PEAR_JSON_SEGMENTS[seg_idx][char_offset]
#   ("num_start", slot_idx)        -> expects '-' or '0' or '1'..'9'
#   ("num_after_minus", slot_idx)  -> expects '0' or '1'..'9'
#   ("num_zero", slot_idx)         -> expects '.' or end-of-number (next literal segment char 0)
#   ("num_int", slot_idx)          -> expects '0'..'9', '.', or end-of-number
#   ("num_dot", slot_idx)          -> expects '0'..'9'
#   ("num_frac", slot_idx)         -> expects '0'..'9' or end-of-number
#   ("accept", 0, 0)               -> terminal accepting state (no trailing chars allowed!)


def _advance_pear_json_char(state: Tuple[Any, ...], ch: str) -> Optional[Tuple[Any, ...]]:
    kind = state[0]
    if kind == "accept":
        return None
    if kind == "lit":
        seg_idx, pos = state[1], state[2]
        seg = PEAR_JSON_SEGMENTS[seg_idx]
        if ch != seg[pos]:
            return None
        if pos + 1 < len(seg):
            return ("lit", seg_idx, pos + 1)
        if seg_idx == len(PEAR_JSON_SEGMENTS) - 1:
            return ("accept", 0, 0)
        return ("num_start", seg_idx)

    slot_idx = state[1]
    next_seg = PEAR_JSON_SEGMENTS[slot_idx + 1]
    next_lit_first = next_seg[0]

    def _finish_num_with(c: str) -> Optional[Tuple[Any, ...]]:
        if c != next_lit_first:
            return None
        if len(next_seg) > 1:
            return ("lit", slot_idx + 1, 1)
        return ("accept", 0, 0)

    if kind == "num_start":
        if ch == "-":
            return ("num_after_minus", slot_idx)
        if ch == "0":
            return ("num_zero", slot_idx)
        if "1" <= ch <= "9":
            return ("num_int", slot_idx)
        return None
    if kind == "num_after_minus":
        if ch == "0":
            return ("num_zero", slot_idx)
        if "1" <= ch <= "9":
            return ("num_int", slot_idx)
        return None
    if kind == "num_zero":
        if ch == ".":
            return ("num_dot", slot_idx)
        return _finish_num_with(ch)
    if kind == "num_int":
        if "0" <= ch <= "9":
            return ("num_int", slot_idx)
        if ch == ".":
            return ("num_dot", slot_idx)
        return _finish_num_with(ch)
    if kind == "num_dot":
        if "0" <= ch <= "9":
            return ("num_frac", slot_idx)
        return None
    if kind == "num_frac":
        if "0" <= ch <= "9":
            return ("num_frac", slot_idx)
        return _finish_num_with(ch)
    return None


def _advance_pear_json_str(state: Tuple[Any, ...], text: str) -> Optional[Tuple[Any, ...]]:
    cur: Optional[Tuple[Any, ...]] = state
    if not text:
        return None
    for ch in text:
        if cur is None:
            return None
        cur = _advance_pear_json_char(cur, ch)
    return cur


@dataclass
class CompiledPearPoseGrammar:
    """Tokenizer-level DFA + exact fixed-length backward DP `reachable[state_id, remaining_tokens]`."""

    start_state_id: int
    accept_state_id: int
    num_states: int
    # transitions[state_id] = list of (token_id, next_state_id)
    transitions: Dict[int, List[Tuple[int, int]]]
    # Optional fixed-length reachability table: reachable[rem] = set of state_ids that can reach accept in exactly `rem` tokens
    fixed_len_j: int = 0
    reachable: Dict[int, set[int]] = field(default_factory=dict)

    def allowed_tokens(self, state_id: int, *, remaining_tokens: Optional[int] = None) -> List[int]:
        trans = self.transitions.get(state_id) or []
        if self.fixed_len_j > 0 and remaining_tokens is not None:
            if remaining_tokens <= 0:
                return []
            target_set = self.reachable.get(remaining_tokens - 1, set())
            return [tid for tid, nxt in trans if nxt in target_set]
        return [tid for tid, _ in trans]

    def step(self, state_id: int, token_id: int) -> Optional[int]:
        for tid, nxt in (self.transitions.get(state_id) or []):
            if tid == token_id:
                return nxt
        return None

    def to_compact_dict(self) -> Dict[str, Any]:
        """JSON-serializable compact representation for passing inside SGLang `custom_params`."""
        return {
            "start_state_id": self.start_state_id,
            "accept_state_id": self.accept_state_id,
            "num_states": self.num_states,
            "transitions": {str(k): v for k, v in self.transitions.items()},
            "fixed_len_j": self.fixed_len_j,
            "reachable": {str(k): sorted(v) for k, v in self.reachable.items()},
        }

    @classmethod
    def from_compact_dict(cls, d: Dict[str, Any]) -> "CompiledPearPoseGrammar":
        return cls(
            start_state_id=int(d["start_state_id"]),
            accept_state_id=int(d["accept_state_id"]),
            num_states=int(d["num_states"]),
            transitions={int(k): [(int(t), int(n)) for t, n in v] for k, v in d["transitions"].items()},
            fixed_len_j=int(d.get("fixed_len_j", 0)),
            reachable={int(k): set(int(x) for x in v) for k, v in (d.get("reachable") or {}).items()},
        )


def compile_pear_pose_grammar(
    id_to_piece: Dict[int, str],
    *,
    fixed_len_j: int = 0,
    max_num_piece_len: int = 8,
) -> CompiledPearPoseGrammar:
    """Compile ordered compact PEAR JSON pose grammar over a tokenizer vocabulary with exact fixed-length DP.

    Args:
        id_to_piece: mapping `{token_id: decoded_piece_str}` for non-special vocabulary tokens.
        fixed_len_j: if > 0, precompute `reachable[state, rem]` for `rem in 0..fixed_len_j` so EVERY valid
            readout closes the root `}` in EXACTLY `fixed_len_j` tokens!
    """
    # Filter vocabulary to pieces that ONLY use valid characters of the compact PEAR JSON grammar!
    allowed_chars = set("".join(PEAR_JSON_SEGMENTS) + "-0123456789.")
    cand_pieces: List[Tuple[int, str]] = [
        (int(tid), piece)
        for tid, piece in id_to_piece.items()
        if piece and len(piece) <= max(max_num_piece_len, 24) and set(piece).issubset(allowed_chars)
    ]

    # Enumerate all DFA states cleanly
    all_states: List[Tuple[Any, ...]] = []
    for seg_i, seg in enumerate(PEAR_JSON_SEGMENTS):
        for off in range(len(seg)):
            all_states.append(("lit", seg_i, off))
        if seg_i < len(PEAR_JSON_SEGMENTS) - 1:
            for k in ("num_start", "num_after_minus", "num_zero", "num_int", "num_dot", "num_frac"):
                all_states.append((k, seg_i))
    all_states.append(("accept", 0, 0))

    state_to_id = {st: idx for idx, st in enumerate(all_states)}
    start_id = state_to_id[("lit", 0, 0)]
    accept_id = state_to_id[("accept", 0, 0)]

    # Build transitions (pruning dead states & capping redundant overly long digit pieces)
    transitions: Dict[int, List[Tuple[int, int]]] = {}
    for st, sid in state_to_id.items():
        if sid == accept_id:
            transitions[sid] = []
            continue
        tlist: List[Tuple[int, int]] = []
        for tid, piece in cand_pieces:
            if st[0].startswith("num_") and len(piece) > max_num_piece_len and piece.replace("-", "").replace(".", "").isdigit():
                continue
            nxt = _advance_pear_json_str(st, piece)
            if nxt is not None and nxt in state_to_id:
                tlist.append((tid, state_to_id[nxt]))
        transitions[sid] = tlist

    # Backward DP for exact fixed-length reachability `reachable[rem]`
    reachable: Dict[int, set[int]] = {}
    if fixed_len_j > 0:
        reachable[0] = {accept_id}
        for rem in range(1, fixed_len_j + 1):
            prev_ok = reachable[rem - 1]
            cur_ok: set[int] = set()
            for sid, tlist in transitions.items():
                if any(nxt in prev_ok for _, nxt in tlist):
                    cur_ok.add(sid)
            reachable[rem] = cur_ok
        if start_id not in reachable[fixed_len_j]:
            raise ValueError(
                f"PearPoseGrammar has NO valid compact PEAR pose of exact token length J={fixed_len_j}! "
                f"Pick a calibration witness J with reachable[J] containing start_state."
            )

    return CompiledPearPoseGrammar(
        start_state_id=start_id,
        accept_state_id=accept_id,
        num_states=len(all_states),
        transitions=transitions,
        fixed_len_j=fixed_len_j,
        reachable=reachable,
    )


# ---------------------------------------------------------------------------
# Request-Scoped SGLang CustomLogitProcessor (Arms A, B, C + Deterministic Tape)
# ---------------------------------------------------------------------------

try:
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor as _BaseCustomLogitProcessor
except Exception:
    class _BaseCustomLogitProcessor:  # type: ignore[no-redef]
        def __call__(self, logits: Any, custom_param_list: Optional[List[Dict[str, Any]]] = None) -> Any:
            raise NotImplementedError


class RecheckForkLogitProcessor(_BaseCustomLogitProcessor):
    """Self-contained, `dill`-serializable SGLang `CustomLogitProcessor` for Paired Recheck Causal Fork.

    Per-request `custom_params` schema:
      - `mode`: `"native_tape"` | `"arm_a"` | `"arm_b"` | `"arm_c"`
      - `run_seed`: int
      - `root_id`: str
      - `absolute_turn`: int
      - `temperature`: float (default 1.0)
      - `top_p`: float (default 0.95)
      - `cutoff_pos`: int (Arm B: sealed `g`; Arm C: donor `k`; unused in Arm A/native_tape)
      - `exact_dose_reject_early_close`: bool (Arm C: True = reject early `</think>` before `k` on separate draw stream)
      - `handoff_ids`: list[int] (default `PEAR_HANDOFF_DELIM_IDS`)
      - `post_natural_think_ids`: list[int] (default `PEAR_POST_NATURAL_THINK_JSON_IDS`)
      - `closing_fence_ids`: list[int] (default `PEAR_CLOSING_FENCE_IDS`)
      - `think_close_id`: int (default `PEAR_THINK_CLOSE_ID = 248069`)
      - `im_end_id`: int (default `PEAR_IM_END_ID = 248046`)
      - `grammar`: optional compact dict from `CompiledPearPoseGrammar.to_compact_dict()`
    """

    def __call__(self, logits: Any, custom_param_list: Optional[List[Dict[str, Any]]] = None) -> Any:
        import hashlib as _hashlib
        import torch as _torch

        if not custom_param_list:
            return logits

        def _draw_u(seed: int, root: str, turn: int, stage: str, pos: int) -> float:
            k = f"{int(seed)}|{root}|{int(turn)}|{stage}|{int(pos)}".encode("utf-8")
            d = _hashlib.blake2b(k, digest_size=8).digest()
            return (int.from_bytes(d, "big") + 0.5) / float(1 << 64)

        def _force_single_token(row: Any, tid: int) -> None:
            row.fill_(float("-inf"))
            row[int(tid)] = 0.0

        def _sample_from_tape(row: Any, allowed_ids: Optional[List[int]], temp: float, top_p: float, u: float) -> int:
            scores = row.float()
            if allowed_ids is not None:
                mask = _torch.full_like(scores, float("-inf"))
                idx_t = _torch.tensor(allowed_ids, dtype=_torch.long, device=scores.device)
                mask.index_copy_(0, idx_t, scores.index_select(0, idx_t))
                scores = mask
            if temp > 0.0 and temp != 1.0:
                scores = scores / float(temp)
            probs = _torch.softmax(scores, dim=-1)
            sorted_probs, sorted_idx = _torch.sort(probs, descending=True)
            cum = _torch.cumsum(sorted_probs, dim=-1)
            # Keep smallest prefix with cumulative prob >= top_p (always keeping top-1)
            keep = (cum - sorted_probs) < float(top_p)
            keep[0] = True
            filtered_probs = sorted_probs * keep.to(sorted_probs.dtype)
            total = filtered_probs.sum()
            if total <= 0.0 or not bool(_torch.isfinite(total).item()):
                return int(sorted_idx[0].item())
            cdf = _torch.cumsum(filtered_probs / total, dim=-1)
            pick_pos = int(_torch.searchsorted(cdf, _torch.tensor(u, device=cdf.device, dtype=cdf.dtype)).item())
            pick_pos = min(pick_pos, int(sorted_idx.shape[0]) - 1)
            return int(sorted_idx[pick_pos].item())

        def _advance_grammar_state(gram: Dict[str, Any], body_ids: List[int]) -> Optional[int]:
            st = int(gram["start_state_id"])
            trans = gram["transitions"]
            for b_tid in body_ids:
                nxt_found = None
                for t_id, n_st in trans.get(str(st), []):
                    if int(t_id) == int(b_tid):
                        nxt_found = int(n_st)
                        break
                if nxt_found is None:
                    return None
                st = nxt_found
            return st

        for row_idx, params in enumerate(custom_param_list):
            if not params:
                continue
            mode = str(params.get("mode") or "")
            if mode not in ("native_tape", "arm_a", "arm_b", "arm_c"):
                continue

            req = params.get("__req__")
            output_ids: List[int] = list(getattr(req, "output_ids", None) or params.get("_mock_output_ids") or [])
            pos = len(output_ids)

            run_seed = int(params.get("run_seed", 20261209))
            root_id = str(params.get("root_id", "root"))
            abs_turn = int(params.get("absolute_turn", 0))
            temp = float(params.get("temperature", 1.0))
            top_p = float(params.get("top_p", 0.95))
            think_close_id = int(params.get("think_close_id", 248069))
            im_end_id = int(params.get("im_end_id", 248046))
            handoff_ids = [int(x) for x in (params.get("handoff_ids") or [198, 248069, 271, 71093, 2164, 198])]
            post_nat_ids = [int(x) for x in (params.get("post_natural_think_ids") or [271, 71093, 2164, 198])]
            close_fence_ids = [int(x) for x in (params.get("closing_fence_ids") or [198, 71093, 248046])]
            grammar = params.get("grammar")

            row = logits[row_idx]

            # Helper to run standardized pose readout (shared across Arms A, B, and C!)
            def _handle_post_fence_readout(body_start_pos: int) -> None:
                body_ids = output_ids[body_start_pos:]
                if grammar is None:
                    u_j = _draw_u(run_seed, root_id, abs_turn, "json_body", len(body_ids))
                    chosen = _sample_from_tape(row, None, temp, top_p, u_j)
                    _force_single_token(row, chosen)
                    return

                fixed_j = int(grammar.get("fixed_len_j", 0))
                accept_st = int(grammar["accept_state_id"])
                cur_st = _advance_grammar_state(grammar, body_ids)
                if cur_st == accept_st:
                    # Emit closing fence + <|im_end|> deterministically (consumes 0 random draws!)
                    # Find where body ended
                    fence_offset = 0
                    # Walk backwards to see if closing fence already started
                    if body_ids:
                        # Should only enter accept_st on exact completion; closing fence tracked via fixed_j or prefix
                        pass
                    _force_single_token(row, close_fence_ids[0])
                    return

                if cur_st is None:
                    # Check if we are already inside the closing fence after accept_st
                    # Re-scan longest prefix reaching accept_st
                    acc_end = None
                    st_tmp = int(grammar["start_state_id"])
                    for k_i, b_tid in enumerate(body_ids):
                        nxt_f = None
                        for t_id, n_st in grammar["transitions"].get(str(st_tmp), []):
                            if int(t_id) == int(b_tid):
                                nxt_f = int(n_st)
                                break
                        if nxt_f is None:
                            break
                        st_tmp = nxt_f
                        if st_tmp == accept_st:
                            acc_end = k_i + 1
                    if acc_end is not None:
                        f_off = len(body_ids) - acc_end
                        if f_off < len(close_fence_ids):
                            _force_single_token(row, close_fence_ids[f_off])
                            return
                    _force_single_token(row, im_end_id)
                    return

                rem_j = (fixed_j - len(body_ids)) if fixed_j > 0 else None
                trans_list = grammar["transitions"].get(str(cur_st), [])
                if fixed_j > 0 and rem_j is not None:
                    ok_next = set(int(x) for x in grammar["reachable"].get(str(rem_j - 1), []))
                    allowed = [int(t_id) for t_id, n_st in trans_list if int(n_st) in ok_next]
                else:
                    allowed = [int(t_id) for t_id, _ in trans_list]
                if not allowed:
                    _force_single_token(row, close_fence_ids[0])
                    return
                u_j = _draw_u(run_seed, root_id, abs_turn, "json_body", len(body_ids))
                chosen = _sample_from_tape(row, allowed, temp, top_p, u_j)
                _force_single_token(row, chosen)

            # Optional on-policy sealed grounding prefix G = output_ids[:g] (replayed token-by-token inside processor
            # for bit-exact cross-restart parity & honest autoregressive timing without stuffing G into the prompt!)
            sealed_prefix_ids = [int(x) for x in (params.get("sealed_prefix_ids") or [])]

            # Mode 0: native_tape (unmodified free xhigh decoding on deterministic request-local tape)
            if mode == "native_tape":
                u_t = _draw_u(run_seed, root_id, abs_turn, "thought", pos)
                chosen = _sample_from_tape(row, None, temp, top_p, u_t)
                _force_single_token(row, chosen)
                continue

            # Mode A: permit_recheck (replay G for pos < g if provided, then free thought until </think>, then standardized J pose!)
            if mode == "arm_a":
                if pos < len(sealed_prefix_ids):
                    _force_single_token(row, sealed_prefix_ids[pos])
                elif think_close_id not in output_ids:
                    u_t = _draw_u(run_seed, root_id, abs_turn, "thought", pos)
                    chosen = _sample_from_tape(row, None, temp, top_p, u_t)
                    _force_single_token(row, chosen)
                else:
                    tc_idx = output_ids.index(think_close_id)
                    after_tc = pos - (tc_idx + 1)
                    if after_tc < len(post_nat_ids):
                        _force_single_token(row, post_nat_ids[after_tc])
                    else:
                        _handle_post_fence_readout(tc_idx + 1 + len(post_nat_ids))
                continue

            # Mode B: cutoff_after_grounding (replay G for pos < cutoff_pos == g, then forced handoff + J pose readout)
            if mode == "arm_b":
                cutoff_pos = int(params["cutoff_pos"])
                if pos < cutoff_pos:
                    if pos < len(sealed_prefix_ids):
                        _force_single_token(row, sealed_prefix_ids[pos])
                    else:
                        u_t = _draw_u(run_seed, root_id, abs_turn, "thought", pos)
                        chosen = _sample_from_tape(row, None, temp, top_p, u_t)
                        _force_single_token(row, chosen)
                elif pos < cutoff_pos + len(handoff_ids):
                    _force_single_token(row, handoff_ids[pos - cutoff_pos])
                else:
                    _handle_post_fence_readout(cutoff_pos + len(handoff_ids))
                continue

            # Mode C: matched_length_phase_blind (replay G[:min(g,k)], free tape for g <= pos < k if k > g, handoff at k)
            if mode == "arm_c":
                donor_k = int(params["cutoff_pos"])
                exact_dose = bool(params.get("exact_dose_reject_early_close", True))
                if not exact_dose and think_close_id in output_ids:
                    # Budget-matched variant: honor natural early </think> before k
                    tc_idx = output_ids.index(think_close_id)
                    after_tc = pos - (tc_idx + 1)
                    if after_tc < len(post_nat_ids):
                        _force_single_token(row, post_nat_ids[after_tc])
                    else:
                        _handle_post_fence_readout(tc_idx + 1 + len(post_nat_ids))
                    continue

                if pos < donor_k:
                    if pos < len(sealed_prefix_ids):
                        _force_single_token(row, sealed_prefix_ids[pos])
                    else:
                        u_t = _draw_u(run_seed, root_id, abs_turn, "thought", pos)
                        chosen = _sample_from_tape(row, None, temp, top_p, u_t)
                        if exact_dose and chosen in (think_close_id, im_end_id):
                            # Spec Section 3: record first proposed early closer & reject on a SEPARATE draw stream!
                            orig_chosen = int(chosen)
                            row_masked = row.clone()
                            row_masked[think_close_id] = float("-inf")
                            row_masked[im_end_id] = float("-inf")
                            u_rej = _draw_u(run_seed, root_id, abs_turn, "thought_early_reject", pos)
                            chosen = _sample_from_tape(row_masked, None, temp, top_p, u_rej)
                            log_path = params.get("early_close_log_path")
                            if log_path:
                                try:
                                    import json as _json
                                    with open(str(log_path), "a", encoding="utf-8") as _ef:
                                        _ef.write(_json.dumps({
                                            "root_id": root_id,
                                            "absolute_turn": abs_turn,
                                            "pos": int(pos),
                                            "donor_k": int(donor_k),
                                            "proposed_id": orig_chosen,
                                            "replacement_id": int(chosen),
                                        }) + "\n")
                                except Exception:
                                    pass
                        _force_single_token(row, chosen)
                elif pos < donor_k + len(handoff_ids):
                    _force_single_token(row, handoff_ids[pos - donor_k])
                else:
                    _handle_post_fence_readout(donor_k + len(handoff_ids))
                continue

        return logits


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test: Positive/Negative GroundingFSM-v1 Fixtures & Fixed-Length Grammar DP
# ---------------------------------------------------------------------------


def _tokenize_ws_fixture(text: str) -> Tuple[List[int], List[str]]:
    """Deterministic sub-phrase tokenizer preserving spaces/punctuation for pure-CPU FSM testing."""
    pieces = re.findall(r"\s+|[^\s.,;:()]+|[.,;:()]", text)
    return list(range(100, 100 + len(pieces))), pieces


def _run_self_test() -> int:
    # 1. GroundingFSM-v1 POSITIVE fixtures (spec Section 3 exact example + variants!)
    # 1a. Spec verbatim example: fork MUST commit right at `cm.` BEFORE `Wait`!
    t_ids, t_pcs = _tokenize_ws_fixture(
        "wrist: bowl at (365,175) px; x offset=+7.1 cm; y offset=+13.6 cm. Wait let me double check."
    )
    res1 = scan_tokens_with_grounding_fsm(t_ids, t_pcs)
    assert res1["eligible"] and res1["status"] == "committed", f"Spec example failed: {res1}"
    g1 = res1["commit_token_idx"]
    prefix1 = "".join(t_pcs[:g1])
    assert "Wait" not in prefix1 and prefix1.endswith("."), f"Forked at wrong boundary: {prefix1!r}"
    assert abs(res1["estimate"]["x_cm"] - 7.1) < 1e-6 and abs(res1["estimate"]["y_cm"] - 13.6) < 1e-6
    assert res1["estimate"]["camera"] == "wrist" and res1["estimate"]["pixel_uv"] == [365, 175]

    # 1b. Equation RHS rule (must extract final RHS `+7.1`, NOT operand `26.2`, and y before x order!)
    t_ids2, t_pcs2 = _tokenize_ws_fixture(
        "In the wrist camera, center is (240, 240). The black bowl is at (365, 175) px. "
        "Depth z = 26.2 cm. y offset = 26.2*(365-240)/240 = +13.6 cm, x offset = 26.2*(240-175)/240 = +7.1 cm."
    )
    res2 = scan_tokens_with_grounding_fsm(t_ids2, t_pcs2)
    assert res2["eligible"], f"Equation RHS fixture failed: {res2}"
    assert abs(res2["estimate"]["x_cm"] - 7.1) < 1e-6 and abs(res2["estimate"]["y_cm"] - 13.6) < 1e-6
    assert res2["estimate"]["pixel_uv"] == [365, 175], f"Mistook center (240,240) as target: {res2}"
    assert abs(res2["estimate"]["depth_cm"] - 26.2) < 1e-6

    # 1c. Labelled metric tuple in mm -> converted cleanly to cm!
    t_ids3, t_pcs3 = _tokenize_ws_fixture(
        "In agentview camera, red mug at (180, 290) px; offset = (-45, +80) mm. Next move."
    )
    res3 = scan_tokens_with_grounding_fsm(t_ids3, t_pcs3)
    assert res3["eligible"] and abs(res3["estimate"]["x_cm"] - (-4.5)) < 1e-6 and abs(res3["estimate"]["y_cm"] - 8.0) < 1e-6

    # 1d. Verifier regression (#318): parenthesized `(dx, dy)` tuple label + real PEAR `bowl's center is` & `≈` / `= ~` phrasing!
    t_ids4, t_pcs4 = _tokenize_ws_fixture(
        "wrist: bowl at (365,175) px; (dx, dy) = (+7.1, +13.6) cm. Next."
    )
    res4 = scan_tokens_with_grounding_fsm(t_ids4, t_pcs4)
    assert res4["eligible"], f"Parenthesized (dx, dy) tuple failed: {res4}"
    assert abs(res4["estimate"]["x_cm"] - 7.1) < 1e-6 and abs(res4["estimate"]["y_cm"] - 13.6) < 1e-6

    t_ids5, t_pcs5 = _tokenize_ws_fixture(
        "wrist: the bowl's center is (255, 225) px; x offset ≈ +1.5cm, y offset = ~-2.3 cm. Move."
    )
    res5 = scan_tokens_with_grounding_fsm(t_ids5, t_pcs5)
    assert res5["eligible"], f"Real PEAR center/tilde phrasing failed: {res5}"
    assert res5["estimate"]["pixel_uv"] == [255, 225]
    assert abs(res5["estimate"]["x_cm"] - 1.5) < 1e-6 and abs(res5["estimate"]["y_cm"] - (-2.3)) < 1e-6

    # 1e. GroundingFSM-v2 real PEAR-27B xhigh fixtures (#344/#345 calibration regressions):
    # - Signed axis labels `+x: 15*(28/240) ≈ 1.75 cm.` + `+y: ~0.6 cm.` BEFORE `Actually`
    t_ids6, t_pcs6 = _tokenize_ws_fixture(
        "In wrist camera, can at approximately (245, 225) in the image, near the center (240, 240). "
        "Offset: dy_img = -15 px (up) => +x: 15 * (28/240) ≈ 1.75 cm. dx_img = +5 px (right) => +y: ~0.6 cm. "
        "Actually, let's just descend now."
    )
    res6 = scan_tokens_with_grounding_fsm(t_ids6, t_pcs6)
    assert res6["eligible"], f"v2 signed +x/+y fixture failed: {res6}"
    assert abs(res6["estimate"]["x_cm"] - 1.75) < 1e-6 and abs(res6["estimate"]["y_cm"] - 0.6) < 1e-6
    assert "Actually" not in "".join(t_pcs6[: res6["commit_token_idx"]])

    # - Non-clobbering: `Offset x = 4.43 cm. So target x = 47.8. Offset y = -6.1 cm.` MUST commit on Offset y = -6.1 cm!
    t_ids7, t_pcs7 = _tokenize_ws_fixture(
        "In the wrist camera, butter box at (185, 200). Offset x = 26.6*40/240 = 4.43 cm. "
        "So target x = 43.4 + 4.4 ≈ 47.8. Offset y = 26.6*(-55)/240 = -6.1 cm. Target y = -17.0 - 6.1 ≈ -23.1."
    )
    res7 = scan_tokens_with_grounding_fsm(t_ids7, t_pcs7)
    assert res7["eligible"] and res7["estimate"]["estimate_type"] == "relative_offset", f"v2 non-clobber failed: {res7}"
    assert abs(res7["estimate"]["x_cm"] - 4.43) < 1e-6 and abs(res7["estimate"]["y_cm"] - (-6.1)) < 1e-6

    # - Aligned vertical `z` commitment MUST NOT truncate on decimal `~0.` of `~0.5.`!
    t_ids8, t_pcs8 = _tokenize_ws_fixture(
        "Current wrist camera: knob at (245, 240), essentially directly below the gripper. Descend to z ~0.5. Keep gripper open."
    )
    res8 = scan_tokens_with_grounding_fsm(t_ids8, t_pcs8)
    assert res8["eligible"] and res8["estimate"]["estimate_type"] == "aligned_vertical_z", f"v2 aligned z failed: {res8}"
    assert abs(res8["estimate"]["depth_cm"] - 0.5) < 1e-6, f"Truncated decimal z: {res8}"

    # - Aligned gripper commitment commits on declarative `.` and NEVER on uncertain `?`!
    t_ids9, t_pcs9 = _tokenize_ws_fixture(
        "In the wrist camera, the bottle is between the fingers. Next I should close the gripper to grasp the bottle. Wait let me check."
    )
    res9 = scan_tokens_with_grounding_fsm(t_ids9, t_pcs9)
    assert res9["eligible"] and res9["estimate"]["estimate_type"] == "aligned_gripper_action", f"v2 gripper failed: {res9}"
    assert "Wait" not in "".join(t_pcs9[: res9["commit_token_idx"]])

    t_ids9q, t_pcs9q = _tokenize_ws_fixture(
        "In the wrist camera, the bottle appears to be between the fingers? Should I close the gripper to grasp the bottle? Wait."
    )
    res9q = scan_tokens_with_grounding_fsm(t_ids9q, t_pcs9q)
    assert not res9q["eligible"], f"Uncertain question falsely committed: {res9q}"

    # - Sign preservation on `x offset: 10 px down => -x: ~0.7 cm.`
    t_ids10, t_pcs10 = _tokenize_ws_fixture(
        "In wrist camera, plate at (265, 250). y offset ≈ 1.9 cm. x offset: 10 px down => -x: ~0.7 cm. Done."
    )
    res10 = scan_tokens_with_grounding_fsm(t_ids10, t_pcs10)
    assert res10["eligible"] and abs(res10["estimate"]["x_cm"] - (-0.7)) < 1e-6, f"v2 -x sign failed: {res10}"

    # 2. GroundingFSM-v1 NEGATIVE fixtures!
    # 2a-0. Verifier regression (#318): second target MUST reset group so bowl's x NEVER pairs with plate's y!
    t_ids_xpair, t_pcs_xpair = _tokenize_ws_fixture(
        "wrist: bowl at (365, 175) px; x offset = +7.1 cm. Now looking at the white ceramic plate at (120, 300) px; y offset = +13.6 cm."
    )
    res_xpair = scan_tokens_with_grounding_fsm(t_ids_xpair, t_pcs_xpair)
    assert not res_xpair["eligible"], f"Second-target cross-pairing bug: {res_xpair}"
    # 2a. Pre-completion recheck marker (`Wait`, `double-checking`, `actually`, `recalculating`) -> INELIGIBLE!
    for kw in ("Wait", "double-checking", "actually", "recalculating", "recheck"):
        ids_n, pcs_n = _tokenize_ws_fixture(
            f"wrist: bowl at (365,175) px; x offset=+7.1 cm; {kw}, y offset=+13.6 cm."
        )
        rn = scan_tokens_with_grounding_fsm(ids_n, pcs_n)
        assert not rn["eligible"] and rn["status"] == "ineligible_pre_completion_recheck", f"Failed pre-recheck {kw}: {rn}"

    # 2b. Single token combining completion + later lexical material -> `boundary_not_representable` (never split!)
    rn_b = scan_tokens_with_grounding_fsm(
        [1, 2, 3, 4],
        ["wrist: bowl at (365,175) px; ", "x offset=+7.1 cm; ", "y offset=+13.6 ", "cm. Wait"],
    )
    assert not rn_b["eligible"] and rn_b["status"] == "boundary_not_representable", f"Failed unsplitable token: {rn_b}"

    # 2c. Naked (u, v), depth alone, x alone, and natural close before grounding -> NEVER fire!
    for label, txt in (
        ("naked_uv", "wrist: bowl at (365, 175) px. Move right."),
        ("depth_only", "wrist: bowl at (365, 175) px. depth z = 25.0 cm."),
        ("x_only", "wrist: bowl at (365, 175) px. x offset = +7.1 cm."),
        ("mixed_abs_rel", "wrist: bowl at (365, 175) px. x offset = +7.1 cm; target y = +13.6 cm."),
        ("partial_num_eof", "wrist: bowl at (365, 175) px. x offset = +7.1 cm; y offset = +13.6 cm"),  # missing terminator!
    ):
        ids_k, pcs_k = _tokenize_ws_fixture(txt)
        rk = scan_tokens_with_grounding_fsm(ids_k, pcs_k)
        assert not rk["eligible"], f"Negative fixture {label} falsely fired: {rk}"

    # 2d. Natural </think> before grounding -> `natural_close_before_grounding`
    rn_nc = scan_tokens_with_grounding_fsm([1, PEAR_THINK_CLOSE_ID], ["wrist: bowl at (365,175) px.", "</think>"])
    assert not rn_nc["eligible"] and rn_nc["status"] == "natural_close_before_grounding"

    # 2e. Mechanism audit distinguishes `not_restated`, `unchanged`, and `revised`
    ma_nr = extract_mechanism_audit_estimates("wrist: bowl at (365,175) px; x offset=+7.1 cm; y offset=+13.6 cm.")
    assert ma_nr["revision_status"] == "not_restated"
    ma_rev = extract_mechanism_audit_estimates(
        "wrist: bowl at (365,175) px; x offset=+7.1 cm; y offset=+13.6 cm. Wait, recalculating: x offset=-2.0 cm; y offset=+11.0 cm."
    )
    assert ma_rev["revision_status"] == "revised" and ma_rev["has_recheck_marker"]
    assert abs(ma_rev["first_estimate"]["x_cm"] - 7.1) < 1e-6 and abs(ma_rev["last_revised_estimate"]["x_cm"] - (-2.0)) < 1e-6
    # Regression (#405): v2 `sign_lbl` branch (`+x:` / `-y:` where `group("label")` is None) must not raise NoneType.lower()!
    ma_sign = extract_mechanism_audit_estimates(
        "wrist: bowl at (365,175) px; +x: 15 * (28/240) ≈ 1.75 cm. -y: 12 * (40/240) ≈ 2.0 cm."
    )
    assert ma_sign["num_metric_estimates"] == 1
    assert abs(ma_sign["first_estimate"]["x_cm"] - 1.75) < 1e-6 and abs(ma_sign["first_estimate"]["y_cm"] - (-2.0)) < 1e-6

    # 3. Exact Fixed-Length J PEAR Pose Grammar DP check (pure CPU char-level vocab!)
    chars = sorted(set("".join(PEAR_JSON_SEGMENTS) + "-0123456789."))
    toy_vocab = {i + 1: ch for i, ch in enumerate(chars)}
    # Sample valid pose: {"arm":{"x":1,"y":2,"z":3,"roll":0,"pitch":0,"yaw":0},"gripper":{"width":0}} (len 75 chars)
    sample_pose = '{"arm":{"x":1.5,"y":-2,"z":3,"roll":0,"pitch":0,"yaw":0},"gripper":{"width":0}}'
    j_len = len(sample_pose)
    gram = compile_pear_pose_grammar(toy_vocab, fixed_len_j=j_len)
    # Walk sample_pose and verify EVERY token is allowed and ends at accept_state_id in EXACTLY j_len tokens!
    char_to_id = {ch: tid for tid, ch in toy_vocab.items()}
    st = gram.start_state_id
    for idx, ch in enumerate(sample_pose):
        allowed = gram.allowed_tokens(st, remaining_tokens=j_len - idx)
        tid = char_to_id[ch]
        assert tid in allowed, f"Valid char {ch!r} at pos {idx} disallowed!"
        st = gram.step(st, tid)
        assert st is not None
    assert st == gram.accept_state_id
    # Round-trip compact serialization
    gram2 = CompiledPearPoseGrammar.from_compact_dict(gram.to_compact_dict())
    assert gram2.fixed_len_j == j_len and gram2.start_state_id == gram.start_state_id

    # 4. Request-local tape determinism check (same key -> bit-identical draw; different stage -> independent!)
    u1 = tape_uniform_draw(run_seed=20261209, root_id="r001", absolute_turn=4, stage="thought", position=17)
    u2 = tape_uniform_draw(run_seed=20261209, root_id="r001", absolute_turn=4, stage="thought", position=17)
    u_json = tape_uniform_draw(run_seed=20261209, root_id="r001", absolute_turn=4, stage="json_body", position=17)
    assert u1 == u2 and u1 != u_json and 0.0 < u1 < 1.0

    # 5. End-to-end RecheckForkLogitProcessor state-machine test (Arms A, B, C exact-dose & budget-matched!)
    import sys
    import tempfile
    import types

    injected_mock_torch = False
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            injected_mock_torch = True

            class _MockTensor:
                def __init__(self, vals: List[float]):
                    self._v = [float(x) for x in vals]
                    self.device = "cpu"
                    self.dtype = float

                @property
                def shape(self) -> Tuple[int, ...]:
                    return (len(self._v),)

                def float(self) -> "_MockTensor":
                    return _MockTensor(list(self._v))

                def clone(self) -> "_MockTensor":
                    return _MockTensor(list(self._v))

                def to(self, _dtype: Any) -> "_MockTensor":
                    return self

                def fill_(self, x: float) -> "_MockTensor":
                    self._v = [float(x)] * len(self._v)
                    return self

                def __getitem__(self, idx: int) -> Any:
                    return _MockScalar(self._v[int(idx)])

                def __setitem__(self, idx: int, val: float) -> None:
                    self._v[int(idx)] = float(val)

                def __truediv__(self, other: Any) -> "_MockTensor":
                    d = other._v if isinstance(other, _MockTensor) else [float(other)] * len(self._v)
                    return _MockTensor([a / b for a, b in zip(self._v, d)])

                def __sub__(self, other: "_MockTensor") -> "_MockTensor":
                    return _MockTensor([a - b for a, b in zip(self._v, other._v)])

                def __lt__(self, other: float) -> "_MockTensor":
                    return _MockTensor([1.0 if a < float(other) else 0.0 for a in self._v])

                def __mul__(self, other: "_MockTensor") -> "_MockTensor":
                    return _MockTensor([a * b for a, b in zip(self._v, other._v)])

                def index_select(self, _dim: int, idx_t: "_MockTensor") -> "_MockTensor":
                    return _MockTensor([self._v[int(i)] for i in idx_t._v])

                def index_copy_(self, _dim: int, idx_t: "_MockTensor", src: "_MockTensor") -> "_MockTensor":
                    for i, val in zip(idx_t._v, src._v):
                        self._v[int(i)] = float(val)
                    return self

                def sum(self) -> "_MockScalar":
                    return _MockScalar(sum(self._v))

            class _MockScalar:
                def __init__(self, val: float):
                    self._x = float(val)

                def item(self) -> float:
                    return self._x

                def __le__(self, other: float) -> bool:
                    return self._x <= float(other)

                def __float__(self) -> float:
                    return self._x

            m_torch = types.ModuleType("torch")
            m_torch.long = int
            m_torch.tensor = lambda v, dtype=None, device=None: _MockTensor(v if isinstance(v, list) else [v])
            m_torch.full_like = lambda t, fill_value: _MockTensor([float(fill_value)] * len(t._v))

            def _softmax(t: _MockTensor, dim: int = -1) -> _MockTensor:
                mx = max(x for x in t._v if math.isfinite(x))
                exps = [math.exp(x - mx) if math.isfinite(x) else 0.0 for x in t._v]
                s = sum(exps) or 1.0
                return _MockTensor([e / s for e in exps])

            def _sort(t: _MockTensor, descending: bool = False) -> Tuple[_MockTensor, _MockTensor]:
                pairs = sorted(enumerate(t._v), key=lambda kv: kv[1], reverse=descending)
                return _MockTensor([v for _, v in pairs]), _MockTensor([float(i) for i, _ in pairs])

            def _cumsum(t: _MockTensor, dim: int = -1) -> _MockTensor:
                out: List[float] = []
                acc = 0.0
                for x in t._v:
                    acc += x
                    out.append(acc)
                return _MockTensor(out)

            def _searchsorted(cdf: _MockTensor, u_t: _MockTensor) -> _MockScalar:
                u = u_t._v[0]
                for i, c in enumerate(cdf._v):
                    if c >= u:
                        return _MockScalar(float(i))
                return _MockScalar(float(len(cdf._v) - 1))

            m_torch.softmax = _softmax
            m_torch.sort = _sort
            m_torch.cumsum = _cumsum
            m_torch.searchsorted = _searchsorted
            m_torch.isfinite = lambda s: _MockScalar(1.0 if math.isfinite(float(s)) else 0.0)
            sys.modules["torch"] = m_torch

    try:
        proc = RecheckForkLogitProcessor()
        vocab_n = 128
        think_close_t = 120
        im_end_t = 121
        handoff_t = [110, think_close_t, 111, 112, 113, 110]
        post_nat_t = [111, 112, 113, 110]
        close_fence_t = [110, 112, im_end_t]
        gram_dict = gram.to_compact_dict()

        def _simulate_arm(
            mode: str,
            *,
            cutoff_pos: int = 0,
            exact_dose: bool = True,
            log_path: Optional[str] = None,
            sealed_prefix: Optional[List[int]] = None,
        ) -> List[int]:
            out: List[int] = []
            for step_i in range(j_len + 30):
                # Synthetic deterministic logits: natural </think> peaks strongly at step 6
                base_logits = [0.1 * ((k + step_i) % 7) for k in range(vocab_n)]
                base_logits[think_close_t] = 20.0 if step_i == 6 else -20.0
                base_logits[im_end_t] = -20.0
                if injected_mock_torch:
                    logits_batch = [sys.modules["torch"].tensor(base_logits)]
                else:
                    import torch as _rt
                    logits_batch = _rt.tensor([base_logits], dtype=_rt.float32)

                class _Req:
                    output_ids = list(out)

                params: Dict[str, Any] = {
                    "__req__": _Req(),
                    "mode": mode,
                    "run_seed": 20261209,
                    "root_id": "unit_root_0",
                    "absolute_turn": 3,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "cutoff_pos": cutoff_pos,
                    "exact_dose_reject_early_close": exact_dose,
                    "handoff_ids": handoff_t,
                    "post_natural_think_ids": post_nat_t,
                    "closing_fence_ids": close_fence_t,
                    "think_close_id": think_close_t,
                    "im_end_id": im_end_t,
                    "grammar": gram_dict,
                }
                if sealed_prefix is not None:
                    params["sealed_prefix_ids"] = list(sealed_prefix)
                if log_path:
                    params["early_close_log_path"] = log_path
                proc(logits_batch, [params])
                row_vals = logits_batch[0]._v if injected_mock_torch else logits_batch[0].tolist()
                nxt = max(range(len(row_vals)), key=lambda i: row_vals[i])
                out.append(int(nxt))
                if nxt == im_end_t:
                    break
            return out

        out_a = _simulate_arm("arm_a")
        out_b = _simulate_arm("arm_b", cutoff_pos=4)
        with tempfile.NamedTemporaryFile(mode="r+", suffix=".jsonl") as tf:
            out_c_exact = _simulate_arm("arm_c", cutoff_pos=9, exact_dose=True, log_path=tf.name)
            tf.seek(0)
            ec_lines = [json.loads(ln) for ln in tf.read().splitlines() if ln.strip()]
        out_c_budget = _simulate_arm("arm_c", cutoff_pos=9, exact_dose=False)

        # Prefix G parity: A and B MUST agree ID-for-ID on [:4]
        assert out_a[:4] == out_b[:4], f"A/B prefix mismatch: {out_a[:4]} vs {out_b[:4]}"
        # Arm B length MUST be exact: g(4) + handoff(6) + J + close_fence(3)
        assert len(out_b) == 4 + len(handoff_t) + j_len + len(close_fence_t), f"Arm B len wrong: {len(out_b)}"
        assert out_b[4 : 4 + len(handoff_t)] == handoff_t
        assert out_b[-len(close_fence_t) :] == close_fence_t
        # Arm A natural close at step 6 -> length = 7 + post_nat(4) + J + close_fence(3)
        assert out_a[6] == think_close_t
        assert len(out_a) == 7 + len(post_nat_t) + j_len + len(close_fence_t), f"Arm A len wrong: {len(out_a)}"
        # Arm C exact-dose with k=9 (> tc_A=6): matches A up to 6, rejects </think> at 6, logs early close, closes at 9!
        assert out_c_exact[:6] == out_a[:6], "Arm C failed prefix parity before early-close rejection!"
        assert out_c_exact[6] != think_close_t, "Arm C exact-dose failed to reject early </think>!"
        assert len(ec_lines) == 1 and ec_lines[0]["pos"] == 6 and ec_lines[0]["proposed_id"] == think_close_t
        assert len(out_c_exact) == 9 + len(handoff_t) + j_len + len(close_fence_t), f"Arm C exact len wrong: {len(out_c_exact)}"
        # Arm C budget-matched with k=9 honors natural close at 6 (matches Arm A!)
        assert out_c_budget == out_a, "Arm C budget-matched should match Arm A on natural early close!"
        # Decode Arm B pose body and assert valid JSON!
        b_body = "".join(toy_vocab[tid] for tid in out_b[4 + len(handoff_t) : 4 + len(handoff_t) + j_len])
        parsed_b = json.loads(b_body)
        assert set(parsed_b.keys()) == {"arm", "gripper"}

        # 5b. Cross-restart `sealed_prefix_ids` causal replay test (#400/#402):
        # Simulate an arbitrary on-policy sealed prefix G=[42, 43, 44, 45] (g=4) that differs from restarted logits!
        sealed_g_ids = [42, 43, 44, 45]
        sp_a = _simulate_arm("arm_a", sealed_prefix=sealed_g_ids)
        sp_b = _simulate_arm("arm_b", cutoff_pos=4, sealed_prefix=sealed_g_ids)
        sp_c_lt = _simulate_arm("arm_c", cutoff_pos=2, exact_dose=True, sealed_prefix=sealed_g_ids)   # k < g
        sp_c_eq = _simulate_arm("arm_c", cutoff_pos=4, exact_dose=True, sealed_prefix=sealed_g_ids)   # k == g
        with tempfile.NamedTemporaryFile(mode="r+", suffix=".jsonl") as tf2:
            sp_c_gt = _simulate_arm("arm_c", cutoff_pos=9, exact_dose=True, log_path=tf2.name, sealed_prefix=sealed_g_ids)  # k > g + early close
            tf2.seek(0)
            ec_lines2 = [json.loads(ln) for ln in tf2.read().splitlines() if ln.strip()]
        assert sp_a[:4] == sealed_g_ids and sp_b[:4] == sealed_g_ids
        assert sp_a[6] == think_close_t and len(sp_b) == 4 + len(handoff_t) + j_len + len(close_fence_t)
        assert sp_c_lt[:2] == sealed_g_ids[:2] and len(sp_c_lt) == 2 + len(handoff_t) + j_len + len(close_fence_t)
        assert sp_c_eq == sp_b, "Arm C with k==g should match Arm B identically under sealed_prefix_ids!"
        # For k > g: matches sealed G on [:4], matches Arm A bit-for-bit on [4:6], rejects </think> at 6, closes at 9!
        assert sp_c_gt[:4] == sealed_g_ids
        assert sp_c_gt[4:6] == sp_a[4:6], "Arm C[g:tc_A] diverged from Arm A[g:tc_A]!"
        assert sp_c_gt[6] != think_close_t and len(ec_lines2) == 1 and ec_lines2[0]["pos"] == 6
        assert len(sp_c_gt) == 9 + len(handoff_t) + j_len + len(close_fence_t)
    finally:
        if injected_mock_torch:
            sys.modules.pop("torch", None)

    print(
        "RECHECK_LOGIT_PROCESSOR_SELF_TEST_OK: GroundingFSM-v1 (positive/negative/unsplitable/RHS/recheck fixtures), "
        "mechanism audit, exact fixed-length-J PEAR JSON pose grammar DP, request-local random tape, "
        "and end-to-end Arm A/B/C logit processor transitions verified."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _run_self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
