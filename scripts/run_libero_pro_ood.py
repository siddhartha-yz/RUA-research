#!/usr/bin/env python3
"""Priority 3: Deterministic, Zero-Privilege OOD Perturbation Evaluation Harness (`LIBERO-Pro` / `LIBERO-Plus` style).

Evaluates vision-language-action / VLM manipulation policies (PEAR Vanilla `xhigh K=1`,
`Adaptive K=4`, `VisualFoldTracker` periodic `W=2,M=4`, or LoRA/SFT checkpoints served via SGLang)
under strictly reproducible, zero-oracle out-of-distribution perturbations without downloading
large external datasets or modifying any Priority 1 files.

Literature Perturbation Taxonomy Implemented:
  Aligned with `LIBERO-PRO` (Zxy-MLlab/LIBERO-PRO) and `LIBERO-Plus` (sylvestf/LIBERO-plus):
  1. `clean`             — Unperturbed held-out init states (paired reference baseline).
  2. `lang_paraphrase`   — Deterministic unseen instruction paraphrases (verb/noun/preposition
                           synonyms + clause restructurings applied BEFORE PEAR's `left<->right`
                           frame mirroring so spatial polarity is 100% preserved).
  3. `rgb_lighting`      — Deterministic per-episode illumination gain, contrast, gamma, and
                           warm/cool white-balance color-temperature shift on both 512x512 views.
  4. `rgb_sensor_noise`  — Deterministic per-frame additive Gaussian sensor noise + mild 3x3
                           defocus blur blend (simulating real camera sensor degradation).
  5. `rgb_camera_jitter` — Deterministic per-episode small viewpoint crop/translation & zoom
                           rescaled back to 512x512 (simulating camera mount/extrinsic shift).
  6. `rgb_visual`        — Combined `rgb_lighting + rgb_sensor_noise + rgb_camera_jitter`.
  7. `obj_position`      — Physical MuJoCo `qpos` freejoint `(x, y)` displacement (`3..7 cm`)
                           with deterministic rejection sampling enforcing table workspace bounds,
                           pairwise object clearance (`>= 6 cm`), post-settle contact penetration
                           `< 5 mm`, vertical drop `< 3 cm`, and `not _check_success()`.
  8. `robot_init`        — Physical Panda 7-DoF starting joint angle perturbation (`|dq| <= 0.12 rad`,
                           clamped strictly inside `jnt_range` with `0.15 rad` margin) verified
                           collision-free and non-pre-solved after 10 stabilization steps.
  9. `compound_ood`      — Multi-axis stress test (`lang_paraphrase + obj_position + rgb_lighting
                           + rgb_sensor_noise`).

Architecture:
  - Imports `StatefulPearLiberoSession` & `MotionController` READ-ONLY from `pear_libero_worker.py`
    when invoked with `--worker-mode` (zero edits to any Priority 1 file!).
  - Full telemetry parity with `run_chunk_fold_sweep.py`: reports `final_sr`, `SR@180s/@300s/@600s`
    (wall-clock & effective robot time), `succ_eff_tts_sec`, `wait_stall_ratio`, `avg_chunk_size`,
    `interrupts_triggered`, `parse_error_rate`, paired McNemar vs `clean`, and hard `saw_ts_in_resp == 0`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import hashlib
import io
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_chunk_fold_sweep import (  # noqa: E402
    LIBERO_CONTROL_HZ,
    VisualFoldTracker,
    _finalize_episode_metrics,
    _make_pear_obs_message,
    build_pear_prompts,
    format_pear_chunk_compact,
    parse_int_spec,
    parse_pear_action_chunk,
    stream_chat_completion,
)

# ---------------------------------------------------------------------------
# Supported Perturbation Axes & Constants
# ---------------------------------------------------------------------------

VALID_AXES: Tuple[str, ...] = (
    "clean",
    "lang_paraphrase",
    "rgb_lighting",
    "rgb_sensor_noise",
    "rgb_camera_jitter",
    "rgb_visual",
    "obj_position",
    "robot_init",
    "compound_ood",
)

SUITES: Tuple[str, ...] = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

WALL_CLOCK_BUDGETS_OOD: Tuple[float | None, ...] = (60.0, 120.0, 180.0, 300.0, 600.0, None)

# Default exclusion ranges protecting ALL train, eval, and P1 calibration splits!
DEFAULT_EXCLUDE_RANGES: Tuple[str, ...] = (
    "libero_spatial:0-31",
    "libero_object:0-31",
    "libero_goal:0-31",
)


# ---------------------------------------------------------------------------
# Deterministic Seed Derivation (`blake2b`, 100% OS & PYTHONHASHSEED-independent)
# ---------------------------------------------------------------------------


def derive_seed(*parts: Any) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "big")


def expand_axis_components(axis: str) -> set[str]:
    if axis not in VALID_AXES:
        raise ValueError(f"Unknown OOD axis {axis!r}; valid axes: {VALID_AXES}")
    if axis == "clean":
        return set()
    if axis == "rgb_visual":
        return {"rgb_lighting", "rgb_sensor_noise", "rgb_camera_jitter"}
    if axis == "compound_ood":
        return {"lang_paraphrase", "obj_position", "rgb_lighting", "rgb_sensor_noise"}
    return {axis}


def parse_exclusion_ranges(exclude_ranges: Sequence[str]) -> Dict[str, set[int]]:
    out: Dict[str, set[int]] = {}
    for entry in exclude_ranges:
        if not entry.strip():
            continue
        suite_s, rng_s = entry.split(":", 1)
        suite = suite_s.strip()
        out.setdefault(suite, set()).update(parse_int_spec(rng_s))
    return out


# ---------------------------------------------------------------------------
# Axis 1: Deterministic Unseen Language Paraphrase (`LIBERO-Pro` / `LIBERO-Plus`)
# ---------------------------------------------------------------------------

# Verbatim PEAR `left <-> right` mirror helper (kept local so zero Priority 1 imports needed in driver!)
_LEFT_RIGHT_RE = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def mirror_instruction_local(instruction: str) -> str:
    def _swap(m: re.Match[str]) -> str:
        w = m.group(0)
        rep = "right" if w.lower() == "left" else "left"
        if w.isupper():
            return rep.upper()
        if w[0].isupper():
            return rep.capitalize()
        return rep

    return _LEFT_RIGHT_RE.sub(_swap, instruction)


# Synonym banks strictly preserving object identity, goal semantics, and left/right polarity!
_VERB_PICK_PLACE_TEMPLATES: Tuple[Tuple[str, str], ...] = (
    ("grasp", "set it down"),
    ("grab", "deposit it"),
    ("lift up", "position it"),
    ("retrieve", "rest it"),
    ("take hold of", "leave it"),
)

_VERB_PUT_TEMPLATES: Tuple[str, ...] = (
    "move",
    "relocate",
    "transfer",
    "set",
    "carry",
)

_VERB_OPEN_TEMPLATES: Tuple[str, ...] = ("pull open", "slide open", "unclose")
_VERB_CLOSE_TEMPLATES: Tuple[str, ...] = ("shut", "push shut", "close up")
_VERB_TURN_ON_TEMPLATES: Tuple[str, ...] = ("switch on", "activate", "power on")
_VERB_PUSH_TEMPLATES: Tuple[str, ...] = ("slide", "nudge", "shove")

_NOUN_SYNONYMS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("black bowl", ("dark bowl", "ebony bowl", "charcoal bowl")),
    ("wooden cabinet", ("wood cabinet", "timber cabinet", "wooden cupboard")),
    ("top drawer", ("upper drawer", "highest drawer")),
    ("middle drawer", ("center drawer", "central drawer")),
    ("bottom drawer", ("lowest drawer", "lower drawer")),
    ("cookie box", ("biscuit box", "box of cookies")),
    ("cream cheese", ("cream cheese block", "pack of cream cheese")),
    ("alphabet soup", ("alphabet soup can", "can of alphabet soup")),
    ("tomato sauce", ("tomato sauce can", "can of tomato sauce")),
    ("orange juice", ("orange juice carton", "carton of orange juice")),
    ("salad dressing", ("bottle of salad dressing", "dressing bottle")),
    ("bbq sauce", ("barbecue sauce bottle", "bbq sauce bottle")),
    ("chocolate pudding", ("chocolate pudding box", "box of chocolate pudding")),
    ("wine bottle", ("bottle of wine", "glass wine bottle")),
    ("wine rack", ("bottle rack", "wooden wine rack")),
    ("plate", ("ceramic plate", "serving dish")),
    ("ramekin", ("small ramekin dish", "white ramekin")),
    ("stove", ("cooktop", "stovetop")),
    ("basket", ("woven basket", "storage basket")),
    ("table center", ("middle of the table", "center of the tabletop")),
)

_PREP_SYNONYMS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("next to", ("beside", "adjacent to", "alongside", "close to")),
    ("between", ("in between", "situated between")),
    ("on top of", ("atop", "resting on")),
    ("in the", ("inside the", "within the")),
    ("on the", ("onto the", "atop the")),
)

_CLAUSE_PREFIXES: Tuple[str, ...] = (
    "Please ",
    "Your goal is to ",
    "Carefully ",
    "Complete the manipulation task: ",
    "Using the robot arm, ",
)


def paraphrase_instruction(raw_instruction: str, *, seed: int) -> str:
    """Deterministically paraphrase a raw LIBERO instruction BEFORE `mirror_instruction()`.

    Guarantees:
      - 100% deterministic under `seed`.
      - NEVER flips or deletes any `left` / `right` spatial tokens!
      - NEVER injects any privileged coordinates, object IDs, or `task_success` strings!
      - Always produces a genuinely altered phrasing (`paraphrased != raw_instruction`).
    """
    rng = random.Random(int(seed))
    text = raw_instruction.strip()
    orig_lr = [m.group(0).lower() for m in _LEFT_RIGHT_RE.finditer(text)]

    # 1. Clause-level action verb rewrites
    m_pp = re.match(r"^pick up (.+?) and place it (.+)$", text, flags=re.IGNORECASE)
    if m_pp:
        v1, v2 = rng.choice(_VERB_PICK_PLACE_TEMPLATES)
        text = f"{v1} {m_pp.group(1)} and {v2} {m_pp.group(2)}"
    elif re.match(r"^put ", text, flags=re.IGNORECASE):
        text = re.sub(r"^put\b", rng.choice(_VERB_PUT_TEMPLATES), text, count=1, flags=re.IGNORECASE)
    elif re.match(r"^open ", text, flags=re.IGNORECASE):
        text = re.sub(r"^open\b", rng.choice(_VERB_OPEN_TEMPLATES), text, count=1, flags=re.IGNORECASE)
    elif re.match(r"^close ", text, flags=re.IGNORECASE):
        text = re.sub(r"^close\b", rng.choice(_VERB_CLOSE_TEMPLATES), text, count=1, flags=re.IGNORECASE)
    elif re.match(r"^turn on ", text, flags=re.IGNORECASE):
        text = re.sub(r"^turn on\b", rng.choice(_VERB_TURN_ON_TEMPLATES), text, count=1, flags=re.IGNORECASE)
    elif re.match(r"^push ", text, flags=re.IGNORECASE):
        text = re.sub(r"^push\b", rng.choice(_VERB_PUSH_TEMPLATES), text, count=1, flags=re.IGNORECASE)

    # 2. Noun phrase synonyms (up to 2 deterministic replacements to keep grammar crisp)
    noun_candidates = [
        (src, alts) for src, alts in _NOUN_SYNONYMS if re.search(rf"\b{re.escape(src)}\b", text, re.IGNORECASE)
    ]
    rng.shuffle(noun_candidates)
    for src, alts in noun_candidates[:2]:
        rep = rng.choice(alts)
        text = re.sub(rf"\b{re.escape(src)}\b", rep, text, count=1, flags=re.IGNORECASE)

    # 3. Spatial preposition synonym (at most 1 replacement)
    prep_candidates = [
        (src, alts) for src, alts in _PREP_SYNONYMS if re.search(rf"\b{re.escape(src)}\b", text, re.IGNORECASE)
    ]
    if prep_candidates:
        src, alts = rng.choice(prep_candidates)
        text = re.sub(rf"\b{re.escape(src)}\b", rng.choice(alts), text, count=1, flags=re.IGNORECASE)

    # 4. Prefix wrapper ensuring guaranteed surface novelty
    prefix = rng.choice(_CLAUSE_PREFIXES)
    out = prefix + text
    if out.lower() == raw_instruction.strip().lower():
        out = "Carefully " + text + "."

    # Verify strict left/right preservation and zero oracle leakage!
    new_lr = [m.group(0).lower() for m in _LEFT_RIGHT_RE.finditer(out)]
    if new_lr != orig_lr:
        raise AssertionError(f"Paraphrase altered left/right polarity: {orig_lr} -> {new_lr} in {out!r}")
    if "task_success" in out.lower():
        raise AssertionError("Zero-oracle violation in paraphrase!")
    return out


# ---------------------------------------------------------------------------
# Axis 2: Deterministic Pure-RGB Visual Perturbations (`lighting`, `noise`, `jitter`)
# ---------------------------------------------------------------------------


def sample_rgb_perturbation_params(
    *,
    components: set[str],
    seed: int,
) -> Dict[str, Any]:
    """Sample deterministic per-episode RGB camera/lighting parameters (shared across turns of episode)."""
    rng = random.Random(int(seed))
    params: Dict[str, Any] = {"components": sorted(components)}

    if "rgb_lighting" in components:
        # Avoid degenerate near-1.0 no-op by sampling from two disjoint bands outside [0.92, 1.08]
        gain = rng.uniform(0.65, 0.88) if rng.random() < 0.5 else rng.uniform(1.12, 1.35)
        contrast = rng.uniform(0.75, 1.30)
        gamma = rng.uniform(0.80, 1.25)
        wb_r = rng.uniform(-18.0, 18.0)
        wb_g = rng.uniform(-10.0, 10.0)
        wb_b = rng.uniform(-18.0, 18.0)
        params["lighting"] = {
            "gain": round(gain, 4),
            "contrast": round(contrast, 4),
            "gamma": round(gamma, 4),
            "wb_rgb_shift": [round(wb_r, 3), round(wb_g, 3), round(wb_b, 3)],
        }

    if "rgb_sensor_noise" in components:
        params["sensor_noise"] = {
            "sigma": round(rng.uniform(5.0, 12.0), 4),
            "blur_alpha": round(rng.uniform(0.20, 0.45), 4),
        }

    if "rgb_camera_jitter" in components:
        # Per-camera deterministic shift & zoom (agentview and wrist can mount-shift independently!)
        params["camera_jitter"] = {}
        for cam in ("agentview", "wrist"):
            dx = rng.choice([-1, 1]) * rng.randint(4, 12)
            dy = rng.choice([-1, 1]) * rng.randint(4, 12)
            zoom = round(rng.uniform(1.02, 1.07), 4)
            params["camera_jitter"][cam] = {"dx_px": dx, "dy_px": dy, "zoom": zoom}

    return params


def perturb_rgb_frame_numpy(
    rgb_hwc: Any,
    *,
    cam_name: str,
    rgb_params: Dict[str, Any],
    frame_seed: int,
) -> Any:
    """Apply deterministic pure-RGB perturbations to an HxWx3 uint8 NumPy image (production fast path)."""
    import numpy as np
    from PIL import Image

    comps = set(rgb_params.get("components") or [])
    if not comps:
        return rgb_hwc

    arr = rgb_hwc.astype(np.float32)
    h, w, _ = arr.shape

    # 1. Camera mount / viewpoint micro-jitter (crop + zoom + bilinear resize back to HxW)
    if "rgb_camera_jitter" in comps:
        cj = (rgb_params.get("camera_jitter") or {}).get(cam_name) or {"dx_px": 0, "dy_px": 0, "zoom": 1.0}
        zoom = max(1.0, float(cj["zoom"]))
        crop_w = max(32, int(round(w / zoom)))
        crop_h = max(32, int(round(h / zoom)))
        cx = w / 2.0 + float(cj["dx_px"])
        cy = h / 2.0 + float(cj["dy_px"])
        x0 = max(0, min(w - crop_w, int(round(cx - crop_w / 2.0))))
        y0 = max(0, min(h - crop_h, int(round(cy - crop_h / 2.0))))
        cropped = arr[y0 : y0 + crop_h, x0 : x0 + crop_w, :]
        img_res = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).resize((w, h), resample=Image.BILINEAR)
        arr = np.asarray(img_res, dtype=np.float32)

    # 2. Photometric lighting / contrast / gamma / white-balance shift
    if "rgb_lighting" in comps:
        lt = rgb_params["lighting"]
        norm = np.clip(arr / 255.0, 0.0, 1.0)
        norm = np.power(norm, float(lt["gamma"]))
        arr = norm * 255.0
        mean_val = float(arr.mean())
        arr = (arr - mean_val) * float(lt["contrast"]) + mean_val
        arr = arr * float(lt["gain"])
        wb = np.asarray(lt["wb_rgb_shift"], dtype=np.float32).reshape(1, 1, 3)
        arr = arr + wb
        arr = np.clip(arr, 0.0, 255.0)

    # 3. Sensor noise (3x3 box defocus blend + deterministic Gaussian noise)
    if "rgb_sensor_noise" in comps:
        sn = rgb_params["sensor_noise"]
        alpha = float(sn["blur_alpha"])
        if alpha > 0.0:
            pad = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
            blur = (
                pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
                + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
                + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
            ) / 9.0
            arr = (1.0 - alpha) * arr + alpha * blur
        sigma = float(sn["sigma"])
        if sigma > 0.0:
            gen = np.random.Generator(np.random.PCG64(int(frame_seed)))
            noise = gen.normal(0.0, sigma, size=arr.shape).astype(np.float32)
            arr = arr + noise

    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def perturb_rgb_grid_pure_python(
    grid_hwc: List[List[List[int]]],
    *,
    cam_name: str,
    rgb_params: Dict[str, Any],
    frame_seed: int,
) -> List[List[List[int]]]:
    """Pure-stdlib RGB perturbation mirror for local pure-CPU `--self-test` when NumPy/PIL are absent."""
    comps = set(rgb_params.get("components") or [])
    h = len(grid_hwc)
    w = len(grid_hwc[0]) if h else 0
    out = [[[float(c) for c in px] for px in row] for row in grid_hwc]

    if "rgb_camera_jitter" in comps and h > 0 and w > 0:
        cj = (rgb_params.get("camera_jitter") or {}).get(cam_name) or {"dx_px": 0, "dy_px": 0, "zoom": 1.0}
        zoom = max(1.0, float(cj["zoom"]))
        crop_w = max(2, int(round(w / zoom)))
        crop_h = max(2, int(round(h / zoom)))
        x0 = max(0, min(w - crop_w, int(round(w / 2.0 + float(cj["dx_px"]) - crop_w / 2.0))))
        y0 = max(0, min(h - crop_h, int(round(h / 2.0 + float(cj["dy_px"]) - crop_h / 2.0))))
        resized = []
        for r in range(h):
            sy = y0 + min(crop_h - 1, int(r * crop_h / h))
            row_out = []
            for c_i in range(w):
                sx = x0 + min(crop_w - 1, int(c_i * crop_w / w))
                row_out.append(list(out[sy][sx]))
            resized.append(row_out)
        out = resized

    if "rgb_lighting" in comps and h > 0 and w > 0:
        lt = rgb_params["lighting"]
        gamma = float(lt["gamma"])
        contrast = float(lt["contrast"])
        gain = float(lt["gain"])
        wb = [float(x) for x in lt["wb_rgb_shift"]]
        tot = 0.0
        for r in range(h):
            for c_i in range(w):
                for ch in range(3):
                    v = ((max(0.0, min(255.0, out[r][c_i][ch])) / 255.0) ** gamma) * 255.0
                    out[r][c_i][ch] = v
                    tot += v
        mean_v = tot / float(h * w * 3)
        for r in range(h):
            for c_i in range(w):
                for ch in range(3):
                    v = ((out[r][c_i][ch] - mean_v) * contrast + mean_v) * gain + wb[ch]
                    out[r][c_i][ch] = max(0.0, min(255.0, v))

    if "rgb_sensor_noise" in comps and h > 0 and w > 0:
        sn = rgb_params["sensor_noise"]
        sigma = float(sn["sigma"])
        rng = random.Random(int(frame_seed))
        for r in range(h):
            for c_i in range(w):
                for ch in range(3):
                    out[r][c_i][ch] = max(0.0, min(255.0, out[r][c_i][ch] + rng.gauss(0.0, sigma)))

    return [[[max(0, min(255, int(round(c)))) for c in px] for px in row] for row in out]


# ---------------------------------------------------------------------------
# Axis 3 & 4: Physical Perturbation Validators (Pure Python — Testable on CPU!)
# ---------------------------------------------------------------------------


def validate_object_shift_candidate(
    *,
    orig_xy: Tuple[float, float],
    shift_xy: Tuple[float, float],
    other_obj_xys: Sequence[Tuple[float, float]],
    table_x_bounds: Tuple[float, float] = (-0.30, 0.25),
    table_y_bounds: Tuple[float, float] = (-0.30, 0.30),
    min_clearance_m: float = 0.06,
) -> Tuple[bool, str, float]:
    """Validate proposed `(dx, dy)` object displacement against table bounds & pairwise clearance."""
    nx = float(orig_xy[0]) + float(shift_xy[0])
    ny = float(orig_xy[1]) + float(shift_xy[1])
    if not (table_x_bounds[0] <= nx <= table_x_bounds[1]):
        return False, f"out_of_table_x_bounds:{nx:.3f}", 0.0
    if not (table_y_bounds[0] <= ny <= table_y_bounds[1]):
        return False, f"out_of_table_y_bounds:{ny:.3f}", 0.0
    min_dist = 999.0
    for ox, oy in other_obj_xys:
        d = math.hypot(nx - float(ox), ny - float(oy))
        min_dist = min(min_dist, d)
        if d < min_clearance_m:
            return False, f"clearance_violation:{d:.4f}<{min_clearance_m}", d
    return True, "ok", round(min_dist, 5)


def sample_clamped_joint_delta(
    qpos_arm: Sequence[float],
    jnt_ranges: Sequence[Tuple[float, float]],
    *,
    max_delta_rad: float = 0.12,
    limit_margin_rad: float = 0.15,
    seed: int = 0,
) -> List[float]:
    """Deterministically sample Panda 7-DoF starting joint perturbations strictly inside joint limits."""
    rng = random.Random(int(seed))
    new_q: List[float] = []
    for q, (lo, hi) in zip(qpos_arm, jnt_ranges):
        safe_lo = float(lo) + float(limit_margin_rad)
        safe_hi = float(hi) - float(limit_margin_rad)
        if safe_lo > safe_hi:
            new_q.append(float(q))
            continue
        dq = rng.uniform(-float(max_delta_rad), float(max_delta_rad))
        cand = max(safe_lo, min(safe_hi, float(q) + dq))
        new_q.append(cand)
    return new_q


# ---------------------------------------------------------------------------
# Worker Subclass (`--worker-mode`): Read-Only Import of `pear_libero_worker.py`
# ---------------------------------------------------------------------------


def _run_ood_worker_loop() -> int:
    """JSONL RPC worker extending `StatefulPearLiberoSession` with `open_perturbed` (ZERO edits to Priority 1 files!)."""
    import numpy as np
    from pear_libero_worker import (
        MotionController,
        OBSERVATION_KEY_BY_CAMERA,
        STABILIZATION_ACTION,
        StatefulPearLiberoSession,
        mirror_instruction,
    )

    class OodPearLiberoSession(StatefulPearLiberoSession):
        def __init__(self) -> None:
            super().__init__()
            self._active_rgb_params: Dict[str, Any] = {}
            self._active_rgb_base_seed: int = 0
            self._active_turn_counter: int = 0

        def _encode_frames(self, obs: dict[str, Any]) -> list[str]:
            from PIL import Image

            out: list[str] = []
            comps = set(self._active_rgb_params.get("components") or [])
            for cam in ("agentview", "wrist"):
                rgb = obs[OBSERVATION_KEY_BY_CAMERA[cam]][::-1, ::-1].copy()
                if comps:
                    f_seed = derive_seed(self._active_rgb_base_seed, cam, self._active_turn_counter)
                    rgb = perturb_rgb_frame_numpy(
                        rgb, cam_name=cam, rgb_params=self._active_rgb_params, frame_seed=f_seed
                    )
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="PNG")
                out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            return out

        def _infer_table_xy_bounds(self, free_joints: Sequence[Dict[str, Any]]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
            """Infer safe tabletop (x, y) workspace bounds dynamically from scene table geom + object envelope."""
            sim = self.scene.sim
            m = sim.model._model
            margin_m = 0.06
            for g_idx in range(int(m.ngeom)):
                gname = (sim.model.geom_id2name(g_idx) or "").lower()
                if "table_collision" in gname or gname == "table_top" or ("table" in gname and "leg" not in gname and "visual" not in gname):
                    gpos = sim.data.geom_xpos[g_idx]
                    gsize = m.geom_size[g_idx]
                    if float(gsize[0]) >= 0.25 and float(gsize[1]) >= 0.25:
                        xb = (float(gpos[0]) - float(gsize[0]) + margin_m, float(gpos[0]) + float(gsize[0]) - margin_m)
                        yb = (float(gpos[1]) - float(gsize[1]) + margin_m, float(gpos[1]) + float(gsize[1]) - margin_m)
                        if xb[0] < xb[1] and yb[0] < yb[1]:
                            return xb, yb
            # Fallback: union of standard workspace and existing freejoint XY envelope (+/- 8 cm)
            xs = [float(fj["orig_pos"][0]) for fj in free_joints]
            ys = [float(fj["orig_pos"][1]) for fj in free_joints]
            xb = (min(-0.30, min(xs) - 0.08), max(0.25, max(xs) + 0.08))
            yb = (min(-0.30, min(ys) - 0.08), max(0.30, max(ys) + 0.08))
            return xb, yb

        def _max_contact_penetration_m(self) -> float:
            sim = self.scene.sim
            max_pen = 0.0
            for i in range(int(sim.data.ncon)):
                d = float(sim.data.contact[i].dist)
                if d < 0.0:
                    max_pen = max(max_pen, -d)
            return max_pen

        def _apply_obj_position_perturbation(
            self,
            *,
            seed: int,
            min_shift_cm: float,
            max_shift_cm: float,
            min_clearance_m: float = 0.06,
            max_penetration_m: float = 0.005,
        ) -> Dict[str, Any]:
            import mujoco

            sim = self.scene.sim
            m = sim.model._model
            env = self.scene.env
            # Enumerate all movable freejoints (`mjJNT_FREE`)
            free_joints: List[Dict[str, Any]] = []
            for j_id in range(int(m.njnt)):
                if int(m.jnt_type[j_id]) != int(mujoco.mjtJoint.mjJNT_FREE):
                    continue
                qadr = int(m.jnt_qposadr[j_id])
                b_id = int(m.jnt_bodyid[j_id])
                bname = sim.model.body_id2name(b_id) or f"body_{b_id}"
                pos = [float(sim.data.qpos[qadr + k]) for k in range(3)]
                free_joints.append({"j_id": j_id, "qadr": qadr, "body_id": b_id, "body_name": bname, "orig_pos": pos})

            if not free_joints:
                return {"applied": False, "reason": "no_free_joints"}

            # Estimate tabletop z as minimum z across free tabletop objects; prefer tabletop movable objects
            min_z = min(fj["orig_pos"][2] for fj in free_joints)
            target_hint = str((self._target_info or {}).get("target_object") or "")
            # Prefer designated movable target if it rests near tabletop (<= min_z + 0.06 m), else any tabletop freejoint
            tabletop = [fj for fj in free_joints if fj["orig_pos"][2] <= min_z + 0.06]
            ordered_cands = sorted(
                tabletop or free_joints,
                key=lambda fj: (0 if (target_hint and target_hint in fj["body_name"]) else 1, fj["body_name"]),
            )
            chosen = ordered_cands[0]
            other_xys = [(fj["orig_pos"][0], fj["orig_pos"][1]) for fj in free_joints if fj["j_id"] != chosen["j_id"]]
            table_x_bounds, table_y_bounds = self._infer_table_xy_bounds(free_joints)

            # Save pre-perturbation state & env clocks for clean rejection-sampling rollback!
            saved_flat = sim.get_state().flatten().copy()
            saved_timestep = int(getattr(env, "timestep", 0))
            saved_cur_time = float(getattr(env, "cur_time", 0.0))
            base_pen = self._max_contact_penetration_m()
            orig_x, orig_y, orig_z = chosen["orig_pos"]
            qadr = chosen["qadr"]
            stab_act = np.asarray(STABILIZATION_ACTION, dtype=np.float64)

            for attempt in range(64):
                rng = random.Random(derive_seed(seed, "obj_pos_attempt", attempt))
                r_m = rng.uniform(float(min_shift_cm) / 100.0, float(max_shift_cm) / 100.0)
                theta = rng.uniform(0.0, 2.0 * math.pi)
                dx, dy = r_m * math.cos(theta), r_m * math.sin(theta)

                ok_geo, geo_reason, clr = validate_object_shift_candidate(
                    orig_xy=(orig_x, orig_y),
                    shift_xy=(dx, dy),
                    other_obj_xys=other_xys,
                    table_x_bounds=table_x_bounds,
                    table_y_bounds=table_y_bounds,
                    min_clearance_m=min_clearance_m,
                )
                if not ok_geo:
                    continue

                # Apply shift to qpos, zero velocities, settle 10 steps under `_no_render()`!
                sim.set_state_from_flattened(saved_flat)
                env.timestep = saved_timestep
                env.cur_time = saved_cur_time
                env.done = False
                sim.data.qpos[qadr] = orig_x + dx
                sim.data.qpos[qadr + 1] = orig_y + dy
                sim.data.qvel[:] = 0.0
                sim.forward()
                with self._no_render():
                    for _ in range(10):
                        self.scene.step(stab_act)

                new_z = float(sim.data.qpos[qadr + 2])
                pen = self._max_contact_penetration_m()
                pre_solved = bool(env._check_success())
                if abs(new_z - orig_z) > 0.03:
                    continue
                if pen > max(max_penetration_m, base_pen + 0.003):
                    continue
                if pre_solved:
                    continue

                # Valid physical perturbation! Restore episode clock so step budget is unaffected.
                env.timestep = saved_timestep
                env.cur_time = saved_cur_time
                env.done = False
                return {
                    "applied": True,
                    "attempt": attempt,
                    "body_name": chosen["body_name"],
                    "shift_cm": [round(dx * 100.0, 3), round(dy * 100.0, 3)],
                    "shift_norm_cm": round(math.hypot(dx, dy) * 100.0, 3),
                    "clearance_m": clr,
                    "z_delta_m": round(new_z - orig_z, 5),
                    "penetration_m": round(pen, 6),
                }

            # Fallback rollback cleanly if no safe shift found in 64 attempts
            sim.set_state_from_flattened(saved_flat)
            env.timestep = saved_timestep
            env.cur_time = saved_cur_time
            env.done = False
            sim.forward()
            return {"applied": False, "reason": "rejection_sampling_exhausted_64"}

        def _apply_robot_init_perturbation(
            self,
            *,
            seed: int,
            max_delta_rad: float = 0.12,
            max_penetration_m: float = 0.005,
        ) -> Dict[str, Any]:
            sim = self.scene.sim
            m = sim.model._model
            env = self.scene.env
            robot = env.robots[0]
            qpos_idxs = [int(q) for q in getattr(robot, "_ref_joint_pos_indexes", range(7))]
            # Map each robot arm qpos address directly to its exact MuJoCo joint index (never blind `range(7)`!)
            qadr_to_jnt = {int(m.jnt_qposadr[j]): j for j in range(int(m.njnt))}
            jnt_idxs = [qadr_to_jnt[q] for q in qpos_idxs]
            saved_flat = sim.get_state().flatten().copy()
            saved_timestep = int(getattr(env, "timestep", 0))
            saved_cur_time = float(getattr(env, "cur_time", 0.0))
            base_pen = self._max_contact_penetration_m()
            orig_q = [float(sim.data.qpos[i]) for i in qpos_idxs]
            jnt_ranges = [(float(m.jnt_range[j][0]), float(m.jnt_range[j][1])) for j in jnt_idxs]
            stab_act = np.asarray(STABILIZATION_ACTION, dtype=np.float64)

            for attempt in range(32):
                cand_q = sample_clamped_joint_delta(
                    orig_q,
                    jnt_ranges,
                    max_delta_rad=max_delta_rad,
                    limit_margin_rad=0.15,
                    seed=derive_seed(seed, "robot_init_attempt", attempt),
                )
                sim.set_state_from_flattened(saved_flat)
                env.timestep = saved_timestep
                env.cur_time = saved_cur_time
                env.done = False
                for idx_q, val_q in zip(qpos_idxs, cand_q):
                    sim.data.qpos[idx_q] = val_q
                sim.data.qvel[:] = 0.0
                sim.forward()
                # Reset OSC controller's cached initial joints & goal so arm HOLDS the perturbed start pose!
                ctrl = getattr(robot, "controller", None)
                if ctrl is not None:
                    if hasattr(ctrl, "update"):
                        ctrl.update(force=True)
                    if hasattr(ctrl, "update_initial_joints"):
                        ctrl.update_initial_joints(np.asarray(cand_q, dtype=np.float64))
                    if hasattr(ctrl, "reset_goal"):
                        ctrl.reset_goal()
                with self._no_render():
                    for _ in range(10):
                        self.scene.step(stab_act)
                pen = self._max_contact_penetration_m()
                if pen > max(max_penetration_m, base_pen + 0.003) or bool(env._check_success()):
                    continue
                env.timestep = saved_timestep
                env.cur_time = saved_cur_time
                env.done = False
                final_q = [float(sim.data.qpos[i]) for i in qpos_idxs]
                dq_norm = math.sqrt(sum((a - b) ** 2 for a, b in zip(final_q, orig_q)))
                return {
                    "applied": True,
                    "attempt": attempt,
                    "delta_q_l2_rad": round(dq_norm, 5),
                    "penetration_m": round(pen, 6),
                }

            sim.set_state_from_flattened(saved_flat)
            env.timestep = saved_timestep
            env.cur_time = saved_cur_time
            env.done = False
            sim.forward()
            ctrl = getattr(robot, "controller", None)
            if ctrl is not None and hasattr(ctrl, "reset_goal"):
                if hasattr(ctrl, "update"):
                    ctrl.update(force=True)
                if hasattr(ctrl, "update_initial_joints"):
                    ctrl.update_initial_joints(np.asarray(orig_q, dtype=np.float64))
                ctrl.reset_goal()
            return {"applied": False, "reason": "robot_init_rejection_exhausted_32"}

        def open_perturbed(
            self,
            *,
            suite: str,
            task_id: int,
            trial_id: int,
            axis: str,
            ood_seed: int,
            obj_shift_min_cm: float = 3.0,
            obj_shift_max_cm: float = 7.0,
            robot_init_max_rad: float = 0.12,
        ) -> Dict[str, Any]:
            t0 = time.monotonic()
            comps = expand_axis_components(axis)
            ep_seed = derive_seed(ood_seed, axis, suite, task_id, trial_id)
            self._active_rgb_params = {}
            self._active_rgb_base_seed = ep_seed
            self._active_turn_counter = 0

            # 1. Standard PEAR open first (clean baseline initialization & 10 stabilization steps)
            base_resp = self.open(suite, task_id, trial_id)
            audit: Dict[str, Any] = {"axis": axis, "components": sorted(comps), "ep_seed": ep_seed}

            # 2. Language paraphrase BEFORE mirror_instruction so left<->right matches 180-deg frames!
            if "lang_paraphrase" in comps:
                para_raw = paraphrase_instruction(self.raw_instruction, seed=derive_seed(ep_seed, "lang"))
                self.instruction = mirror_instruction(para_raw)
                audit["lang_paraphrase"] = {"applied": True, "raw_paraphrased": para_raw}

            # 3. Physical perturbations (`obj_position` / `robot_init`) + re-refresh observations
            phys_changed = False
            if "obj_position" in comps:
                audit["obj_position"] = self._apply_obj_position_perturbation(
                    seed=ep_seed, min_shift_cm=obj_shift_min_cm, max_shift_cm=obj_shift_max_cm
                )
                phys_changed = phys_changed or bool(audit["obj_position"].get("applied"))

            if "robot_init" in comps:
                audit["robot_init"] = self._apply_robot_init_perturbation(
                    seed=ep_seed, max_delta_rad=robot_init_max_rad
                )
                phys_changed = phys_changed or bool(audit["robot_init"].get("applied"))

            # 4. RGB visual perturbation profile (applied to init frame AND all subsequent episode frames!)
            rgb_comps = comps.intersection({"rgb_lighting", "rgb_sensor_noise", "rgb_camera_jitter"})
            if rgb_comps:
                self._active_rgb_params = sample_rgb_perturbation_params(
                    components=rgb_comps, seed=derive_seed(ep_seed, "rgb")
                )
                audit["rgb_params"] = self._active_rgb_params

            if phys_changed or rgb_comps:
                self.observation = self.scene.env._get_observations(force_update=True)
                state = MotionController.state(self.scene, self.observation)
                imgs = self._encode_frames(self.observation)
                self._last_outgoing_state = copy.deepcopy(state)
                self._last_outgoing_images_b64 = list(imgs)
            else:
                state = base_resp["state"]
                imgs = base_resp["images_b64"]

            return {
                "ok": True,
                "suite": self.suite,
                "task_id": self.task_id,
                "trial_id": self.trial_id,
                "task_name": self.task_name,
                "instruction": self.instruction,
                "state": state,
                "images_b64": imgs,
                "max_step_n": self.max_step_n,
                "sim_wall_sec": round(time.monotonic() - t0, 4),
                "perturbation_audit": audit,
            }

        def step_chunk(self, actions: list[dict[str, Any]], *, interrupt_on_gripper: bool = True, record_private_events: bool = False) -> dict[str, Any]:
            self._active_turn_counter += 1
            return super().step_chunk(actions, interrupt_on_gripper=interrupt_on_gripper, record_private_events=record_private_events)

    # Redirect simulator stdout noise to stderr, keep JSONL RPC strictly on real stdout
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    session = OodPearLiberoSession()
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "ping":
                    resp: Dict[str, Any] = {"ok": True}
                elif cmd == "open_perturbed":
                    resp = session.open_perturbed(
                        suite=str(req["suite"]),
                        task_id=int(req["task_id"]),
                        trial_id=int(req["trial_id"]),
                        axis=str(req.get("axis", "clean")),
                        ood_seed=int(req.get("ood_seed", 20261214)),
                        obj_shift_min_cm=float(req.get("obj_shift_min_cm", 3.0)),
                        obj_shift_max_cm=float(req.get("obj_shift_max_cm", 7.0)),
                        robot_init_max_rad=float(req.get("robot_init_max_rad", 0.12)),
                    )
                elif cmd == "step_chunk":
                    resp = session.step_chunk(
                        req["actions"], interrupt_on_gripper=bool(req.get("interrupt_on_gripper", True))
                    )
                elif cmd == "close":
                    session.close()
                    resp = {"ok": True}
                elif cmd == "quit":
                    session.close()
                    real_stdout.write(json.dumps({"ok": True}) + "\n")
                    real_stdout.flush()
                    break
                else:
                    resp = {"ok": False, "error": f"Unknown cmd: {cmd!r}"}
            except Exception as exc:
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            real_stdout.write(json.dumps(resp) + "\n")
            real_stdout.flush()
    finally:
        session.close()
    return 0


# ---------------------------------------------------------------------------
# Async Episode Runner & Telemetry Aggregator (Zero-Oracle + Paired McNemar)
# ---------------------------------------------------------------------------


class OodWorkerClient:
    """Persistent CPU-only OSMesa client spawning `run_libero_pro_ood.py --worker-mode`."""

    def __init__(self, python_exe: str, self_script: Path) -> None:
        self.python_exe = str(python_exe)
        self.self_script = Path(self_script)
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
        self.proc = subprocess.Popen(
            [self.python_exe, "-u", str(self.self_script), "--worker-mode"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        if not self.rpc({"cmd": "ping"}).get("ok"):
            raise RuntimeError("OodWorkerClient ping failed")

    def rpc(self, req: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()[-1500:] if self.proc.stderr else ""
            raise RuntimeError(f"OOD worker exited unexpectedly (rc={self.proc.poll()}): {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"OOD worker RPC error: {resp.get('error')}")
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


async def run_ood_episode(
    spec: Dict[str, Any],
    ep_dir: Path,
    *,
    base_url: str,
    model: str,
    simulator_python: str,
    self_script: Path,
    visual_window: int,
    fold_mode: str,
    fold_period: int,
    chunk_mode: str,
    chunk_k: int,
    interrupt_on_gripper: bool,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool,
    reasoning_effort: Optional[str],
    timeout: float,
    ood_seed: int,
    obj_shift_min_cm: float,
    obj_shift_max_cm: float,
    robot_init_max_rad: float,
) -> Dict[str, Any]:
    ep_dir.mkdir(parents=True, exist_ok=True)
    ep_id = ep_dir.name
    ep: Dict[str, Any] = {
        "episode_id": ep_id,
        "axis": spec["axis"],
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "trial_id": spec["trial_id"],
        "visual_window": visual_window,
        "fold_mode": fold_mode,
        "fold_period": fold_period,
        "chunk_mode": chunk_mode,
        "chunk_k": chunk_k,
        "max_tokens": max_tokens,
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
        "parse_errors": 0,
        "saw_ts_in_resp": 0,
        "perturbation_audit": {},
        "turns": [],
    }
    wall_start = time.monotonic()
    worker = OodWorkerClient(simulator_python, self_script)
    folder = VisualFoldTracker(visual_window=visual_window, fold_mode=fold_mode, fold_period=fold_period)

    try:
        await asyncio.to_thread(worker.start)
        open_resp = await asyncio.to_thread(
            worker.rpc,
            {
                "cmd": "open_perturbed",
                "suite": spec["suite"],
                "task_id": spec["task_id"],
                "trial_id": spec["trial_id"],
                "axis": spec["axis"],
                "ood_seed": ood_seed,
                "obj_shift_min_cm": obj_shift_min_cm,
                "obj_shift_max_cm": obj_shift_max_cm,
                "robot_init_max_rad": robot_init_max_rad,
            },
        )
        ep["task_name"] = open_resp.get("task_name", "")
        ep["instruction"] = open_resp["instruction"]
        ep["perturbation_audit"] = open_resp.get("perturbation_audit") or {}
        ep["sim_wall_sec"] = round(ep["sim_wall_sec"] + float(open_resp.get("sim_wall_sec", 0.0)), 4)

        sys_prompt, reminder = build_pear_prompts(
            open_resp["instruction"], chunk_mode=chunk_mode, chunk_k=chunk_k
        )
        # Hard zero-oracle guard on policy prompt
        if "task_success" in sys_prompt.lower() or "task_success" in reminder.lower():
            raise AssertionError("ZERO-ORACLE VIOLATION: task_success in policy prompt!")

        messages: List[Dict[str, Any]] = [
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

            req_msgs, imgs_sent, _ = folder.apply(messages)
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
            # Hard zero-oracle check on every LLM response!
            raw_joined = (llm_resp.get("content") or "") + (llm_resp.get("reasoning_content") or "")
            if "task_success" in raw_joined:
                ep["saw_ts_in_resp"] += 1
                raise AssertionError(f"ZERO-ORACLE VIOLATION: task_success appeared in LLM output on {ep_id} turn {turn}!")

            ep["decision_calls"] += 1
            ep["llm_thinking_sec"] = round(ep["llm_thinking_sec"] + float(llm_resp["llm_thinking_sec"]), 4)
            ep["prefill_ttft_sec"] = round(ep["prefill_ttft_sec"] + float(llm_resp["prefill_ttft_sec"]), 4)
            ep["decode_sec"] = round(ep["decode_sec"] + float(llm_resp["decode_sec"]), 4)
            ep["total_output_tokens"] += int(llm_resp["completion_tokens"])
            ep["total_prefill_tokens"] += int(llm_resp["prompt_tokens"])

            asst_msg: Dict[str, Any] = {"role": "assistant", "content": llm_resp["content"]}
            if llm_resp.get("reasoning_content"):
                asst_msg["reasoning_content"] = llm_resp["reasoning_content"]
            messages.append(asst_msg)

            try:
                actions = parse_pear_action_chunk(llm_resp["content"], max_k=max(1, chunk_k))
            except ValueError as exc:
                ep["parse_errors"] += 1
                ep["end_reason"] = "parse_error"
                ep["status"] = "completed"
                ep["turns"].append({"turn": turn, "parse_error": str(exc)})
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

            sub_list = step_resp.get("subaction_results") or []
            ep["turns"].append({
                "turn": turn,
                "chunk_requested": len(actions),
                "actions_executed": int(step_resp["actions_executed"]),
                "interrupted": bool(step_resp.get("interrupted")),
                "native_steps": int(step_resp["total_native_steps"]),
            })

            if bool(step_resp.get("done")):
                ep["task_success"] = bool(step_resp.get("success", False))
                ep["end_reason"] = "success" if ep["task_success"] else "step_limit"
                ep["status"] = "completed"
                break

            messages.append(
                _make_pear_obs_message(
                    step_resp["state"],
                    step_resp["images_b64"],
                    reminder=reminder,
                    turn_idx=turn + 1,
                    prev_chunk_summary=format_pear_chunk_compact(sub_list),
                )
            )
        else:
            ep["end_reason"] = "max_turns"
            ep["status"] = "completed"
    except Exception as exc:
        ep["status"] = "error"
        ep["end_reason"] = f"error:{type(exc).__name__}"
        ep["error_detail"] = str(exc)
    finally:
        await asyncio.to_thread(worker.close)

    ep = _finalize_episode_metrics(ep, wall_start)
    (ep_dir / "result.json").write_text(json.dumps(ep, indent=2), encoding="utf-8")
    return ep


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, float(2.0 * tail / (1 << n)))


def summarize_ood_results(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-axis SR, SR@180s/@300s/@600s, Succ Eff TTS, paired deltas vs `clean`, and `saw_ts_in_resp==0`."""
    saw_ts_total = sum(int(e.get("saw_ts_in_resp", 0)) for e in episodes)
    if saw_ts_total != 0:
        raise AssertionError(f"ZERO-ORACLE VIOLATION: saw_ts_in_resp={saw_ts_total} != 0!")

    by_axis: Dict[str, List[Dict[str, Any]]] = {}
    for ep in episodes:
        by_axis.setdefault(str(ep["axis"]), []).append(ep)

    def _agg_group(eps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(eps)
        if n == 0:
            return {"n": 0}
        succs = [e for e in eps if bool(e.get("task_success"))]
        sr_wall: Dict[str, float] = {}
        sr_eff: Dict[str, float] = {}
        for b in WALL_CLOCK_BUDGETS_OOD:
            lbl = "inf" if b is None else f"{int(b)}s"
            sr_wall[lbl] = round(
                sum(1 for e in succs if b is None or float(e.get("total_wall_sec", 1e9)) <= b) / n, 4
            )
            sr_eff[lbl] = round(
                sum(1 for e in succs if b is None or float(e.get("effective_robot_time_sec", 1e9)) <= b) / n, 4
            )
        succ_eff_vals = [float(e["effective_robot_time_sec"]) for e in succs]
        succ_wall_vals = [float(e["total_wall_sec"]) for e in succs]
        d_calls = sum(int(e.get("decision_calls", 0)) for e in eps)
        p_acts = sum(int(e.get("physical_actions_executed", 0)) for e in eps)
        p_errs = sum(int(e.get("parse_errors", 0)) for e in eps)
        return {
            "n": n,
            "successes": len(succs),
            "final_sr": round(len(succs) / n, 4),
            "sr_at_wall_clock": sr_wall,
            "sr_at_effective_time": sr_eff,
            "succ_eff_tts_mean_sec": round(statistics.mean(succ_eff_vals), 3) if succ_eff_vals else None,
            "succ_eff_tts_median_sec": round(statistics.median(succ_eff_vals), 3) if succ_eff_vals else None,
            "succ_wall_tts_mean_sec": round(statistics.mean(succ_wall_vals), 3) if succ_wall_vals else None,
            "mean_wall_sec": round(statistics.mean(float(e.get("total_wall_sec", 0.0)) for e in eps), 3),
            "mean_eff_sec": round(statistics.mean(float(e.get("effective_robot_time_sec", 0.0)) for e in eps), 3),
            "mean_wait_stall_ratio": round(statistics.mean(float(e.get("wait_stall_ratio", 0.0)) for e in eps), 4),
            "avg_chunk_size": round(p_acts / d_calls, 4) if d_calls else 0.0,
            "parse_error_rate": round(p_errs / d_calls, 4) if d_calls else 0.0,
            "interrupts_total": sum(int(e.get("interrupts_triggered", 0)) for e in eps),
            "saw_ts_in_resp": sum(int(e.get("saw_ts_in_resp", 0)) for e in eps),
        }

    axis_stats: Dict[str, Any] = {ax: _agg_group(eps) for ax, eps in sorted(by_axis.items())}

    # Paired comparison vs `clean` (matched by `(suite, task_id, trial_id)`)
    paired_vs_clean: Dict[str, Any] = {}
    if "clean" in by_axis:
        clean_map = {(e["suite"], int(e["task_id"]), int(e["trial_id"])): int(bool(e["task_success"])) for e in by_axis["clean"]}
        for ax, eps in sorted(by_axis.items()):
            if ax == "clean":
                continue
            both1 = ood_only = clean_only = both0 = 0
            for e in eps:
                k = (e["suite"], int(e["task_id"]), int(e["trial_id"]))
                if k not in clean_map:
                    continue
                yc = clean_map[k]
                yo = int(bool(e["task_success"]))
                if yo == 1 and yc == 1:
                    both1 += 1
                elif yo == 1 and yc == 0:
                    ood_only += 1
                elif yo == 0 and yc == 1:
                    clean_only += 1
                else:
                    both0 += 1
            npair = both1 + ood_only + clean_only + both0
            paired_vs_clean[ax] = {
                "n_paired": npair,
                "delta_sr_ood_minus_clean": round((ood_only - clean_only) / npair, 4) if npair else None,
                "both_1": both1,
                "ood_only": ood_only,
                "clean_only": clean_only,
                "both_0": both0,
                "mcnemar_exact_p": round(mcnemar_exact_two_sided(ood_only, clean_only), 8),
            }

    return {
        "schema": 1,
        "total_episodes": len(episodes),
        "saw_ts_in_resp": saw_ts_total,
        "by_axis": axis_stats,
        "paired_vs_clean": paired_vs_clean,
    }


def build_episode_specs(
    *,
    suites: Sequence[str],
    tasks: Sequence[int],
    trials: Sequence[int],
    axes: Sequence[str],
    exclude_ranges: Sequence[str],
) -> List[Dict[str, Any]]:
    excl = parse_exclusion_ranges(exclude_ranges)
    specs: List[Dict[str, Any]] = []
    for ax in axes:
        expand_axis_components(ax)  # validate axis
        for suite in suites:
            if suite not in SUITES:
                raise ValueError(f"Unknown suite {suite!r}")
            s_excl = excl.get(suite, set())
            for trial_id in trials:
                if int(trial_id) in s_excl:
                    raise ValueError(
                        f"DISJOINTNESS VIOLATION: ({suite}, trial={trial_id}) is in excluded split {sorted(s_excl)}!"
                    )
                for task_id in tasks:
                    specs.append({
                        "axis": ax,
                        "suite": suite,
                        "task_id": int(task_id),
                        "trial_id": int(trial_id),
                        "episode_id": f"{ax}__{suite}__t{int(task_id):02d}_tr{int(trial_id):02d}",
                    })
    return specs


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (Zero External Dependencies Required)
# ---------------------------------------------------------------------------


def _run_self_test() -> int:
    # 1. Disjointness enforcement (MUST reject trials in 0..31 by default, accept 48..49!)
    try:
        build_episode_specs(
            suites=["libero_spatial"], tasks=[0], trials=[5], axes=["clean"], exclude_ranges=DEFAULT_EXCLUDE_RANGES
        )
        raise AssertionError("Failed to reject excluded train trial 5!")
    except ValueError:
        pass
    specs_ok = build_episode_specs(
        suites=["libero_spatial", "libero_object", "libero_goal"],
        tasks=[0, 1],
        trials=[48, 49],
        axes=["clean", "lang_paraphrase", "rgb_visual", "obj_position", "robot_init", "compound_ood"],
        exclude_ranges=DEFAULT_EXCLUDE_RANGES,
    )
    assert len(specs_ok) == 3 * 2 * 2 * 6

    # 2. Language paraphrase determinism, novelty, left/right polarity preservation & zero-oracle check!
    # Verifier regression (#334): assert NO synonym/template string in any bank injects `left`/`right`!
    all_bank_strings: List[str] = (
        [s for pair in _VERB_PICK_PLACE_TEMPLATES for s in pair]
        + list(_VERB_PUT_TEMPLATES)
        + list(_VERB_OPEN_TEMPLATES)
        + list(_VERB_CLOSE_TEMPLATES)
        + list(_VERB_TURN_ON_TEMPLATES)
        + list(_VERB_PUSH_TEMPLATES)
        + [alt for _, alts in _NOUN_SYNONYMS for alt in alts]
        + [alt for _, alts in _PREP_SYNONYMS for alt in alts]
        + list(_CLAUSE_PREFIXES)
    )
    for bs in all_bank_strings:
        assert not _LEFT_RIGHT_RE.search(bs), f"Synonym bank entry contains forbidden left/right token: {bs!r}"

    test_instrs = [
        "pick up the black bowl between the plate and the ramekin and place it on the plate",
        "pick up the black bowl next to the ramekin and place it on the plate",
        "pick up the black bowl to the left of the wooden cabinet and place it on the right side of the plate",
        "put the cream cheese in the basket",
        "open the top drawer of the wooden cabinet",
        "turn on the stove",
        "push the plate to the front of the stove",
    ]
    for i, raw in enumerate(test_instrs):
        for seed_off in range(50):
            s = derive_seed(20261214, "lang_test", i, seed_off)
            p1 = paraphrase_instruction(raw, seed=s)
            if seed_off == 0:
                p2 = paraphrase_instruction(raw, seed=s)
                assert p1 == p2, "Language paraphrase is not deterministic!"
            assert p1.lower() != raw.lower(), f"Paraphrase did not alter instruction: {p1!r}"
            assert "task_success" not in p1.lower()
            # Check mirror_instruction swaps left<->right identically on raw & paraphrased!
            m_raw = [m.group(0).lower() for m in _LEFT_RIGHT_RE.finditer(mirror_instruction_local(raw))]
            m_par = [m.group(0).lower() for m in _LEFT_RIGHT_RE.finditer(mirror_instruction_local(p1))]
            assert m_raw == m_par, f"Left/right mirror mismatch: {m_raw} vs {m_par}"

    # 3. Pure-RGB visual perturbation determinism, valid [0,255] bounds, and non-trivial pixel delta
    grid = [[[(r * 13 + c * 7) % 256, (r * 5 + c * 11) % 256, (r * 17 + c * 3) % 256] for c in range(16)] for r in range(16)]
    for ax in ("rgb_lighting", "rgb_sensor_noise", "rgb_camera_jitter", "rgb_visual"):
        comps = expand_axis_components(ax)
        rp1 = sample_rgb_perturbation_params(components=comps, seed=derive_seed(20261214, ax))
        rp2 = sample_rgb_perturbation_params(components=comps, seed=derive_seed(20261214, ax))
        assert rp1 == rp2, f"RGB params not deterministic for {ax}"
        out1 = perturb_rgb_grid_pure_python(grid, cam_name="agentview", rgb_params=rp1, frame_seed=12345)
        out2 = perturb_rgb_grid_pure_python(grid, cam_name="agentview", rgb_params=rp1, frame_seed=12345)
        assert out1 == out2, f"RGB perturbation output not deterministic for {ax}"
        l1 = sum(abs(out1[r][c][ch] - grid[r][c][ch]) for r in range(16) for c in range(16) for ch in range(3))
        assert l1 > 0, f"RGB perturbation {ax} produced zero pixel change!"
        for r in range(16):
            for c in range(16):
                for ch in range(3):
                    assert 0 <= out1[r][c][ch] <= 255

    # 4. Physical object-position shift bounds & clearance validator
    ok_s, rsn_s, clr_s = validate_object_shift_candidate(
        orig_xy=(0.0, 0.0), shift_xy=(0.04, 0.03), other_obj_xys=[(0.20, 0.20)], min_clearance_m=0.06
    )
    assert ok_s and rsn_s == "ok" and clr_s > 0.06
    bad_bnd, _, _ = validate_object_shift_candidate(
        orig_xy=(0.24, 0.0), shift_xy=(0.05, 0.0), other_obj_xys=[], min_clearance_m=0.06
    )
    assert not bad_bnd, "Out-of-table-bounds object shift was not rejected!"
    bad_clr, _, _ = validate_object_shift_candidate(
        orig_xy=(0.0, 0.0), shift_xy=(0.04, 0.0), other_obj_xys=[(0.06, 0.0)], min_clearance_m=0.06
    )
    assert not bad_clr, "Clearance-violating object shift was not rejected!"

    # 5. Physical robot-init joint-angle clamp & determinism check
    q0 = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.78]
    j_rngs = [(-2.8, 2.8), (-1.7, 1.7), (-2.8, 2.8), (-3.0, -0.1), (-2.8, 2.8), (0.0, 3.7), (-2.8, 2.8)]
    q_a = sample_clamped_joint_delta(q0, j_rngs, max_delta_rad=0.12, limit_margin_rad=0.15, seed=999)
    q_b = sample_clamped_joint_delta(q0, j_rngs, max_delta_rad=0.12, limit_margin_rad=0.15, seed=999)
    assert q_a == q_b and q_a != q0
    for val, (lo, hi) in zip(q_a, j_rngs):
        assert (lo + 0.15 - 1e-9) <= val <= (hi - 0.15 + 1e-9), f"Joint {val} breached safety margin!"

    # 6. Summary aggregation, SR@180s/@300s, paired McNemar vs clean & zero-oracle assertion!
    synth_eps = [
        {"axis": "clean", "suite": "libero_spatial", "task_id": 0, "trial_id": 48, "task_success": True, "total_wall_sec": 120.0, "effective_robot_time_sec": 115.0, "wait_stall_ratio": 0.9, "decision_calls": 4, "physical_actions_executed": 10, "parse_errors": 0, "interrupts_triggered": 1, "saw_ts_in_resp": 0},
        {"axis": "clean", "suite": "libero_spatial", "task_id": 1, "trial_id": 48, "task_success": True, "total_wall_sec": 250.0, "effective_robot_time_sec": 240.0, "wait_stall_ratio": 0.9, "decision_calls": 6, "physical_actions_executed": 12, "parse_errors": 0, "interrupts_triggered": 2, "saw_ts_in_resp": 0},
        {"axis": "obj_position", "suite": "libero_spatial", "task_id": 0, "trial_id": 48, "task_success": True, "total_wall_sec": 170.0, "effective_robot_time_sec": 160.0, "wait_stall_ratio": 0.9, "decision_calls": 5, "physical_actions_executed": 11, "parse_errors": 0, "interrupts_triggered": 2, "saw_ts_in_resp": 0},
        {"axis": "obj_position", "suite": "libero_spatial", "task_id": 1, "trial_id": 48, "task_success": False, "total_wall_sec": 310.0, "effective_robot_time_sec": 300.0, "wait_stall_ratio": 0.9, "decision_calls": 8, "physical_actions_executed": 16, "parse_errors": 0, "interrupts_triggered": 3, "saw_ts_in_resp": 0},
    ]
    summ = summarize_ood_results(synth_eps)
    assert summ["saw_ts_in_resp"] == 0
    assert summ["by_axis"]["clean"]["final_sr"] == 1.0
    assert summ["by_axis"]["clean"]["sr_at_wall_clock"]["180s"] == 0.5
    assert summ["by_axis"]["clean"]["sr_at_wall_clock"]["300s"] == 1.0
    assert summ["paired_vs_clean"]["obj_position"]["delta_sr_ood_minus_clean"] == -0.5
    assert summ["paired_vs_clean"]["obj_position"]["clean_only"] == 1

    # Verify zero-oracle summary gate catches any leaked saw_ts_in_resp > 0!
    bad_eps = copy.deepcopy(synth_eps)
    bad_eps[0]["saw_ts_in_resp"] = 1
    try:
        summarize_ood_results(bad_eps)
        raise AssertionError("Zero-oracle summary gate failed to catch saw_ts_in_resp=1!")
    except AssertionError as exc:
        if "ZERO-ORACLE" not in str(exc):
            raise

    print(
        "RUN_LIBERO_PRO_OOD_SELF_TEST_OK: Disjoint split guard, deterministic left/right-safe language paraphrases, "
        "pure-RGB lighting/noise/jitter perturbations, MuJoCo object-shift bounds & clearance validator, "
        "Panda joint-limit clamp, paired McNemar vs clean, SR@180s/@300s telemetry, and zero-oracle gate verified."
    )
    return 0


def _run_worker_ood_smoke_test() -> int:
    """Live CPU-only MuJoCo/LIBERO verification of all OOD perturbation axes under `libero-python`."""
    client = OodWorkerClient(sys.executable, Path(__file__).resolve())
    client.start()
    summary: List[Dict[str, Any]] = []
    try:
        # Compare clean vs perturbed on held-out trial 48 across Spatial/Object/Goal
        for suite, ax in (
            ("libero_spatial", "lang_paraphrase"),
            ("libero_spatial", "rgb_visual"),
            ("libero_spatial", "obj_position"),
            ("libero_object", "obj_position"),
            ("libero_goal", "robot_init"),
            ("libero_object", "compound_ood"),
        ):
            r_clean = client.rpc({"cmd": "open_perturbed", "suite": suite, "task_id": 0, "trial_id": 48, "axis": "clean", "ood_seed": 20261214})
            r_ood1 = client.rpc({"cmd": "open_perturbed", "suite": suite, "task_id": 0, "trial_id": 48, "axis": ax, "ood_seed": 20261214})
            r_ood2 = client.rpc({"cmd": "open_perturbed", "suite": suite, "task_id": 0, "trial_id": 48, "axis": ax, "ood_seed": 20261214})
            assert r_ood1["instruction"] == r_ood2["instruction"], f"Instruction non-deterministic on {suite}/{ax}"
            assert r_ood1["images_b64"] == r_ood2["images_b64"], f"RGB frames non-deterministic on {suite}/{ax}"
            assert r_ood1["state"] == r_ood2["state"], f"State non-deterministic on {suite}/{ax}"
            if ax in ("lang_paraphrase", "compound_ood"):
                assert r_ood1["instruction"] != r_clean["instruction"]
            if ax in ("rgb_visual", "obj_position", "robot_init", "compound_ood"):
                assert r_ood1["images_b64"] != r_clean["images_b64"], f"Perturbation {ax} produced identical PNGs!"
            if ax == "robot_init":
                assert r_ood1["state"]["arm"] != r_clean["state"]["arm"], "robot_init did not change arm pose!"
            audit = r_ood1.get("perturbation_audit") or {}
            if ax in ("obj_position", "compound_ood"):
                assert (audit.get("obj_position") or {}).get("applied") is True, f"obj_position failed to apply: {audit}"
            if ax == "robot_init":
                assert (audit.get("robot_init") or {}).get("applied") is True, f"robot_init failed to apply: {audit}"
            summary.append({"suite": suite, "axis": ax, "audit": audit})
    finally:
        client.close()
    print(f"LIBERO_PRO_OOD_WORKER_SMOKE_OK: {json.dumps(summary)}")
    return 0


# ---------------------------------------------------------------------------
# Async Main Runner & CLI
# ---------------------------------------------------------------------------


async def _run_eval_async(args: argparse.Namespace) -> int:
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    tasks = parse_int_spec(args.tasks)
    trials = parse_int_spec(args.trials)
    axes = [a.strip() for a in args.axes.split(",") if a.strip()]
    excl = [e.strip() for e in args.exclude_ranges.split(";") if e.strip()] if args.exclude_ranges else list(DEFAULT_EXCLUDE_RANGES)
    base_urls = [u.strip() for u in args.base_urls.split(",") if u.strip()]

    specs = build_episode_specs(suites=suites, tasks=tasks, trials=trials, axes=axes, exclude_ranges=excl)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    results: List[Dict[str, Any]] = []

    async def _one(idx: int, spec: Dict[str, Any]) -> Dict[str, Any]:
        ep_dir = out_dir / spec["episode_id"]
        res_file = ep_dir / "result.json"
        if args.resume and res_file.exists():
            prev = json.loads(res_file.read_text(encoding="utf-8"))
            if prev.get("status") == "completed":
                return prev
        async with sem:
            return await run_ood_episode(
                spec,
                ep_dir,
                base_url=base_urls[idx % len(base_urls)],
                model=args.model,
                simulator_python=args.simulator_python,
                self_script=Path(__file__).resolve(),
                visual_window=args.visual_window,
                fold_mode=args.fold_mode,
                fold_period=args.fold_period,
                chunk_mode=args.chunk_mode,
                chunk_k=args.chunk_k,
                interrupt_on_gripper=not args.no_interrupt_on_gripper,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                enable_thinking=not args.disable_thinking,
                reasoning_effort=args.reasoning_effort,
                timeout=args.timeout,
                ood_seed=args.ood_seed,
                obj_shift_min_cm=args.obj_shift_min_cm,
                obj_shift_max_cm=args.obj_shift_max_cm,
                robot_init_max_rad=args.robot_init_max_rad,
            )

    coros = [_one(i, sp) for i, sp in enumerate(specs)]
    results = list(await asyncio.gather(*coros))
    summary = summarize_ood_results(results)
    (out_dir / "ood_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    # Compact markdown table
    md = ["# LIBERO-Pro / LIBERO-Plus OOD Perturbation Evaluation Summary", "", f"- **Total Episodes:** {summary['total_episodes']} (`saw_ts_in_resp={summary['saw_ts_in_resp']}`)", "", "| Axis | N | Final SR | SR@180s (wall) | SR@300s (wall) | Succ Eff TTS (mean s) | ΔSR vs Clean | McNemar p |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ax, st in summary["by_axis"].items():
        pv = summary["paired_vs_clean"].get(ax) or {}
        d_s = f"{pv['delta_sr_ood_minus_clean']:+.4f}" if pv.get("delta_sr_ood_minus_clean") is not None else "—"
        p_s = f"{pv['mcnemar_exact_p']:.4g}" if pv.get("mcnemar_exact_p") is not None else "—"
        tts_s = f"{st['succ_eff_tts_mean_sec']:.1f}" if st.get("succ_eff_tts_mean_sec") is not None else "—"
        md.append(
            f"| `{ax}` | {st['n']} | {st['final_sr']:.4f} | {st['sr_at_wall_clock']['180s']:.4f} | "
            f"{st['sr_at_wall_clock']['300s']:.4f} | {tts_s} | {d_s} | {p_s} |"
        )
    (out_dir / "ood_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU verification suite (zero GPU/LIBERO deps)")
    ap.add_argument("--test-worker-ood", action="store_true", help="Run live CPU-only MuJoCo/LIBERO OOD perturbation smoke test under libero-python")
    ap.add_argument("--worker-mode", action="store_true", help="Internal JSONL RPC worker extending pear_libero_worker")
    ap.add_argument("--base-urls", type=str, default="http://127.0.0.1:18200")
    ap.add_argument("--model", type=str, default="Qwen3.8-27B-PEAR")
    ap.add_argument("--simulator-python", type=str, default=str(Path.home() / "data/neso-verify/bin/libero-python"))
    ap.add_argument("--output-dir", type=str, default="results/libero_pro_ood/v1")
    ap.add_argument("--suites", type=str, default="libero_spatial,libero_object,libero_goal")
    ap.add_argument("--tasks", type=str, default="0-9")
    ap.add_argument("--trials", type=str, default="48,49")
    ap.add_argument("--axes", type=str, default="clean,lang_paraphrase,rgb_visual,obj_position,robot_init,compound_ood")
    ap.add_argument("--exclude-ranges", type=str, default=";".join(DEFAULT_EXCLUDE_RANGES))
    ap.add_argument("--ood-seed", type=int, default=20261214)
    ap.add_argument("--obj-shift-min-cm", type=float, default=3.0)
    ap.add_argument("--obj-shift-max-cm", type=float, default=7.0)
    ap.add_argument("--robot-init-max-rad", type=float, default=0.12)
    ap.add_argument("--visual-window", type=int, default=2)
    ap.add_argument("--fold-mode", type=str, default="periodic", choices=["sliding", "periodic"])
    ap.add_argument("--fold-period", type=int, default=4)
    ap.add_argument("--chunk-mode", type=str, default="fixed", choices=["fixed", "adaptive"])
    ap.add_argument("--chunk-k", type=int, default=1)
    ap.add_argument("--no-interrupt-on-gripper", action="store_true")
    ap.add_argument("--max-turns", type=int, default=35)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--reasoning-effort", type=str, default="xhigh")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--resume", action="store_true")

    args = ap.parse_args()
    if args.self_test:
        return _run_self_test()
    if args.test_worker_ood:
        return _run_worker_ood_smoke_test()
    if args.worker_mode:
        return _run_ood_worker_loop()
    return asyncio.run(_run_eval_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
