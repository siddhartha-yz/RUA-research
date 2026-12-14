#!/usr/bin/env python3
"""Persistent CPU-only LIBERO Worker with PEAR's verbatim MotionController & LiberoEnv.

Runs under `LIBERO_PY_EXECUTABLE` (e.g. `~/data/neso-verify/bin/libero-python`)
with `MUJOCO_GL=osmesa`, `PYOPENGL_PLATFORM=osmesa` (CPU-only OSMesa; never sets empty `CUDA_VISIBLE_DEVICES=""` which breaks robosuite's `egl_context.py`).

Protocol: line-delimited JSON RPC over stdin/stdout (all simulator/MuJoCo logs redirected to stderr).
  - {"cmd": "ping"} -> {"ok": true}
  - {"cmd": "open", "suite": "libero_spatial", "task_id": 0, "trial_id": 0}
  - {"cmd": "step_chunk", "actions": [...], "interrupt_on_gripper": true}
  - {"cmd": "get_snapshot", "snapshot_dir": "..."} -> {"ok": true, "snapshot_id": "...", "schema": 1, "total_native_steps": n}
  - {"cmd": "restore_snapshot", "snapshot_id": "...", "snapshot_dir": "..."} -> {"ok": true, "state": ..., "images_b64": [...], "total_native_steps": n}
  - {"cmd": "close"} -> {"ok": true}
  - {"cmd": "quit"} -> {"ok": true}

Physics & Prompt Fidelity (verbatim from mit-han-lab/pear `pear/envs/libero/{env,controller}.py`):
  - FRAME_SIZE = 512, CAMERAS = ("agentview", "wrist"), 180-deg frame rotation ([::-1, ::-1])
  - SEED = 7, STABILIZATION_STEP_N = 10, STABILIZATION_ACTION = [0, 0, 0, 0, 0, 0, -1]
  - MAX_STEP_N_BY_SUITE = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
  - LIBERO control rate = 20 Hz (exact sim_physical_motion_sec = native_steps / 20.0)
  - Instruction left <-> right mirroring for 180-deg rotated frames
  - Exact closed-loop OSC PD + inertia-decoupled MotionController (cm & radians)
  - Keeps OffScreenRenderEnv open in-process per episode (identical physics, ~10x less sim wall overhead
    than stateless replay; renders cameras ONCE at chunk boundary unless episode already ended).
"""

from __future__ import annotations

import argparse
import base64
import copy
import functools
import hashlib
import io
import json
import math
import os
import pickle
import random
import re
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import numpy as np

# ---------------------------------------------------------------------------
# Verbatim PEAR MotionController (cm & radians, closed-loop OSC PD + decouple)
# ---------------------------------------------------------------------------


class MotionController:
    """Moves LIBERO's Panda as one PEAR protocol action says (arm deltas in cm/rad, gripper width sign)."""

    SCHEMA: dict[str, tuple[str, ...]] = {
        "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "gripper": ("width",),
    }
    DECIMAL_N_BY_QUANTITY = {"x": 1, "y": 1, "z": 1, "roll": 2, "pitch": 2, "yaw": 2, "width": 1}
    POS_DELTA_M = 0.05
    ROT_DELTA_RAD = 0.5
    GRIP_RATE = 0.25
    GRIP_SPAN_CM = 8.0
    LEAD_S = 0.04
    SPAN_M = 0.015
    SPAN_RAD = 0.15
    DECOUPLE_DAMPING = 0.1
    DECOUPLE_MAX = 0.5
    DECOUPLE_JOINT_MARGIN_RAD = 0.2
    DECOUPLE_ROT_ERR_RAD = 0.1
    POS_TOL_M = 0.003
    ROT_TOL_RAD = 0.02
    REST_MPS = 0.03
    REST_RADPS = 0.15
    GRIP_STILL_M = 0.0005
    GRIP_TOL_CM = 0.5
    PROGRESS_M = 0.001
    PROGRESS_RAD = 0.005
    BLOCKED_STEP_N = 2
    STALL_STEP_N = 6
    MAX_ACTION_STEP_N = 100
    GIMBAL_LOCK_TOL = 1e-9

    def __init__(self, scene: Any, observation: dict[str, np.ndarray], action: dict[str, Any]) -> None:
        import robosuite.utils.transform_utils as T

        self.scene = scene
        self.gripper = scene.robots[0].gripper

        targets = self._measured_quantities(scene, observation)
        for quantity, change in action["arm"].items():
            targets[quantity] += float(change)

        base_pos, base_rot = self._base(scene)
        self.pos_target = base_pos + base_rot @ (np.array([targets["x"], targets["y"], targets["z"]]) / 100.0)
        self.quat_target = T.mat2quat(
            base_rot @ self._rpy_to_matrix([targets["roll"], targets["pitch"], targets["yaw"]])
        )

        width_change = float(action["gripper"]["width"])
        self.opening_target = float(np.sign(width_change)) if width_change != 0.0 else None
        self.width_target = (
            None if self.opening_target is None else self.GRIP_SPAN_CM * (self.opening_target + 1.0) / 2.0
        )

        self.observation = observation
        self.pos, self.quat, self.gap = self._tool(observation)
        self.vel, self.ang_vel = self._velocity()
        self.least_pos_err = self.least_rot_err = math.inf
        self.stall_step_n = self.slow_stall_step_n = 0
        self.is_stopping = False

    def move(
        self,
        budget: int,
        *,
        tick_hook: Callable[[np.ndarray], None] | None = None,
    ) -> tuple[dict[str, np.ndarray], list[list[float]], list[float], bool, str]:
        actions: list[list[float]] = []
        rewards: list[float] = []

        for _ in range(min(self.MAX_ACTION_STEP_N, budget)):
            native_action = np.concatenate([self._arm_offsets(), [self._grip_direction()]])
            self.observation, reward, done, _ = self.scene.step(native_action)
            actions.append(native_action.tolist())
            rewards.append(float(reward))
            if tick_hook is not None:
                tick_hook(native_action)
            if done:
                return self.observation, actions, rewards, True, "done"
            outcome = self._step_outcome()
            if outcome is not None:
                return self.observation, actions, rewards, False, outcome

        done = len(actions) >= budget
        return self.observation, actions, rewards, done, "budget" if done else "timeout"

    @classmethod
    def state(cls, scene: Any, observation: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
        values = cls._measured_quantities(scene, observation)
        return {
            part: {
                quantity: round(float(values[quantity]), cls.DECIMAL_N_BY_QUANTITY[quantity]) + 0.0
                for quantity in quantities
            }
            for part, quantities in cls.SCHEMA.items()
        }

    def _arm_offsets(self) -> np.ndarray:
        rot_err = self._rotation(self.quat_target, self.quat)
        twist = np.concatenate([self.vel, self.ang_vel])
        span = np.array([self.SPAN_M] * 3 + [self.SPAN_RAD] * 3)
        offsets = np.clip(
            (np.concatenate([self.pos_target - self.pos, rot_err]) - self.LEAD_S * twist) / span, -1.0, 1.0
        )
        if np.linalg.norm(rot_err) > self.DECOUPLE_ROT_ERR_RAD or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD:
            return offsets
        return self._decouple(offsets, twist)

    def _joint_margin(self) -> float:
        robot = self.scene.robots[0]
        sim = self.scene.sim
        joint_positions = sim.data.qpos[robot._ref_joint_pos_indexes]
        lower_limits, upper_limits = sim.model.jnt_range[robot._ref_joint_indexes].T
        return float(np.min(np.minimum(joint_positions - lower_limits, upper_limits - joint_positions)))

    def _decouple(self, offsets: np.ndarray, twist: np.ndarray) -> np.ndarray:
        from robosuite.utils.control_utils import opspace_matrices

        ctrl = self.scene.robots[0].controller
        if not getattr(ctrl, "uncoupling", False):
            return offsets

        lambda_full, lambda_pos, lambda_ori, _ = opspace_matrices(ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori)
        block_inertia = np.zeros((6, 6))
        block_inertia[:3, :3], block_inertia[3:, 3:] = lambda_pos, lambda_ori
        scale = np.array([self.POS_DELTA_M] * 3 + [self.ROT_DELTA_RAD] * 3)
        coupling = np.linalg.solve(lambda_full, block_inertia) * (scale[None, :] / scale[:, None])

        coupling_inverse = np.linalg.solve(coupling.T @ coupling + self.DECOUPLE_DAMPING**2 * np.eye(6), coupling.T)
        decoupled_offsets = coupling_inverse @ offsets + float(ctrl.kd[0] / ctrl.kp[0]) * (
            np.eye(6) - coupling_inverse
        ) @ (twist / scale)
        correction = np.clip(decoupled_offsets - offsets, -self.DECOUPLE_MAX, self.DECOUPLE_MAX)
        return np.clip(offsets + correction, -1.0, 1.0)

    def _grip_direction(self) -> float:
        if self.opening_target is None:
            return 0.0
        opening = self._opening()
        if opening > self.opening_target + self.GRIP_RATE / 2:
            return 1.0
        if opening < self.opening_target - self.GRIP_RATE / 2:
            return -1.0
        return 0.0

    def _step_outcome(self) -> str | None:
        previous_gap = self.gap
        self.pos, self.quat, self.gap = self._tool(self.observation)
        self.vel, self.ang_vel = self._velocity()

        pos_err = float(np.linalg.norm(self.pos_target - self.pos))
        rot_err = float(np.linalg.norm(self._rotation(self.quat_target, self.quat)))
        is_slow = np.linalg.norm(self.vel) < self.REST_MPS and np.linalg.norm(self.ang_vel) < self.REST_RADPS

        fingers_done = (
            self.width_target is None
            or abs(self.gap - previous_gap) < self.GRIP_STILL_M
            or abs(self.gap * 100.0 - self.width_target) < self.GRIP_TOL_CM
        )
        opening_reached = self.opening_target is None or abs(self._opening() - self.opening_target) < self.GRIP_RATE / 2
        is_at_rest = is_slow and fingers_done and opening_reached
        arm_reached = pos_err < self.POS_TOL_M and rot_err < self.ROT_TOL_RAD

        if is_at_rest and (arm_reached or self.is_stopping):
            return "stopped" if self.is_stopping else "reached"
        if self.is_stopping:
            return None

        if (
            arm_reached
            or pos_err < self.least_pos_err - self.PROGRESS_M
            or rot_err < self.least_rot_err - self.PROGRESS_RAD
        ):
            self.least_pos_err = min(self.least_pos_err, pos_err)
            self.least_rot_err = min(self.least_rot_err, rot_err)
            self.stall_step_n = self.slow_stall_step_n = 0
        else:
            self.stall_step_n += 1
            self.slow_stall_step_n = self.slow_stall_step_n + 1 if is_slow else 0

        if not arm_reached and (
            self.slow_stall_step_n >= self.BLOCKED_STEP_N or self.stall_step_n >= self.STALL_STEP_N
        ):
            self.is_stopping = True
            self.pos_target, self.quat_target = self.pos.copy(), self.quat.copy()
            if is_at_rest:
                return "stopped"

        return None

    @classmethod
    def _measured_quantities(cls, scene: Any, observation: dict[str, np.ndarray]) -> dict[str, float]:
        import robosuite.utils.transform_utils as T

        base_pos, base_rot = cls._base(scene)
        tool_pos, tool_quat, gap = cls._tool(observation)
        pos = base_rot.T @ (tool_pos - base_pos) * 100.0
        rpy = cls._matrix_to_rpy(base_rot.T @ T.quat2mat(tool_quat))
        values = dict(zip(cls.SCHEMA["arm"], [*pos, *rpy]))
        values["width"] = gap * 100.0
        return values

    @staticmethod
    def _base(scene: Any) -> tuple[np.ndarray, np.ndarray]:
        sim = scene.sim
        body = sim.model.body_name2id("robot0_base")
        return sim.data.body_xpos[body].copy(), sim.data.body_xmat[body].reshape(3, 3).copy()

    def _velocity(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self.scene.sim
        site = self.scene.robots[0].controller.eef_name
        vel = np.array(sim.data.get_site_xvelp(site), dtype=np.float64)
        ang_vel = np.array(sim.data.get_site_xvelr(site), dtype=np.float64)
        return vel, ang_vel

    def _opening(self) -> float:
        return float(self.gripper.current_action[0])

    @staticmethod
    def _tool(observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        return (
            np.array(observation["robot0_eef_pos"], dtype=np.float64),
            np.array(observation["robot0_eef_quat"], dtype=np.float64),
            float(observation["robot0_gripper_qpos"][0] - observation["robot0_gripper_qpos"][1]),
        )

    @staticmethod
    def _rotation(quat_to: np.ndarray, quat_from: np.ndarray) -> np.ndarray:
        import robosuite.utils.transform_utils as T

        quat = T.quat_multiply(quat_to, T.quat_inverse(quat_from))
        if quat[3] < 0.0:
            quat = -quat
        return T.quat2axisangle(quat)

    @staticmethod
    def _rpy_to_matrix(rpy: list[float] | np.ndarray) -> np.ndarray:
        cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
        cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
        cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    @classmethod
    def _matrix_to_rpy(cls, rot: np.ndarray) -> np.ndarray:
        sp = min(1.0, max(-1.0, -float(rot[2, 0])))
        if abs(sp) < 1.0 - cls.GIMBAL_LOCK_TOL:
            return np.array([math.atan2(rot[2, 1], rot[2, 2]), math.asin(sp), math.atan2(rot[1, 0], rot[0, 0])])
        return np.array([0.0, math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])])


# ---------------------------------------------------------------------------
# Stateful In-Process LIBERO Episode Runner (PEAR-exact physics & rendering)
# ---------------------------------------------------------------------------

FRAME_SIZE = 512
CAMERAS = ("agentview", "wrist")
OBSERVATION_KEY_BY_CAMERA = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
MIRRORED_SIDE_BY_SIDE = {"left": "right", "right": "left"}
MAX_STEP_N_BY_SUITE = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
SEED = 7
STABILIZATION_STEP_N = 10
STABILIZATION_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])


def mirror_instruction(raw_instruction: str) -> str:
    return re.sub(r"\b(left|right)\b", lambda m: MIRRORED_SIDE_BY_SIDE[m.group(1)], str(raw_instruction))


def should_interrupt_after_subaction(
    *,
    outcome: str,
    done: bool,
    action: dict[str, Any],
    subaction_idx: int,
    chunk_len: int,
    interrupt_on_gripper: bool,
) -> tuple[bool, str | None]:
    """Zero-parameter physical interrupt predicate for multi-pose action chunking."""
    if done:
        return (subaction_idx < chunk_len - 1), "done"
    if outcome != "reached":
        return (subaction_idx < chunk_len - 1), f"outcome_{outcome}"
    if interrupt_on_gripper and abs(float(action["gripper"]["width"])) > 1e-9:
        if subaction_idx < chunk_len - 1:
            return True, "gripper_transition"
    return False, None


SNAPSHOT_SCHEMA_VERSION = 1


def _serialize_witness_value(val: Any) -> Any:
    """Convert numpy/scalar witness fields into lossless comparable Python primitives/bytes."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, np.ndarray):
        return ("ndarray", str(val.dtype), tuple(val.shape), val.tobytes())
    if isinstance(val, (np.floating, np.integer, np.bool_)):
        return val.item()
    if isinstance(val, (list, tuple)):
        return tuple(_serialize_witness_value(x) for x in val)
    return None


def _capture_rng_state_for_obj(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, np.random.RandomState):
        return ("RandomState", obj.get_state())
    if hasattr(np.random, "Generator") and isinstance(obj, np.random.Generator):
        return ("Generator", copy.deepcopy(obj.bit_generator.state))
    return None


def _restore_rng_state_for_obj(obj: Any, saved: Any) -> None:
    if obj is None or saved is None:
        return
    kind, state = saved
    if kind == "RandomState" and isinstance(obj, np.random.RandomState):
        obj.set_state(state)
    elif kind == "Generator" and hasattr(np.random, "Generator") and isinstance(obj, np.random.Generator):
        obj.bit_generator.state = copy.deepcopy(state)


def _capture_global_rngs() -> dict[str, Any]:
    out: dict[str, Any] = {
        "python_random": random.getstate(),
        "numpy_global": np.random.get_state(),
        "torch_cpu": None,
    }
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            out["torch_cpu"] = torch_mod.get_rng_state().cpu().numpy().tobytes()
        except Exception:
            out["torch_cpu"] = None
    return out


def _restore_global_rngs(saved: dict[str, Any]) -> None:
    random.setstate(saved["python_random"])
    np.random.set_state(saved["numpy_global"])
    if saved.get("torch_cpu") is not None and "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        arr = np.frombuffer(saved["torch_cpu"], dtype=np.uint8).copy()
        torch_mod.set_rng_state(torch_mod.from_numpy(arr))


def _capture_env_rngs(scene: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if scene is None:
        return out
    env = getattr(scene, "env", None)
    candidates = [
        ("scene.np_random", getattr(scene, "np_random", None)),
        ("scene.rng", getattr(scene, "rng", None)),
        ("env.np_random", getattr(env, "np_random", None) if env is not None else None),
        ("env.rng", getattr(env, "rng", None) if env is not None else None),
        (
            "env.placement_initializer.rng",
            getattr(getattr(env, "placement_initializer", None), "rng", None) if env is not None else None,
        ),
    ]
    for key, obj in candidates:
        st = _capture_rng_state_for_obj(obj)
        if st is not None:
            out[key] = st
    return out


def _restore_env_rngs(scene: Any, saved: dict[str, Any]) -> None:
    if scene is None or not saved:
        return
    env = getattr(scene, "env", None)
    targets = {
        "scene.np_random": getattr(scene, "np_random", None),
        "scene.rng": getattr(scene, "rng", None),
        "env.np_random": getattr(env, "np_random", None) if env is not None else None,
        "env.rng": getattr(env, "rng", None) if env is not None else None,
        "env.placement_initializer.rng": (
            getattr(getattr(env, "placement_initializer", None), "rng", None) if env is not None else None
        ),
    }
    for key, st in saved.items():
        if key in targets:
            _restore_rng_state_for_obj(targets[key], st)


def _extract_designated_target_info(scene: Any) -> dict[str, Any]:
    """Identify single designated movable target and On/In goal predicates (read-only, evaluator-side only)."""
    env = getattr(scene, "env", None)
    if env is None:
        return {"rescue_applicable": False, "target_object": None, "goal_predicates": []}
    parsed = getattr(env, "parsed_problem", None) or {}
    goal_state = parsed.get("goal_state") or []
    on_in_preds = [
        list(p) for p in goal_state
        if isinstance(p, (list, tuple)) and len(p) >= 3 and str(p[0]).lower() in ("on", "in")
    ]
    targets = sorted({str(p[1]) for p in on_in_preds})
    if len(targets) != 1:
        # Pure push/switch/drawer-only or multi-target tasks are NA for single-target rescue (retained for SR)
        return {"rescue_applicable": False, "target_object": None, "goal_predicates": on_in_preds}
    return {"rescue_applicable": True, "target_object": targets[0], "goal_predicates": on_in_preds}


def _probe_private_rescue_tick(scene: Any, target_info: dict[str, Any]) -> dict[str, Any]:
    """Strictly read-only evaluator-side physical witness for Section 4 grasp/place rescue scoring."""
    if not target_info.get("rescue_applicable") or scene is None:
        return {"rescue_applicable": False}
    env = getattr(scene, "env", None)
    sim = scene.sim
    target_name = str(target_info["target_object"])

    # Locate target body & geoms cleanly without mutating simulator state
    body_id = None
    target_geom_ids: set[int] = set()
    obj_map = getattr(env, "objects_dict", None) or {}
    obj_inst = obj_map.get(target_name)
    root_body_name = getattr(obj_inst, "root_body", None) if obj_inst is not None else None
    if root_body_name:
        try:
            body_id = int(sim.model.body_name2id(root_body_name))
        except Exception:
            body_id = None
    if body_id is None:
        for b_idx in range(int(sim.model.nbody)):
            bname = sim.model.body_id2name(b_idx) or ""
            if target_name in bname:
                body_id = b_idx
                break

    if obj_inst is not None and hasattr(obj_inst, "contact_geoms"):
        for gn in (obj_inst.contact_geoms or []):
            try:
                target_geom_ids.add(int(sim.model.geom_name2id(gn)))
            except Exception:
                pass
    if not target_geom_ids:
        for g_idx in range(int(sim.model.ngeom)):
            gname = sim.model.geom_id2name(g_idx) or ""
            if target_name in gname or (body_id is not None and int(sim.model.geom_bodyid[g_idx]) == body_id):
                target_geom_ids.add(g_idx)

    # Identify Panda left & right finger pad geoms (bilateral contact requires BOTH fingers touching target!)
    finger1_geoms: set[int] = set()
    finger2_geoms: set[int] = set()
    for g_idx in range(int(sim.model.ngeom)):
        gn = (sim.model.geom_id2name(g_idx) or "").lower()
        if "finger1" in gn or "leftfinger" in gn:
            finger1_geoms.add(g_idx)
        elif "finger2" in gn or "rightfinger" in gn:
            finger2_geoms.add(g_idx)

    f1_touch = False
    f2_touch = False
    ncon = int(sim.data.ncon)
    for c_i in range(ncon):
        c = sim.data.contact[c_i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in target_geom_ids:
            if g2 in finger1_geoms:
                f1_touch = True
            if g2 in finger2_geoms:
                f2_touch = True
        elif g2 in target_geom_ids:
            if g1 in finger1_geoms:
                f1_touch = True
            if g1 in finger2_geoms:
                f2_touch = True

    target_z_m = float(sim.data.body_xpos[body_id][2]) if body_id is not None else None
    goal_rel_sat = False
    preds = target_info.get("goal_predicates") or []
    if preds and env is not None and hasattr(env, "_eval_predicate"):
        try:
            goal_rel_sat = all(bool(env._eval_predicate(p)) for p in preds)
        except Exception:
            goal_rel_sat = False

    return {
        "rescue_applicable": True,
        "target_object": target_name,
        "finger1_contact": f1_touch,
        "finger2_contact": f2_touch,
        "bilateral_contact": bool(f1_touch and f2_touch),
        "any_finger_contact": bool(f1_touch or f2_touch),
        "target_z_m": round(target_z_m, 6) if target_z_m is not None else None,
        "goal_on_in_satisfied": goal_rel_sat,
    }


class StatefulPearLiberoSession:
    def __init__(self, snapshot_dir: str | Path | None = None) -> None:
        self._benchmarks: dict[str, Any] = {}
        self._render_cache: dict[tuple[int, int, bool], Any] = {}
        self.scene: Any = None
        self.observation: dict[str, np.ndarray] | None = None
        self.suite: str = ""
        self.task_id: int = -1
        self.trial_id: int = -1
        self.task_name: str = ""
        self.raw_instruction: str = ""
        self.instruction: str = ""
        self.max_step_n: int = 220
        self.total_native_steps: int = 0
        self.done: bool = False
        self.success: bool = False
        self._scene_cls: Any = None
        self._in_no_render: bool = False
        self._in_move: bool = False
        self._pre_open_rng: dict[str, Any] | None = None
        self._history_requests: list[dict[str, Any]] = []
        self._last_outgoing_state: dict[str, dict[str, float]] | None = None
        self._last_outgoing_images_b64: list[str] | None = None
        self._target_info: dict[str, Any] = {"rescue_applicable": False}
        self._recent_private_ticks: list[dict[str, Any]] = []
        default_sdir = snapshot_dir or os.environ.get("PEAR_SNAPSHOT_DIR")
        self.snapshot_dir: Path | None = Path(default_sdir).resolve() if default_sdir else None

    def _ensure_imports(self) -> None:
        if self._scene_cls is not None:
            return
        os.environ["MUJOCO_GL"] = "osmesa"
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        import mujoco  # noqa: F401
        import robosuite.utils.binding_utils  # noqa: F401
        from libero.libero.envs import OffScreenRenderEnv

        self._scene_cls = OffScreenRenderEnv

    def _benchmark(self, suite: str) -> Any:
        bm = self._benchmarks.get(suite)
        if bm is None:
            from libero.libero.benchmark import get_benchmark_dict

            bm = self._benchmarks[suite] = get_benchmark_dict()[suite]()
        return bm

    @staticmethod
    @contextmanager
    def _permissive_torch_load():
        import torch

        orig = torch.load

        @functools.wraps(orig)
        def _load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig(*args, **kwargs)

        torch.load = _load
        try:
            yield
        finally:
            torch.load = orig

    def _noop_render(
        self,
        width: int | None = None,
        height: int | None = None,
        *,
        camera_name: str | None = None,
        depth: bool = False,
        mode: str = "offscreen",
        device_id: int = -1,
        segmentation: bool = False,
    ) -> Any:
        h, w = height or 1, width or 1
        key = (h, w, depth)
        cached = self._render_cache.get(key)
        if cached is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            cached = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
            self._render_cache[key] = cached
        return cached

    @contextmanager
    def _no_render(self):
        sim = self.scene.sim
        orig = sim.render
        sim.render = self._noop_render
        self._in_no_render = True
        try:
            yield
        finally:
            self._in_no_render = False
            sim.render = orig

    def _encode_frames(self, observation: dict[str, np.ndarray]) -> list[str]:
        from PIL import Image

        encoded: list[str] = []
        for cam in CAMERAS:
            arr = np.ascontiguousarray(observation[OBSERVATION_KEY_BY_CAMERA[cam]][::-1, ::-1], dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        return encoded

    def _capture_mujoco_state(self) -> tuple[np.ndarray, np.ndarray]:
        import mujoco

        sim = self.scene.sim
        m, d = sim.model._model, sim.data._data
        mask = mujoco.mjtState.mjSTATE_INTEGRATION
        integ = np.empty(mujoco.mj_stateSize(m, mask), dtype=np.float64)
        mujoco.mj_getState(m, d, integ, mask)
        flat = sim.get_state().flatten().copy()
        return flat, integ

    def _capture_controller_witnesses(self) -> dict[str, Any]:
        robot = self.scene.robots[0]
        ctrl = robot.controller
        grip = robot.gripper
        w: dict[str, Any] = {
            "gripper_current_action": _serialize_witness_value(getattr(grip, "current_action", None)),
            "osc_goal_pos": _serialize_witness_value(getattr(ctrl, "goal_pos", None)),
            "osc_goal_ori": _serialize_witness_value(getattr(ctrl, "goal_ori", None)),
            "osc_initial_joint": _serialize_witness_value(getattr(ctrl, "initial_joint", None)),
            "osc_update_initial_joints": _serialize_witness_value(getattr(ctrl, "update_initial_joints", None)),
            "osc_J_pos": _serialize_witness_value(getattr(ctrl, "J_pos", None)),
            "osc_J_ori": _serialize_witness_value(getattr(ctrl, "J_ori", None)),
            "osc_mass_matrix": _serialize_witness_value(getattr(ctrl, "mass_matrix", None)),
        }
        for interp_name in ("interpolator_pos", "interpolator_ori"):
            interp = getattr(ctrl, interp_name, None)
            if interp is not None:
                w[f"{interp_name}_step"] = _serialize_witness_value(getattr(interp, "step", None))
                w[f"{interp_name}_goal"] = _serialize_witness_value(getattr(interp, "goal", None))
                w[f"{interp_name}_start"] = _serialize_witness_value(getattr(interp, "start", None))
        return w

    def _capture_session_counters(self) -> dict[str, Any]:
        env = getattr(self.scene, "env", None)
        return {
            "suite": self.suite,
            "max_step_n": int(self.max_step_n),
            "total_native_steps": int(self.total_native_steps),
            "done": bool(self.done),
            "success": bool(self.success),
            "env_timestep": int(getattr(env, "timestep", 0)) if env is not None else 0,
            "env_cur_time": float(getattr(env, "cur_time", 0.0)) if env is not None else 0.0,
            "env_done": bool(getattr(env, "done", False)) if env is not None else False,
        }

    @staticmethod
    def _canonical_xml_sha256(xml_str: str) -> str:
        # MuJoCo 3.8.1 / robosuite 1.4.1 emits `content_type="model/stl"` / `"model/obj"` on <mesh>
        # tags on first open and omits that non-semantic attribute on subsequent opens of the same task.
        canon = re.sub(r'\s+content_type="[^"]*"', "", xml_str)
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def _build_identity(self) -> dict[str, str]:
        import mujoco
        import robosuite

        return {
            "mujoco": str(getattr(mujoco, "__version__", "")),
            "robosuite": str(getattr(robosuite, "__version__", "")),
            "numpy": str(np.__version__),
            "python": sys.version.split()[0],
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", ""),
            "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM", ""),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", ""),
        }

    def close(self) -> None:
        if self.scene is not None:
            try:
                self.scene.close()
            except Exception:
                pass
            self.scene = None
        self.observation = None
        self._history_requests = []
        self._last_outgoing_state = None
        self._last_outgoing_images_b64 = None
        self._recent_private_ticks = []

    def open(self, suite: str, task_id: int, trial_id: int) -> dict[str, Any]:
        t0 = time.monotonic()
        self._ensure_imports()
        self.close()
        if suite not in MAX_STEP_N_BY_SUITE:
            raise ValueError(f"Unknown LIBERO suite: {suite}")

        # Capture pre-open global RNGs so replay reproduces `open` identically!
        self._pre_open_rng = _capture_global_rngs()

        bm = self._benchmark(suite)
        bddl_file = bm.get_task_bddl_file_path(int(task_id))
        with self._permissive_torch_load():
            init_state = bm.get_task_init_states(int(task_id))[int(trial_id)]

        raw_instruction = str(bm.get_task(int(task_id)).language)
        instruction = mirror_instruction(raw_instruction)

        self.suite = suite
        self.task_id = int(task_id)
        self.trial_id = int(trial_id)
        self.task_name = str(bm.get_task(int(task_id)).name)
        self.raw_instruction = raw_instruction
        self.instruction = instruction
        self.max_step_n = MAX_STEP_N_BY_SUITE[suite]
        self.total_native_steps = 0
        self.done = False
        self.success = False
        self._history_requests = []
        self._recent_private_ticks = []

        self.scene = self._scene_cls(
            bddl_file_name=bddl_file,
            camera_heights=FRAME_SIZE,
            camera_widths=FRAME_SIZE,
            hard_reset=False,
        )
        self.scene.seed(SEED)
        self.scene.reset()
        self.scene.set_init_state(init_state)
        self._target_info = _extract_designated_target_info(self.scene)

        for _ in range(STABILIZATION_STEP_N - 1):
            with self._no_render():
                self.observation, _, _, _ = self.scene.step(STABILIZATION_ACTION)
                self._append_recent_private_tick()
        self.observation, _, _, _ = self.scene.step(STABILIZATION_ACTION)
        self._append_recent_private_tick()

        state = MotionController.state(self.scene, self.observation)
        images_b64 = self._encode_frames(self.observation)
        self._last_outgoing_state = copy.deepcopy(state)
        self._last_outgoing_images_b64 = list(images_b64)
        sim_wall_sec = round(time.monotonic() - t0, 4)
        return {
            "ok": True,
            "suite": suite,
            "task_id": self.task_id,
            "trial_id": self.trial_id,
            "task_name": self.task_name,
            "raw_instruction": raw_instruction,
            "instruction": instruction,
            "max_steps": self.max_step_n,
            "state": state,
            "images_b64": images_b64,
            "sim_wall_sec": sim_wall_sec,
        }

    def _append_recent_private_tick(self) -> dict[str, Any]:
        ev = _probe_private_rescue_tick(self.scene, self._target_info)
        self._recent_private_ticks.append(ev)
        if len(self._recent_private_ticks) > 3:
            self._recent_private_ticks = self._recent_private_ticks[-3:]
        return ev

    def step_chunk(
        self,
        actions: list[dict[str, Any]],
        interrupt_on_gripper: bool = True,
        *,
        record_private_events: bool = False,
        tick_parity_log: list[tuple[bytes, bytes]] | None = None,
    ) -> dict[str, Any]:
        if self.scene is None or self.observation is None:
            raise RuntimeError("step_chunk called before open")
        t0 = time.monotonic()
        self._history_requests.append({
            "actions": copy.deepcopy(actions),
            "interrupt_on_gripper": bool(interrupt_on_gripper),
        })
        subaction_results: list[dict[str, Any]] = []
        private_tick_events: list[dict[str, Any]] = []
        chunk_steps = 0
        interrupted = False
        interrupt_reason: str | None = None

        def _on_tick(native_act: np.ndarray) -> None:
            ev = self._append_recent_private_tick()
            if record_private_events:
                private_tick_events.append(ev)
            if tick_parity_log is not None:
                _, integ = self._capture_mujoco_state()
                tick_parity_log.append((np.asarray(native_act, dtype=np.float64).tobytes(), integ.tobytes()))

        for idx, act in enumerate(actions):
            remaining = self.max_step_n - self.total_native_steps
            if remaining <= 0 or self.done:
                self.done = True
                break
            self._in_move = True
            try:
                with self._no_render():
                    obs, native_actions, rewards, done, outcome = MotionController(
                        self.scene, self.observation, act
                    ).move(remaining, tick_hook=_on_tick)
            finally:
                self._in_move = False
            self.observation = obs
            n_exec = len(native_actions)
            self.total_native_steps += n_exec
            chunk_steps += n_exec
            if any(r > 0.0 for r in rewards):
                self.success = True
            if done:
                self.done = True
            state_after = MotionController.state(self.scene, self.observation)

            trig, reason = should_interrupt_after_subaction(
                outcome=outcome,
                done=self.done,
                action=act,
                subaction_idx=idx,
                chunk_len=len(actions),
                interrupt_on_gripper=interrupt_on_gripper,
            )
            subaction_results.append({
                "index": idx,
                "action": act,
                "outcome": outcome,
                "executed_steps": n_exec,
                "reward": float(max(rewards)) if rewards else 0.0,
                "done": self.done,
                "state_after": state_after,
                "interrupted_remaining": trig,
                "interrupt_reason": reason,
            })
            if self.done or outcome != "reached" or trig:
                if trig:
                    interrupted = True
                    interrupt_reason = reason
                break

        state_final = MotionController.state(self.scene, self.observation)
        images_b64: list[str] | None = None
        if not self.done:
            self.observation = self.scene.env._get_observations(force_update=True)
            images_b64 = self._encode_frames(self.observation)

        self._last_outgoing_state = copy.deepcopy(state_final)
        self._last_outgoing_images_b64 = list(images_b64) if images_b64 is not None else None
        sim_wall_sec = round(time.monotonic() - t0, 4)
        resp: dict[str, Any] = {
            "ok": True,
            "done": self.done,
            "success": self.success,
            "chunk_requested": len(actions),
            "actions_executed": len(subaction_results),
            "chunk_native_steps": chunk_steps,
            "total_native_steps": self.total_native_steps,
            "interrupted": interrupted,
            "interrupt_reason": interrupt_reason,
            "subaction_results": subaction_results,
            "state": state_final,
            "images_b64": images_b64,
            "sim_wall_sec": sim_wall_sec,
        }
        if record_private_events:
            resp["private_events"] = {
                "target_info": copy.deepcopy(self._target_info),
                "ticks": private_tick_events,
                "recent_3_ticks": copy.deepcopy(self._recent_private_ticks),
            }
        return resp

    def _resolve_snapshot_dir(self, override_dir: str | Path | None = None) -> Path:
        if override_dir is not None:
            p = Path(override_dir).resolve()
        elif self.snapshot_dir is not None:
            p = self.snapshot_dir
        else:
            raise ValueError("snapshot_dir must be configured via --snapshot-dir, PEAR_SNAPSHOT_DIR, or request field")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_snapshot(
        self,
        *,
        snapshot_dir: str | Path | None = None,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        """Capture a lossless, replay-verifiable physical + controller + RNG snapshot at a real observation boundary."""
        if self.scene is None or self.observation is None:
            raise RuntimeError("get_snapshot called without an active observation")
        if self._in_move or self._in_no_render:
            raise RuntimeError("get_snapshot forbidden inside MotionController.move() or _no_render()")
        if self.done or self.total_native_steps >= self.max_step_n:
            raise RuntimeError(
                f"get_snapshot forbidden on terminal/budget-exhausted state "
                f"(done={self.done}, steps={self.total_native_steps}/{self.max_step_n})"
            )
        if self._last_outgoing_state is None or self._last_outgoing_images_b64 is None:
            raise RuntimeError("get_snapshot missing outgoing policy state/images at boundary")

        sdir = self._resolve_snapshot_dir(snapshot_dir)
        sid = snapshot_id or f"snap_{self.suite}_t{self.task_id:02d}_s{self.trial_id:02d}_n{self.total_native_steps:03d}_{uuid.uuid4().hex[:8]}"
        flat, integ = self._capture_mujoco_state()
        xml_str = self.scene.sim.model.get_xml()
        xml_sha256 = self._canonical_xml_sha256(xml_str)

        record: dict[str, Any] = {
            "schema": SNAPSHOT_SCHEMA_VERSION,
            "snapshot_id": sid,
            "suite": self.suite,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "trial_id": self.trial_id,
            "raw_instruction": self.raw_instruction,
            "instruction": self.instruction,
            "xml_sha256": xml_sha256,
            "build_identity": self._build_identity(),
            "pre_open_rng": copy.deepcopy(self._pre_open_rng),
            "history_requests": copy.deepcopy(self._history_requests),
            "flat": flat,
            "integ": integ,
            "session_counters": self._capture_session_counters(),
            "controller_witnesses": self._capture_controller_witnesses(),
            "boundary_observation": copy.deepcopy(self.observation),
            "outgoing_state": copy.deepcopy(self._last_outgoing_state),
            "outgoing_images_b64": list(self._last_outgoing_images_b64),
            "boundary_global_rng": _capture_global_rngs(),
            "boundary_env_rng": _capture_env_rngs(self.scene),
            "pre_fork_private_tail": {
                "target_info": copy.deepcopy(self._target_info),
                "recent_3_ticks": copy.deepcopy(self._recent_private_ticks),
            },
        }

        pkl_path = sdir / f"{sid}.pkl"
        tmp_path = sdir / f".{sid}.{os.getpid()}.tmp"
        with tmp_path.open("wb") as f:
            pickle.dump(record, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, pkl_path)

        meta = {
            "schema": SNAPSHOT_SCHEMA_VERSION,
            "snapshot_id": sid,
            "suite": self.suite,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "trial_id": self.trial_id,
            "total_native_steps": self.total_native_steps,
            "history_len": len(self._history_requests),
            "xml_sha256": xml_sha256,
            "integ_sha256": hashlib.sha256(integ.tobytes()).hexdigest(),
            "flat_sha256": hashlib.sha256(flat.tobytes()).hexdigest(),
            "agentview_sha256": hashlib.sha256(base64.b64decode(self._last_outgoing_images_b64[0])).hexdigest(),
            "wrist_sha256": hashlib.sha256(base64.b64decode(self._last_outgoing_images_b64[1])).hexdigest(),
            "build_identity": record["build_identity"],
            "target_info": copy.deepcopy(self._target_info),
            "pre_fork_private_tail": copy.deepcopy(self._recent_private_ticks),
        }
        (sdir / f"{sid}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return {
            "ok": True,
            "snapshot_id": sid,
            "schema": SNAPSHOT_SCHEMA_VERSION,
            "total_native_steps": int(self.total_native_steps),
        }

    def restore_snapshot(
        self,
        snapshot_id: str,
        *,
        snapshot_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Losslessly restore a sealed snapshot via clean CPU replay + byte-exact verification + MjData boundary copy."""
        import mujoco

        sdir = self._resolve_snapshot_dir(snapshot_dir)
        pkl_path = sdir / f"{snapshot_id}.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Snapshot record not found: {pkl_path}")
        with pkl_path.open("rb") as f:
            saved = pickle.load(f)

        if int(saved.get("schema", -1)) != SNAPSHOT_SCHEMA_VERSION:
            raise RuntimeError(f"Unsupported snapshot schema: {saved.get('schema')} != {SNAPSHOT_SCHEMA_VERSION}")

        # 1. Reproduce `open` under saved pre-open RNG (runs original 10 stabilization steps ONCE)
        self._ensure_imports()
        if saved.get("pre_open_rng") is not None:
            _restore_global_rngs(saved["pre_open_rng"])
        self.open(saved["suite"], int(saved["task_id"]), int(saved["trial_id"]))

        cur_xml_sha = self._canonical_xml_sha256(self.scene.sim.model.get_xml())
        if cur_xml_sha != saved["xml_sha256"]:
            raise RuntimeError(
                f"SNAPSHOT_REPLAY_PARITY_MISMATCH: model XML sha256 mismatch ({cur_xml_sha} != {saved['xml_sha256']})"
            )

        # 2. Replay all saved pre-fork `step_chunk` requests through normal worker path
        for req in saved["history_requests"]:
            self.step_chunk(req["actions"], interrupt_on_gripper=bool(req["interrupt_on_gripper"]))

        # 3. Verify byte-for-byte replay parity BEFORE overwriting anything!
        rep_flat, rep_integ = self._capture_mujoco_state()
        if rep_integ.tobytes() != saved["integ"].tobytes():
            raise RuntimeError(f"SNAPSHOT_REPLAY_PARITY_MISMATCH: mjSTATE_INTEGRATION bytes diverged on {snapshot_id}!")
        if rep_flat.tobytes() != saved["flat"].tobytes():
            raise RuntimeError(f"SNAPSHOT_REPLAY_PARITY_MISMATCH: flat sim state bytes diverged on {snapshot_id}!")
        rep_witnesses = self._capture_controller_witnesses()
        if rep_witnesses != saved["controller_witnesses"]:
            raise RuntimeError(f"SNAPSHOT_REPLAY_PARITY_MISMATCH: controller witnesses diverged on {snapshot_id}!")
        rep_counters = self._capture_session_counters()
        if rep_counters != saved["session_counters"]:
            raise RuntimeError(
                f"SNAPSHOT_REPLAY_PARITY_MISMATCH: session counters diverged ({rep_counters} != {saved['session_counters']})!"
            )
        if self._last_outgoing_state != saved["outgoing_state"]:
            raise RuntimeError(f"SNAPSHOT_REPLAY_PARITY_MISMATCH: outgoing PEAR state diverged on {snapshot_id}!")
        if self._last_outgoing_images_b64 != saved["outgoing_images_b64"]:
            raise RuntimeError(f"SNAPSHOT_REPLAY_PARITY_MISMATCH: outgoing PNG bytes diverged on {snapshot_id}!")

        # 4. Exact spec MuJoCo boundary restoration into existing MjData (preserving post-step derived-data epoch)
        sim = self.scene.sim
        m, d = sim.model._model, sim.data._data
        mask = mujoco.mjtState.mjSTATE_INTEGRATION
        boundary_data = copy.copy(d)
        sim.set_state_from_flattened(saved["flat"])
        mujoco.mj_setState(m, d, saved["integ"], mask)
        sim.forward()
        mujoco.mj_copyData(d, m, boundary_data)

        # 5. Restore saved session counters, observation, and RNG streams (NEVER call set_init_state/step/_get_observations!)
        sc = saved["session_counters"]
        self.suite = str(sc["suite"])
        self.max_step_n = int(sc["max_step_n"])
        self.total_native_steps = int(sc["total_native_steps"])
        self.done = bool(sc["done"])
        self.success = bool(sc["success"])
        self.observation = copy.deepcopy(saved["boundary_observation"])
        self._last_outgoing_state = copy.deepcopy(saved["outgoing_state"])
        self._last_outgoing_images_b64 = list(saved["outgoing_images_b64"])
        self._history_requests = copy.deepcopy(saved["history_requests"])
        self._recent_private_ticks = copy.deepcopy(saved["pre_fork_private_tail"]["recent_3_ticks"])
        _restore_global_rngs(saved["boundary_global_rng"])
        _restore_env_rngs(self.scene, saved.get("boundary_env_rng") or {})

        return {
            "ok": True,
            "state": copy.deepcopy(saved["outgoing_state"]),
            "images_b64": list(saved["outgoing_images_b64"]),
            "total_native_steps": int(self.total_native_steps),
        }


def _test_snapshot_parity(trial_id: int = 30) -> int:
    """Section 1 byte-exact acceptance test: uninterrupted parent vs 2 fresh restores across free, contact & stall."""
    def _act(x: float, y: float, z: float, w: float = 0.0) -> dict[str, dict[str, float]]:
        return {
            "arm": {"x": x, "y": y, "z": z, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": w},
        }

    cases = [
        (
            "free_motion",
            "libero_spatial",
            0,
            trial_id,
            [[_act(4.0, -3.0, -2.0, 0.0)]],
            [[_act(3.0, 2.0, -2.0, 0.0)], [_act(-2.0, 4.0, 2.0, 0.0)], [_act(2.0, -2.0, -1.0, 0.0)]],
        ),
        (
            "closed_gripper_contact",
            "libero_object",
            0,
            trial_id,
            [[_act(0.0, 0.0, -12.0, 0.0)], [_act(0.0, 0.0, 0.0, -8.0)]],
            [[_act(0.0, 0.0, 6.0, 0.0)], [_act(4.0, -4.0, 0.0, 0.0)], [_act(0.0, 0.0, -4.0, 0.0)]],
        ),
        (
            "stall_boundary",
            "libero_goal",
            0,
            trial_id,
            [[_act(0.0, 0.0, -30.0, 0.0)]],  # drives toward table contact/stall
            [[_act(0.0, 0.0, 8.0, 0.0)], [_act(3.0, 3.0, 0.0, 0.0)], [_act(-3.0, 0.0, -2.0, 0.0)]],
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        sdir = Path(tmp) / "snaps"
        report: list[dict[str, Any]] = []
        for label, suite, tid, sid, pre_chunks, post_chunks in cases:
            parent = StatefulPearLiberoSession(snapshot_dir=sdir)
            try:
                parent.open(suite, tid, sid)
                for ch in pre_chunks:
                    parent.step_chunk(ch, interrupt_on_gripper=True)
                snap = parent.get_snapshot()
                snap_id = snap["snapshot_id"]

                # Continue uninterrupted parent across >=3 post-fork poses
                parent_ticks: list[tuple[bytes, bytes]] = []
                parent_steps: list[dict[str, Any]] = []
                for ch in post_chunks:
                    r = parent.step_chunk(ch, interrupt_on_gripper=True, tick_parity_log=parent_ticks)
                    parent_steps.append(r)
                    if r["done"]:
                        break
            finally:
                parent.close()

            # Compare against TWO fresh worker restores!
            for r_idx in range(2):
                child = StatefulPearLiberoSession(snapshot_dir=sdir)
                try:
                    rest = child.restore_snapshot(snap_id)
                    assert rest["ok"] and rest["total_native_steps"] == snap["total_native_steps"]
                    child_ticks: list[tuple[bytes, bytes]] = []
                    child_steps: list[dict[str, Any]] = []
                    for ch in post_chunks:
                        r = child.step_chunk(ch, interrupt_on_gripper=True, tick_parity_log=child_ticks)
                        child_steps.append(r)
                        if r["done"]:
                            break
                finally:
                    child.close()

                assert len(child_ticks) == len(parent_ticks), f"{label} restore#{r_idx}: tick count mismatch!"
                for ti, ((pa, pi), (ca, ci)) in enumerate(zip(parent_ticks, child_ticks)):
                    assert pa == ca, f"{label} restore#{r_idx} tick {ti}: native_action bytes diverged!"
                    assert pi == ci, f"{label} restore#{r_idx} tick {ti}: mjSTATE_INTEGRATION bytes diverged!"
                assert len(child_steps) == len(parent_steps)
                for si, (ps, cs) in enumerate(zip(parent_steps, child_steps)):
                    assert ps["done"] == cs["done"] and ps["success"] == cs["success"]
                    assert ps["total_native_steps"] == cs["total_native_steps"]
                    assert ps["state"] == cs["state"], f"{label} restore#{r_idx} step {si}: state diverged!"
                    assert ps["images_b64"] == cs["images_b64"], (
                        f"{label} restore#{r_idx} step {si}: independently rendered next-camera PNG bytes diverged!"
                    )
                    assert [x["outcome"] for x in ps["subaction_results"]] == [
                        x["outcome"] for x in cs["subaction_results"]
                    ]
            report.append({
                "case": label,
                "suite": suite,
                "trial_id": sid,
                "post_poses_checked": len(parent_steps),
                "native_ticks_byte_equal": len(parent_ticks),
                "restores_verified": 2,
            })

    print("PEAR_SNAPSHOT_PARITY_OK:", json.dumps(report))
    return 0


def _self_test() -> int:
    # Pure-CPU math & interrupt tests (no MuJoCo needed)
    for rpy in ([0.0, 0.0, 0.0], [0.3, -0.4, 1.1], [-1.2, 0.5, -0.8]):
        rot = MotionController._rpy_to_matrix(rpy)
        rec = MotionController._matrix_to_rpy(rot)
        assert np.allclose(rpy, rec, atol=1e-6), f"RPY round-trip mismatch: {rpy} vs {rec}"

    assert mirror_instruction("pick the bowl on the left and put it right") == (
        "pick the bowl on the right and put it left"
    )

    act_move = {"arm": {"x": 5, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}
    act_grip = {"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": -8}}

    assert should_interrupt_after_subaction(
        outcome="reached", done=False, action=act_move, subaction_idx=0, chunk_len=3, interrupt_on_gripper=True
    ) == (False, None)
    assert should_interrupt_after_subaction(
        outcome="stopped", done=False, action=act_move, subaction_idx=0, chunk_len=3, interrupt_on_gripper=True
    ) == (True, "outcome_stopped")
    assert should_interrupt_after_subaction(
        outcome="reached", done=False, action=act_grip, subaction_idx=1, chunk_len=3, interrupt_on_gripper=True
    ) == (True, "gripper_transition")
    assert should_interrupt_after_subaction(
        outcome="reached", done=False, action=act_grip, subaction_idx=2, chunk_len=3, interrupt_on_gripper=True
    ) == (False, None)

    # Pure-CPU RNG & witness serialization round-trip checks
    w_arr = _serialize_witness_value(np.array([1.25, -0.5], dtype=np.float64))
    assert w_arr == _serialize_witness_value(np.array([1.25, -0.5], dtype=np.float64))
    g_rng = _capture_global_rngs()
    r1 = (random.random(), float(np.random.rand()))
    _restore_global_rngs(g_rng)
    r2 = (random.random(), float(np.random.rand()))
    assert r1 == r2, f"Global RNG restore mismatch: {r1} vs {r2}"

    print("PEAR_LIBERO_WORKER_SELF_TEST_OK: MotionController RPY math, instruction mirror, interrupt rules, RNG & witness serialization verified.")
    return 0


def _serve_rpc(snapshot_dir: str | None = None) -> int:
    # Redirect stray stdout prints from LIBERO/robosuite imports to stderr; keep real stdout for JSONL RPC
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    session = StatefulPearLiberoSession(snapshot_dir=snapshot_dir)
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "ping":
                    resp = {"ok": True}
                elif cmd == "open":
                    resp = session.open(req["suite"], int(req["task_id"]), int(req["trial_id"]))
                elif cmd == "step_chunk":
                    resp = session.step_chunk(
                        req["actions"],
                        interrupt_on_gripper=bool(req.get("interrupt_on_gripper", True)),
                        record_private_events=bool(req.get("record_private_events", False)),
                    )
                elif cmd == "get_snapshot":
                    resp = session.get_snapshot(
                        snapshot_dir=req.get("snapshot_dir"),
                        snapshot_id=req.get("snapshot_id"),
                    )
                elif cmd == "restore_snapshot":
                    resp = session.restore_snapshot(
                        str(req["snapshot_id"]),
                        snapshot_dir=req.get("snapshot_dir"),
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
                    resp = {"ok": False, "error": f"Unknown command: {cmd!r}"}
            except Exception as exc:
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            real_stdout.write(json.dumps(resp) + "\n")
            real_stdout.flush()
    finally:
        session.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot-dir", type=str, default=None, help="Shared snapshot directory for get/restore_snapshot")
    ap.add_argument("--self-test", action="store_true", help="Pure-CPU math/interrupt/RNG self-test (no MuJoCo)")
    ap.add_argument("--test-snapshot-parity", action="store_true", help="Run byte-exact MuJoCo snapshot parity test")
    ap.add_argument("--parity-trial", type=int, default=30, help="Disjoint trial_id >= 30 for snapshot parity test")
    args, _unknown = ap.parse_known_args()
    if args.self_test:
        return _self_test()
    if args.test_snapshot_parity:
        return _test_snapshot_parity(trial_id=args.parity_trial)
    return _serve_rpc(snapshot_dir=args.snapshot_dir)


if __name__ == "__main__":
    raise SystemExit(main())
