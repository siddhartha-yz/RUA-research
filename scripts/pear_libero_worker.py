#!/usr/bin/env python3
"""Persistent CPU-only LIBERO Worker with PEAR's verbatim MotionController & LiberoEnv.

Runs under `LIBERO_PY_EXECUTABLE` (e.g. `~/data/neso-verify/bin/libero-python`)
with `MUJOCO_GL=osmesa`, `PYOPENGL_PLATFORM=osmesa`, `CUDA_VISIBLE_DEVICES=""` (zero GPU touch).

Protocol: line-delimited JSON RPC over stdin/stdout (all simulator/MuJoCo logs redirected to stderr).
  - {"cmd": "ping"} -> {"ok": true}
  - {"cmd": "open", "suite": "libero_spatial", "task_id": 0, "trial_id": 0}
  - {"cmd": "step_chunk", "actions": [...], "interrupt_on_gripper": true}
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

import base64
import functools
import io
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from typing import Any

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

    def move(self, budget: int) -> tuple[dict[str, np.ndarray], list[list[float]], list[float], bool, str]:
        actions: list[list[float]] = []
        rewards: list[float] = []

        for _ in range(min(self.MAX_ACTION_STEP_N, budget)):
            native_action = np.concatenate([self._arm_offsets(), [self._grip_direction()]])
            self.observation, reward, done, _ = self.scene.step(native_action)
            actions.append(native_action.tolist())
            rewards.append(float(reward))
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


class StatefulPearLiberoSession:
    def __init__(self) -> None:
        self._benchmarks: dict[str, Any] = {}
        self._render_cache: dict[tuple[int, int, bool], Any] = {}
        self.scene: Any = None
        self.observation: dict[str, np.ndarray] | None = None
        self.suite: str = ""
        self.max_step_n: int = 220
        self.total_native_steps: int = 0
        self.done: bool = False
        self.success: bool = False
        self._scene_cls: Any = None

    def _ensure_imports(self) -> None:
        if self._scene_cls is not None:
            return
        os.environ.setdefault("MUJOCO_GL", "osmesa")
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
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
        try:
            yield
        finally:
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

    def close(self) -> None:
        if self.scene is not None:
            try:
                self.scene.close()
            except Exception:
                pass
            self.scene = None
        self.observation = None

    def open(self, suite: str, task_id: int, trial_id: int) -> dict[str, Any]:
        t0 = time.monotonic()
        self._ensure_imports()
        self.close()
        if suite not in MAX_STEP_N_BY_SUITE:
            raise ValueError(f"Unknown LIBERO suite: {suite}")

        bm = self._benchmark(suite)
        bddl_file = bm.get_task_bddl_file_path(int(task_id))
        with self._permissive_torch_load():
            init_state = bm.get_task_init_states(int(task_id))[int(trial_id)]

        raw_instruction = str(bm.get_task(int(task_id)).language)
        instruction = mirror_instruction(raw_instruction)

        self.suite = suite
        self.max_step_n = MAX_STEP_N_BY_SUITE[suite]
        self.total_native_steps = 0
        self.done = False
        self.success = False

        self.scene = self._scene_cls(
            bddl_file_name=bddl_file,
            camera_heights=FRAME_SIZE,
            camera_widths=FRAME_SIZE,
            hard_reset=False,
        )
        self.scene.seed(SEED)
        self.scene.reset()
        self.scene.set_init_state(init_state)

        for _ in range(STABILIZATION_STEP_N - 1):
            with self._no_render():
                self.observation, _, _, _ = self.scene.step(STABILIZATION_ACTION)
        self.observation, _, _, _ = self.scene.step(STABILIZATION_ACTION)

        state = MotionController.state(self.scene, self.observation)
        images_b64 = self._encode_frames(self.observation)
        sim_wall_sec = round(time.monotonic() - t0, 4)
        return {
            "ok": True,
            "suite": suite,
            "task_id": int(task_id),
            "trial_id": int(trial_id),
            "task_name": str(bm.get_task(int(task_id)).name),
            "raw_instruction": raw_instruction,
            "instruction": instruction,
            "max_steps": self.max_step_n,
            "state": state,
            "images_b64": images_b64,
            "sim_wall_sec": sim_wall_sec,
        }

    def step_chunk(self, actions: list[dict[str, Any]], interrupt_on_gripper: bool = True) -> dict[str, Any]:
        if self.scene is None or self.observation is None:
            raise RuntimeError("step_chunk called before open")
        t0 = time.monotonic()
        subaction_results: list[dict[str, Any]] = []
        chunk_steps = 0
        interrupted = False
        interrupt_reason: str | None = None

        for idx, act in enumerate(actions):
            remaining = self.max_step_n - self.total_native_steps
            if remaining <= 0 or self.done:
                self.done = True
                break
            with self._no_render():
                obs, native_actions, rewards, done, outcome = MotionController(
                    self.scene, self.observation, act
                ).move(remaining)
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

        sim_wall_sec = round(time.monotonic() - t0, 4)
        return {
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

    print("PEAR_LIBERO_WORKER_SELF_TEST_OK: MotionController RPY math, instruction mirror, and interrupt rules verified.")
    return 0


def _serve_rpc() -> int:
    # Redirect stray stdout prints from LIBERO/robosuite imports to stderr; keep real stdout for JSONL RPC
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    session = StatefulPearLiberoSession()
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
    if "--self-test" in sys.argv:
        return _self_test()
    return _serve_rpc()


if __name__ == "__main__":
    raise SystemExit(main())
