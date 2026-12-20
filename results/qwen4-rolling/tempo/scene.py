"""A fixed LIBERO-Goal world for multiple destinations. Goal predicates are evaluator-only."""

import hashlib
import random
from collections import deque
from pathlib import Path

import numpy as np

BOWL = "akita_black_bowl_1"
BOTTLE = "wine_bottle_1"
PLATE = "plate_1"
CABINET = "wooden_cabinet_1_top_side"
STOVE = "flat_stove_1_cook_region"
RACK = "wine_rack_1_top_region"
GOALS = (
    (BOWL, PLATE),
    (BOWL, STOVE),
    (BOWL, CABINET),
    (BOTTLE, RACK),
    (BOTTLE, CABINET),
)
SUITE_IDS = (8, 1, 4, 9, 2)
STOCK = (
    "put the bowl on the plate",
    "put the bowl on the stove",
    "put the bowl on top of the cabinet",
    "put the wine bottle on the rack",
    "put the wine bottle on top of the cabinet",
)
HZ = 20
NEUTRAL = np.array([0.0] * 6 + [-1.0])
WINDOW = 10


def frozen(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def native_starts(suite, index):
    import torch

    with torch.serialization.safe_globals(
        [
            (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
            type(np.dtype(np.float64)),
        ]
    ):
        data = suite.get_task_init_states(index)
    assert data.shape == (50, 79) and np.isfinite(data).all()
    return data


def camera(data, request):
    # Sensor data only. Observations are copied before the next physical step.
    return {
        "front": data["agentview_image"].copy(),
        "wrist": data["robot0_eye_in_hand_image"].copy(),
        "hand": np.concatenate(
            [
                data["robot0_eef_pos"],
                data["robot0_eef_quat"],
                data["robot0_gripper_qpos"],
            ]
        ),
        "request": request,
    }


class Table:
    def __init__(self, render=True, origin=8, size=256):
        from libero.libero import benchmark
        from libero.libero.envs.env_wrapper import ControlEnv

        suite = benchmark.get_benchmark_dict()["libero_goal"]()
        for idx, text in zip(SUITE_IDS, STOCK, strict=True):
            assert suite.get_task(idx).language == text
        path = suite.get_task_bddl_file_path(origin)
        self.original = native_starts(suite, origin)
        self.environment = ControlEnv(
            bddl_file_name=str(path),
            camera_heights=size,
            camera_widths=size,
            has_renderer=False,
            has_offscreen_renderer=render,
            use_camera_obs=render,
            render_gpu_device_id=-1,
            control_freq=HZ,
            hard_reset=False,
            ignore_done=True,
            horizon=10000,
        )
        e = self.environment
        e.seed(0)
        e.reset()
        self.sim = e.sim
        assert abs(e.env.model_timestep - 0.002) < 1e-12
        self.goals = [("on", a, b) for a, b in GOALS]
        assert all(x in e.env.object_states_dict for pair in GOALS for x in pair)
        assert [tuple(x) for x in e.env.parsed_problem["goal_state"]] == [
            self.goals[SUITE_IDS.index(origin)]
        ]
        self.origin = SUITE_IDS.index(origin)
        self.movables = (BOWL, BOTTLE, PLATE, "cream_cheese_1")
        self.moving = (BOWL, BOTTLE)
        m = self.sim.model
        self.joints = {}
        for name in self.movables:
            start, end = m.get_joint_qpos_addr(name + "_joint0")
            assert end - start == 7
            self.joints[name] = slice(1 + start, 1 + start + 3)
        self.geoms = np.array(
            [m.body_id2name(body) or "" for body in m.geom_bodyid], dtype=object
        )
        self.parts = np.array(
            [
                (s == "akita_black_bowl_1_main") * 1
                + (s == "wine_bottle_1_main") * 2
                + int("gripper" in s or "finger" in s) * 4
                for s in self.geoms
            ]
        )
        assert set(np.unique(self.parts)) == {0, 1, 2, 4}

    def snapshot(self):
        return self.sim.get_state().flatten().copy()

    def train_start(self, i, spread=0.0):
        # These are independently sampled LIBERO resets, separate from the 50 fixed tests.
        assert i >= 0
        seed = 104729 + int(i)
        self.prime(seed)
        v = self.snapshot()
        v[0] = 0
        if spread:
            rand = np.random.default_rng(seed + 12727)
            for name in self.movables:
                xy = rand.uniform(-1.0, 1.0, 2) * spread
                v[self.joints[name]][:2] += xy
        return v

    def prime(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        self.environment.seed(seed)
        self.environment.reset()

    def reset(self, init):
        self.prime(20261220)
        self.environment.robots[0].gripper.current_action = np.zeros(2)
        obs = self.environment.set_init_state(np.asarray(init).copy())
        for _ in range(10):
            obs = self.environment.step(NEUTRAL.copy())[0]
        self.pos = self.xyz()
        self.records = deque(maxlen=WINDOW)
        self.n = 0
        self.contact = np.zeros(2, dtype=bool)
        self.lifted = np.zeros(2, dtype=bool)
        self.first = np.full(len(GOALS), -1, dtype=int)
        self.end = self.first.copy()
        assert not np.any(self.status())
        self.start_sec = float(self.sim.data.time)
        return obs

    def status(self):
        e = self.environment.env
        return np.array([e._eval_predicate(x) for x in self.goals], dtype=bool)

    def xyz(self):
        return np.array(
            [
                self.sim.data.qpos[self.joints[k].start - 1 : self.joints[k].stop - 1]
                for k in self.moving
            ]
        )

    def fingers(self):
        code = 0
        for c in self.sim.data.contact:
            if c.efc_address < 0:
                continue
            touch = self.parts[c.geom1] | self.parts[c.geom2]
            if touch & 4:
                code |= touch
        return (code & np.array([1, 2])) != 0

    def step(self, action):
        assert np.isfinite(action).all() and np.shape(action) == (7,)
        obs = self.environment.step(action.copy())[0]
        self.n += 1
        assert abs(float(self.sim.data.time) - self.start_sec - self.n / HZ) < 1e-6
        flags = self.status()
        assert self.environment.check_success() == flags[self.origin]
        touch = self.fingers()
        xyz = self.xyz()
        self.contact |= touch
        self.lifted |= touch & (xyz[:, 2] - self.pos[:, 2] >= 0.025)
        self.first[(self.first < 0) & flags] = self.n
        self.records.append((xyz, touch, flags))
        stable = np.zeros(len(GOALS), dtype=bool)
        if len(self.records) == WINDOW and np.any(flags):
            points, contacts, goals = map(np.asarray, zip(*self.records, strict=True))
            # Require the last ten frames to be released and the last frame inside.
            motion = np.linalg.norm(points - points[-1:], axis=-1).max(axis=0)
            still = self.lifted & (~np.any(contacts, axis=0)) & (motion <= 0.010)
            stable = flags & (goals.sum(0) >= 9) & still[[0, 0, 0, 1, 1]]
            self.end[(self.end < 0) & stable] = self.n
        sample = np.r_[touch, self.lifted, flags, stable].astype("u1")
        return obs, sample

    def outcome(self):
        return {
            "contact": self.contact.tolist(),
            "lift": self.lifted.tolist(),
            "first": self.first.tolist(),
            "stable": self.end.tolist(),
            "steps": self.n,
        }

    def close(self):
        self.environment.close()


if __name__ == "__main__":
    from time import perf_counter

    out = Path("pilotstart.npz")
    scene = Table()
    try:
        initial = np.stack([scene.train_start(i) for i in range(8)])
        np.testing.assert_array_equal(
            initial, np.stack([scene.train_start(i) for i in range(8)])
        )
        assert len(set(map(frozen, initial))) == len(initial)
        for x in list(initial[:2]) + [scene.original[0]]:
            obs = scene.reset(x)
            front = camera(obs, "")["front"]
            hand = camera(obs, "")["hand"]
            ts = []
            for _ in range(25):
                t = perf_counter()
                obs, _ = scene.step(NEUTRAL)
                ts.append(perf_counter() - t)
            print(
                frozen(x)[:9],
                front.shape,
                hand.round(3),
                scene.outcome(),
                np.round(1000 * np.quantile(ts, [0.1, 0.5, 0.95]), 2),
            )
        np.savez(out, initial=initial)
    finally:
        scene.close()
