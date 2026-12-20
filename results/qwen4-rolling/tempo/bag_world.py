"""The common LIBERO Living Room 2 grocery scene for a language-and-motion transfer study.

Object names, contacts, and native predicates are part of the evaluator.
At test time the policy observes the two camera views and hand readings only.
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from scene import HZ, NEUTRAL, WINDOW, Table, frozen

PRODUCTS = (
    "alphabet_soup",
    "cream_cheese",
    "tomato_sauce",
    "ketchup",
    "orange_juice",
    "milk",
    "butter",
)
LABELS = tuple(v.replace("_", " ") for v in PRODUCTS)
PROMPTS = tuple("pick up the " + v + " and put it in the basket" for v in LABELS)
N = len(PRODUCTS)
BASKET = "basket_1_contain_region"


def official(suite, index):
    import torch

    with torch.serialization.safe_globals(
        [
            (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
            type(np.dtype(np.float64)),
        ]
    ):
        a = suite.get_task_init_states(index)
    assert len(a) == 50 and np.isfinite(a).all()
    return a


def setup(width=256, render=False, mode="soup"):
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    cases = {}
    for i in range(suite.n_tasks):
        name = suite.get_task(i).name
        if name.startswith("LIVING_ROOM_SCENE2"):
            cases["butter" if "butter" in name else "soup"] = i
    assert len(cases) == 2
    paths = {k: Path(suite.get_task_bddl_file_path(j)) for k, j in cases.items()}
    env = ControlEnv(
        bddl_file_name=str(paths[mode]),
        camera_heights=width,
        camera_widths=width,
        has_renderer=False,
        has_offscreen_renderer=render,
        use_camera_obs=render,
        render_gpu_device_id=-1,
        control_freq=HZ,
        hard_reset=False,
        ignore_done=True,
        horizon=10000,
    )
    env.seed(0)
    env.reset()
    return env, suite, cases


def names(raw):
    return [z[1] for z in raw]


class Basket(Table):
    def __init__(self, render=True, mode="soup", size=256):
        e, suite, cases = setup(size, render, mode)
        self.environment = e
        self.official = {k: official(suite, j) for k, j in cases.items()}
        self.sim = e.sim
        assert abs(e.env.model_timestep - 0.002) < 1e-12
        self.moving = tuple(k + "_1" for k in PRODUCTS)
        self.movables = (*self.moving, "basket_1")
        self.joints = {}
        m = self.sim.model
        for name in self.movables:
            start, end = m.get_joint_qpos_addr(name + "_joint0")
            assert end - start == 7
            self.joints[name] = slice(start + 1, start + 4)
        self.goals = [("in", k, BASKET) for k in self.moving]
        self.source = [tuple(v) for v in e.env.parsed_problem["goal_state"]]
        self.origin = [self.goals.index(v) for v in self.source]
        assert self.origin == ([0, 2] if mode == "soup" else [1, 6])
        self.geoms = [m.body_id2name(x) or "" for x in m.geom_bodyid]
        self.parts = np.zeros(len(self.geoms), dtype=np.int32)
        for i, k in enumerate(self.geoms):
            for j, obj in enumerate(self.moving):
                if k == obj + "_main":
                    self.parts[i] = 1 << j
            if "gripper" in k or "finger" in k:
                self.parts[i] = 1 << N
        assert set(self.parts) == {0, *[1 << j for j in range(N + 1)]}, set(self.geoms)

    def reset(self, init):
        self.prime(20261220)
        self.environment.robots[0].gripper.current_action = np.zeros(2)
        obs = self.environment.set_init_state(np.asarray(init).copy())
        for _ in range(10):
            obs = self.environment.step(NEUTRAL.copy())[0]
        self.pos = self.xyz()
        # A few tall objects bounce during the ten official warm-up ticks.
        # Compare against the last free pose before first grasp, not a bounce.
        self.before_touch = self.pos.copy()
        self.records = deque(maxlen=WINDOW)
        self.n = 0
        self.contact = np.zeros(N, dtype=bool)
        self.lifted = np.zeros(N, dtype=bool)
        self.first = np.full(N, -1, dtype=int)
        self.end = self.first.copy()
        self.latest = np.zeros(N, dtype=bool)
        self.hits = np.zeros(N, dtype=bool)
        assert not np.any(self.status())
        self.start_sec = float(self.sim.data.time)
        return obs

    def fingers(self):
        code = 0
        for c in self.sim.data.contact:
            if c.efc_address < 0:
                continue
            flag = self.parts[c.geom1] | self.parts[c.geom2]
            if flag & (1 << N):
                code |= flag
        return code & (1 << np.arange(N)) != 0

    def step(self, u):
        assert np.isfinite(u).all() and np.shape(u) == (7,)
        obs = self.environment.step(u.copy())[0]
        self.n += 1
        assert abs(self.sim.data.time - self.start_sec - self.n / HZ) < 1e-6
        touch = self.fingers()
        xyz = self.xyz()
        self.contact |= touch
        self.before_touch[~self.contact] = xyz[~self.contact]
        self.lifted |= touch & (xyz[:, 2] - self.before_touch[:, 2] >= 0.025)
        flags = self.status()
        assert self.environment.check_success() == bool(np.all(flags[self.origin]))
        self.hits = flags
        self.first[(self.first < 0) & flags] = self.n
        self.records.append((xyz, touch, flags))
        self.latest = np.zeros(N, dtype=bool)
        if len(self.records) == WINDOW and np.any(flags):
            points, grips, records = map(np.asarray, zip(*self.records, strict=True))
            motion = np.linalg.norm(points - points[-1:], axis=-1).max(axis=0)
            self.latest = (
                flags
                & (records.sum(0) >= 9)
                & self.lifted
                & ~grips.any(0)
                & (motion <= 0.010)
            )
            self.end[(self.end < 0) & self.latest] = self.n
        return obs, np.r_[touch, self.lifted, flags, self.latest].astype("u1")

    def done(self, targets):
        return bool(
            self.latest[list(targets)].all() and self.hits.sum() == len(targets)
        )


def verify(a):
    t = Basket(render=a.render)
    try:
        print(t.joints, t.origin, flush=True)
        for j in (a.start, a.start + 1):
            v = t.train_start(j)
            np.testing.assert_array_equal(v, t.train_start(j))
            q = t.reset(v)
            print("train", j, len(v), frozen(v)[:16], t.pos.round(3), flush=True)
            for _ in range(4):
                q, _ = t.step(NEUTRAL)
            if a.render:
                print(q["agentview_image"].shape)
        for group, all_states in t.official.items():
            t.reset(all_states[0])
            print(group, all_states.shape)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--render", action="store_true")
    p.add_argument("--start", type=int, default=21100)
    verify(p.parse_args())
