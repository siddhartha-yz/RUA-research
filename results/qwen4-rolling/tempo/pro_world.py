"""Official LIBERO-PRO task files in the standard LIBERO simulator used by this project.

For compatibility we require identical object and fixture names. No geometry or
poses from this evaluator are passed to the actor. Additional predicates on the
unchanged table are diagnostic, the native one is checked after every step.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from pro_source import starts, validate
from scene import BOTTLE, BOWL, GOALS, HZ, PLATE, RACK, STOVE, WINDOW, Table, frozen

TARGETS = (*GOALS, (BOTTLE, PLATE), (BOTTLE, STOVE), (BOWL, RACK))
OBJECT_ID = np.asarray([int(a == BOTTLE) for a, b in TARGETS])
SITE_ID = np.asarray([0, 1, 2, 3, 2, 0, 1, 3])
KEY = "f7d6bfa034b46e96c0a39e565851f71de8be8f9718588faa11d696fbd3fa5ee0"


def records(spec=Path("pro-spec.json")):
    validate(spec, KEY)
    cases = json.loads(spec.read_bytes())["cases"]
    if not all(k.startswith("libero_goal_") for k in cases):
        raise ValueError()
    return {k.removeprefix("libero_goal_"): v for k, v in cases.items()}


class Pro(Table):
    def __init__(self, record, root=Path("pro"), render=True, size=256):
        from libero.libero.envs.env_wrapper import ControlEnv

        meta = record["meta"]
        path = root / meta["bddl_loaded"]
        validate(path, meta["bddl_loaded_sha256"])
        (language,) = re.findall(
            r"\(:language\s+([^)]*)\)", path.read_text(), flags=re.IGNORECASE
        )
        self.instruction = meta["instruction"]
        assert " ".join(language.lower().split()) == self.instruction.lower()
        self.original = starts(root, record)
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
        e.seed(meta["seed"])
        e.reset()
        self.sim = e.sim
        assert abs(e.env.model_timestep - 0.002) < 1e-12
        self.goals = [("on", a, b) for a, b in TARGETS]
        assert all(x in e.env.object_states_dict for pair in TARGETS for x in pair)
        (goal,) = e.env.parsed_problem["goal_state"]
        self.origin = self.goals.index(tuple(goal))
        self.movables = (BOWL, BOTTLE, PLATE, "cream_cheese_1")
        self.moving = (BOWL, BOTTLE)
        m = self.sim.model
        self.joints = {}
        for name in self.movables:
            start, end = m.get_joint_qpos_addr(name + "_joint0")
            assert end - start == 7
            self.joints[name] = slice(1 + start, 1 + start + 3)
        assert [self.joints[k].start for k in self.movables] == [10, 24, 31, 17]
        self.geoms = np.array([m.body_id2name(body) or "" for body in m.geom_bodyid])
        self.parts = np.array(
            [
                (s == BOWL + "_main")
                + 2 * (s == BOTTLE + "_main")
                + 4 * int("gripper" in s or "finger" in s)
                for s in self.geoms
            ]
        )
        assert set(np.unique(self.parts)) == {0, 1, 2, 4}

    def reset(self, init):
        obs = super().reset(init)
        self.first = np.full(len(TARGETS), -1, dtype=int)
        self.end = self.first.copy()
        return obs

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
        stable = np.zeros(len(TARGETS), dtype=bool)
        if len(self.records) == WINDOW and flags.any():
            points, contacts, targets = map(np.asarray, zip(*self.records, strict=True))
            delta = np.linalg.norm(points - points[-1:], axis=-1).max(axis=0)
            released = self.lifted & (~contacts.any(0)) & (delta <= 0.010)
            stable = flags & (targets.sum(0) >= 9) & released[OBJECT_ID]
            self.end[(self.end < 0) & stable] = self.n
        return obs, np.r_[touch, self.lifted, flags, stable].astype("u1")


def verify(a):
    book = records()
    for k, record in sorted(book.items()):
        if not (k.startswith(("lan/", "swap/")) or k == "task/8"):
            continue
        table = Pro(record, a.assets, False)
        try:
            init = []
            for _case, x in enumerate(table.original[: a.count]):
                table.reset(x)
                np.testing.assert_array_equal(
                    table.snapshot()[1:8], table.sim.data.qpos[:7]
                )
                init.append(frozen(table.snapshot()))
                for _ in range(3):
                    table.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
            assert len(set(init)) == len(init)
            print(
                k,
                table.origin,
                len(init),
                hashlib.sha256(" ".join(init).encode()).hexdigest()[:12],
                flush=True,
            )
        finally:
            table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, default=Path("pro"))
    p.add_argument("--count", type=int, default=10)
    verify(p.parse_args())
