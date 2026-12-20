"""Replay only up to a common handoff. No actuator overrides or ground-truth feedback after it."""

import argparse
import json
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from contact import free_joints
from coverage_colors import linear
from grip_grid import physical
from tail_goals import finger_contact, restore, touches
from touch_replay import instruments
from world import initialize, make_env, state, views


def handoff(base, i, lead):
    stem = f"{i:03d}"
    with np.load(base / "input/pairs" / (stem + ".npz"), allow_pickle=False) as z:
        a = z["a1"]
        release, close, final = np.flatnonzero(np.diff((a[:, 6] > 0).astype(int))) + 1
        tick = int(close - lead)
        assert release + 10 < tick < close < final and a[tick - 1, 6] < 0
        past = a[tick - 10 : tick].copy()
    with np.load(base / "demos" / stem / "demogo/sim.npz", allow_pickle=False) as z:
        assert float(z["dt"]) == 0.02
        return tick, z["motion"][tick * 5].copy(), z["poses"][tick - 1].copy(), past


def score(env, path, row):
    # All measurements below happen after execution.
    one = physical(env, row["object"], path)
    two = physical(env, row["target"], path)
    pos = free_joints(env)[row["target"] + "_joint0"]
    dz = path[:, pos][:, 2] - path[0, pos][2]
    seen = False
    lift = False
    for k, s in enumerate(path):
        restore(env, s)
        c = touches(env, row["target"])
        held = finger_contact(c)
        seen |= held
        lift |= held and "floor" not in c and dz[k] >= 0.020
    return {
        "first": one["outcome"] == "out",
        "second": two["outcome"] == "in",
        "seen": bool(seen),
        "lift": bool(lift),
    }


class Scene:
    def __init__(self, row, base, lead):
        self.row = row
        self.tick, self.home, self.previous, self.past = handoff(base, row["i"], lead)
        self.env = env = make_env(row["task"], 10, True)
        assert float(env.sim.model.opt.timestep) == 0.002
        self.bits = instruments(env)
        self.pos = free_joints(env)[row["target"] + "_joint0"]

    def mask(self):
        b = 0
        for c in self.env.sim.data.contact:
            if c.efc_address >= 0:
                b |= self.bits[c.geom1][c.geom2]
        return b

    def observation(self, obs):
        return (
            views(obs)[::-1].copy().tobytes(),
            state(obs).copy(),
            self.env.get_sim_state().copy(),
        )

    def start(self, shift):
        self.env.seed(2026)
        self.env.reset()
        initial = self.home.copy()
        delta = np.asarray(shift, dtype=float)
        initial[self.pos][:2] += delta / 1000
        obs = initialize(self.env, initial, self.past)
        np.testing.assert_allclose(self.env.get_sim_state(), initial, rtol=0, atol=1e-9)
        blocked = bool(touches(self.env, self.row["target"]) - {"floor"})
        self.path = [self.env.get_sim_state().copy()]
        return (
            self.tick,
            self.previous,
            self.past[-1],
            self.mask(),
            blocked,
            *self.observation(obs),
        )

    def advance(self, command):
        env = self.env
        action = np.asarray(command, dtype=float).copy()
        assert (
            action.shape == (7,)
            and np.isfinite(action).all()
            and np.max(np.abs(action)) <= 1.0
        )
        step = env.sim.step
        bits = []

        def watch(*args, **kwargs):
            out = step(*args, **kwargs)
            bits.append(self.mask())
            return out

        env.sim.step = watch
        try:
            obs, *_ = env.step(action)
        finally:
            env.sim.step = step
        assert len(bits) == 50
        raw, pose, s = self.observation(obs)
        self.path.append(s)
        return raw, pose, s, bytes(bits)


def worker(c, base, lead):
    linear()
    rows = {r["i"]: r for r in json.loads((base / "input/pairs.json").read_text())}
    scene = None
    try:
        while True:
            p, *args = c.recv()
            if p == "exit":
                return
            if p == "start":
                i, shift = args
                if scene is None or scene.row["i"] != i:
                    if scene is not None:
                        scene.env.close()
                        scene = None
                    scene = Scene(rows[i], base, lead)
                c.send(scene.start(shift))
            elif p == "act":
                c.send(scene.advance(args[0]))
            elif p == "score":
                assert len(scene.path) == 61
                c.send(score(scene.env, np.array(scene.path), scene.row))
            else:
                raise ValueError(p)
    finally:
        if scene is not None:
            scene.env.close()
        c.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("sock", type=int)
    p.add_argument("base", type=Path)
    p.add_argument("lead", type=int)
    a = p.parse_args()
    worker(Connection(a.sock), a.base, a.lead)
