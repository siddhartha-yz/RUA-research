"""Evaluation only. At a fixed physical tick, translate one item, without telling any policy.

The first updated observation arrives only after a regular physics step.
No camera refresh, event, queue reset, velocity change or delay is injected into the actor.
Both the stationary and shifted worlds run the same forward dynamics call.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from bag_world import Basket, N
from pose import varying
from scene import NEUTRAL, frozen


def xy(direction, millimetres=30):
    assert direction in range(-1, 8)
    if direction == -1:
        return np.zeros(2)
    a = np.pi * direction / 4
    return millimetres / 1000 * np.array([np.cos(a), np.sin(a)]).round(13)


class Slip(Basket):
    def choose(self, item, when, direction, mm=30):
        assert item in range(N) and when > 0
        self.event = (item, when, direction, mm)
        self.entry = None

    def shift(self, item, offset):
        i = self.joints[self.moving[item]].start - 1
        old = self.sim.data.qpos[i : i + 3].copy()
        self.sim.data.qpos[i : i + 2] += offset
        self.sim.forward()
        now = self.sim.data.qpos[i : i + 3]
        assert np.max(np.abs((now - old) - np.r_[offset, 0])) < 1e-12
        collision = set()
        bit = 1 << item
        for c in self.sim.data.contact:
            if c.efc_address < 0 or c.dist > 0:
                continue
            mask = self.parts[c.geom1] | self.parts[c.geom2]
            if mask & bit and mask != bit:
                collision.add(int(mask & ~bit))
        return {
            "overlap": sorted(collision),
            "before": np.round(old, 7).tolist(),
            "after": np.round(now, 7).tolist(),
            "contact": bool(self.contact[item]),
            "lift": bool(self.lifted[item]),
        }

    def step(self, u):
        if getattr(self, "event", None) and self.n == self.event[1]:
            item, when, direction, mm = self.event
            assert self.entry is None
            self.entry = self.shift(item, xy(direction, mm))
            self.entry.update(item=item, tick=when, direction=direction, mm=mm)
        return super().step(u)


def initial(t, layout):
    return varying(t.train_start(layout), layout, 0.020, 72981)


def check(t, init, item, when, angles, mm):
    # Pre-screen geometry in a separate scene, with a motionless gripper.
    # All directions share the same state. No learned model is run.
    t.event = None
    t.reset(init)
    for _ in range(when):
        t.step(NEUTRAL.copy())
    now = t.snapshot()
    result = {}
    for a in angles:
        t.sim.data.qpos[:] = now[1 : 1 + len(t.sim.data.qpos)]
        row = t.shift(item, xy(a, mm))
        assert not row["contact"] and not row["lift"]
        result[a] = row["overlap"]
    return {
        "init": frozen(init)[:16],
        "start": frozen(now)[:16],
        "at": when,
        "item": item,
        "mm": mm,
        "hits": result,
    }


def run(a):
    t = Slip(False)
    try:
        for k in range(a.start, a.start + a.count):
            if (k - a.start) % a.workers != a.rank:
                continue
            f = a.directory / (str(k) + ".json")
            if f.exists():
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            x = initial(t, k)
            r = {str(w): check(t, x, a.item, w, list(range(8)), a.mm) for w in a.when}
            out = {"layout": k, "probes": r}
            f.with_suffix(".tmp").write_text(json.dumps(out) + "\n")
            f.with_suffix(".tmp").replace(f)
            print(k, [v["hits"] for v in r.values()], flush=True)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--start", type=int, default=27000)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--item", type=int, default=6)
    p.add_argument("--when", type=int, nargs="+", default=[24, 32])
    p.add_argument("--mm", type=int, default=30)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
