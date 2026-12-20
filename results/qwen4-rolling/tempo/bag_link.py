"""Training data only. Physically connect two demonstrations from a common reset.

Reexecute the recorded first leg, approach a pose from the second, follow
a reference with pose-error feedback. There are no teleports and no object
modifications. Keep only actual successful trajectories for imitation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from bag_world import Basket
from demos import pixels, store
from scene import frozen
from scipy.spatial.transform import Rotation, Slerp


def read(p):
    return json.loads(p.with_suffix(".json").read_bytes())


def pose(r):
    return Rotation.from_quat(r[..., 3:7], scalar_first=False)


def delta(q, r):
    return (q * r.inv()).as_rotvec()


def command(goal, rot, actual):
    return np.concatenate((goal - actual[:3], delta(rot, pose(actual))))


def retarget(hand, actions, states, item, offset, zup):
    """Move the demonstrated release point in the basket. Training trajectories only."""
    goal = hand.copy()
    grip = np.flatnonzero(actions[:, 6] > 0)
    # A demonstration can close an empty hand again after releasing.
    # In that case align the shift to the first opening after grasp.
    stop = int(grip[-1]) + 1
    if stop == len(hand):
        opened = np.flatnonzero((actions[:, 6] <= 0) & (np.arange(len(hand)) > grip[0]))
        assert len(opened) > 0
        stop = int(opened[0])
    start = min(int(grip[0]) + 7, stop - 3)
    assert start < stop < len(hand)
    t = ((np.arange(len(hand)) - start) / max(1, stop - start - 7)).clip(0, 1)
    t = t * t * (3 - 2 * t)
    last = states[stop, 10:66].reshape(-1, 7)
    delta_xy = np.asarray(offset) - (last[item, :2] - last[-1, :2])
    goal[:, :2] += t[:, None] * delta_xy.clip(-0.07, 0.07)
    goal[:, 2] += t * zup
    return goal


class Follow:
    def __init__(self, world, left, right, names, offset=None, zup=0.0):
        a, b = names
        self.t = world
        self.names = [a, b]
        with np.load(left.with_suffix(".npz")) as z:
            self.initial = init = z["init"]
            obs = world.reset(init)
            all_states = [world.snapshot()]
            for u in z["actions"]:
                obs, _ = world.step(u)
                all_states.append(world.snapshot())
            np.testing.assert_array_equal(all_states, z["states"])
        self.obs = obs
        assert world.done([a])
        self.begin = world.n
        with np.load(right.with_suffix(".npz")) as z:
            np.testing.assert_array_equal(init, z["init"])
            self.h = z["hand"]
            self.u = z["actions"]
            if offset is not None:
                self.h = retarget(self.h, self.u, z["states"], b, offset, zup)
            self.grasp = int(np.flatnonzero(self.u[:, 6] > 0)[0])
        self.states = [world.snapshot()]
        self.checks = []
        self.rgb = []
        self.joint = []
        self.actions = []
        self.record = "agentview_image" in obs

    def hand(self):
        return np.r_[
            self.obs["robot0_eef_pos"],
            self.obs["robot0_eef_quat"],
            self.obs["robot0_gripper_qpos"],
        ]

    def step(self, u):
        self.joint.append(self.hand())
        if self.record:
            self.rgb.append(pixels(self.obs))
        self.actions.append(u.copy())
        self.obs, now = self.t.step(u)
        self.states.append(self.t.snapshot())
        self.checks.append(now)

    def intercept(self):
        # Find a pre-grasp approach pose, still high above the table.
        indices = np.flatnonzero(
            (self.h[: self.grasp, 2] > 0.63) & (np.arange(self.grasp) < self.grasp - 10)
        )
        return int(indices[-1]) if len(indices) else min(8, self.grasp - 3)

    def match(self, inv, loft):
        v0 = self.hand()
        src = self.intercept()
        vs = self.h[src]
        # Smooth start and landing, elevated between them.
        frames = max(21, int(np.ceil(1.55 * np.max(abs(vs[:3] - v0[:3])) / 0.012)))
        tau = np.linspace(0, 1, frames + 1)
        eased = tau * tau * (3 - 2 * tau)
        path = v0[:3] * (1 - eased[:, None]) + vs[:3] * eased[:, None]
        path[:, 2] += loft * np.sin(np.pi * tau)
        turn = Slerp([0, 1], pose(np.stack((v0, vs))))(eased)
        for i in range(1, frames + 1):
            ctrl = command(path[i], turn[i], self.hand()) * inv
            self.step(np.r_[np.clip(ctrl, -1, 1), -1.0])
        error = command(vs[:3], pose(vs), self.hand())
        return src, frames, error

    def play(self, a):
        src, frames, err = self.match(np.r_[[a.k] * 3, [a.r] * 3], a.raise_by)
        dist = []
        for i in range(src, len(self.u)):
            observed = self.hand()
            wanted = self.h[i]
            adjust = command(wanted[:3], pose(wanted), observed)
            dist.append(np.linalg.norm(adjust[:3]))
            u = self.u[i].copy()
            correction = adjust * np.r_[[a.gain] * 3, [a.rotate] * 3]
            u[:6] = (u[:6] + correction).clip(-1, 1)
            self.step(u)
            if self.t.done(self.names):
                break
        for _ in range(22):
            if self.t.done(self.names):
                break
            self.step(np.array([0.0] * 6 + [-1.0]))
        s = self.t
        row = {
            "targets": self.names,
            "seed": None,
            "success": s.done(self.names),
            "calls": 0,
            "start": frozen(self.states[0]),
            "begin": self.begin,
            "steps": s.n - self.begin,
            "total": s.n,
            "first": s.first.tolist(),
            "end": s.end.tolist(),
            "last": s.latest.tolist(),
            "lift": s.lifted.tolist(),
            "contact": s.contact.tolist(),
            "initial": frozen(self.initial),
            "bridge": frames,
            "source": src,
            "error_mm": round(1000 * np.linalg.norm(err[:3]), 3),
            "error_deg": round(float(np.rad2deg(np.linalg.norm(err[3:]))), 3),
            "grasp_error_mm": round(
                1000 * float(dist[min(len(dist) - 1, self.grasp - src)]), 3
            ),
            "gain": a.gain,
            "rotate": a.rotate,
            "k": a.k,
            "r": a.r,
            "clearance": a.raise_by,
            "render": self.record,
        }
        data = {"actions": self.actions, "states": self.states, "checks": self.checks}
        if self.record and row["success"]:
            data.update(rgb=self.rgb, hand=self.joint)
        return row, data


def available(a):
    edges = a.edges.split(",")
    assert len(edges) == len(set(edges))
    for j in range(a.start, a.start + a.count):
        good = {}
        for k in sorted(set("".join(edges))):
            f = a.root / "one" / str(j) / k
            if not f.with_suffix(".json").exists():
                if a.partial:
                    continue
                raise FileNotFoundError(f)
            if read(f)["success"]:
                good[k] = f
        for code in edges:
            x, y = code
            assert x != y and code not in ("02", "20", "16", "61")
            if x in good and y in good:
                yield j, code, good[x], good[y]


def run(a):
    t = Basket(render=a.render)
    try:
        for i, (j, code, left, right) in enumerate(available(a)):
            if i % a.workers != a.rank:
                continue
            f = a.dest / "two" / str(j) / code
            if f.with_suffix(".json").exists():
                v = read(f)
                assert (
                    v["render"] == a.render
                    and all(v[k] == getattr(a, k) for k in ("gain", "rotate", "k", "r"))
                    and v["clearance"] == a.raise_by
                )
                continue
            trial = Follow(t, left, right, list(map(int, code)))
            row, data = trial.play(a)
            row["j"] = j
            store(f, row, data)
            print(
                j,
                code,
                int(row["success"]),
                row["steps"],
                np.flatnonzero(row["lift"]).tolist(),
                row["error_mm"],
                row["error_deg"],
                row["grasp_error_mm"],
                flush=True,
            )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--start", type=int, default=21500)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--edges", default="01,06,10,12,21,26,60,62,04,50,45,54,15,56,42")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--render", action="store_true")
    p.add_argument("--k", type=float, default=50.0)
    p.add_argument("--r", type=float, default=5.0)
    p.add_argument("--raise-by", type=float, default=0.072)
    p.add_argument("--gain", type=float, default=35.0)
    p.add_argument("--rotate", type=float, default=2.0)
    run(p.parse_args())
