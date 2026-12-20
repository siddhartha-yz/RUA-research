"""Training only. Redirect the actual reaching motion onto an existing demonstration.

The target reference has exactly the same reset as the old arm motion.
Its pose at the onset of the approach is a *goal* for feedback control.
No simulator state, object pose or pixels are copied out of the reference.
All supervision comes from what the controller actually executes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from act import Infer, form
from bag_link import Follow, command, pose
from demos import store
from rebranch import proposal
from scene import NEUTRAL, Table, frozen
from student import known


class Rejoin(Follow):
    def __init__(self, world, init, plan, poses, settle):
        self.t = world
        self.obs = world.reset(init)
        self.initial = init
        self.states = [world.snapshot()]
        self.joint, self.actions, self.rgb, self.checks = [], [], [], []
        self.record = True
        for v in plan:
            self.step(v)
        np.testing.assert_array_equal(self.states, poses)
        idle = np.r_[NEUTRAL[:6], plan[-1, -1]]
        for _ in range(settle):
            self.step(idle)
        self.begin = world.n
        assert not np.any(world.end > 0)

    def intercept(self):
        target = self.h[self.grasp, 2] + 0.075
        steps = np.flatnonzero(
            (self.h[: self.grasp, 2] >= target)
            & (np.arange(self.grasp) <= self.grasp - 7)
        )
        return int(steps[-1]) if len(steps) else max(2, self.grasp - 12)

    def bridge(self, ref, y, guide):
        with np.load(ref) as z:
            np.testing.assert_array_equal(self.initial, z["init"])
            self.u = z["actions"]
            self.h = z["hand"]
            self.grasp = int(np.flatnonzero(self.u[:, 6] > 0)[0])
        assert self.grasp > 4
        src, frames, err = self.match(np.r_[[50.0] * 3, [5.0] * 3], guide)
        deviation = []
        for i in range(src, len(self.u)):
            v = self.h[i]
            diff = command(v[:3], pose(v), self.hand())
            deviation.append(np.linalg.norm(diff[:3]))
            u = self.u[i].copy()
            u[:6] = (u[:6] + diff * np.r_[[35.0] * 3, [2.0] * 3]).clip(-1, 1)
            self.step(u)
            if self.t.end[y] > 0 or self.t.n >= 240:
                break
        for _ in range(22):
            if self.t.n >= 240 or self.t.end[y] > 0:
                break
            self.step(NEUTRAL)
        return {
            "connection": frames,
            "arrival_mm": round(1000 * np.linalg.norm(err[:3]), 3),
            "grasp_mm": round(
                1000 * float(deviation[min(len(deviation) - 1, self.grasp - src)]), 3
            ),
            "approach": src,
        }

    def follow(self, net, y):
        commands = []
        while self.t.n < 240 and self.t.end[y] < 0:
            if not commands:
                x, _ = form(self.obs, self.joint[-1], self.actions[-1], known(y))
                commands = list(net.predict(x)[:4])
            self.step(commands.pop(0))
        return {"connection": 0}

    def collect(self, y):
        ok = bool(self.t.end[y] > 0)
        k = self.begin
        row = dict(
            **self.t.outcome(),
            success=ok,
            at=k,
            goal=y,
            native=False,
            initial=frozen(self.initial),
            start=frozen(self.states[0]),
            prefix=frozen(np.asarray(self.states[: k + 1]))[:16],
            moved=np.max(np.array(self.checks[:k])[:, :4], axis=0).tolist(),
        )
        data = {
            "states": self.states,
            "actions": self.actions,
            "init": self.initial,
            "checks": self.checks,
        }
        if ok:
            data.update(rgb=self.rgb, hand=self.joint)
        return row, data


def runs(a):
    refs = {}
    for root in a.inputs:
        for name, start, n in (("teach", 50, a.nominal), ("jitter", 200, a.jitter)):
            for i in range(start, start + n):
                path = root / name / f"{i:05d}"
                r = {}
                for y in (0, 1, 2, 4):
                    if json.loads((path / f"{y}.json").read_bytes())["success"]:
                        r[y] = path / f"{y}.npz"
                if len(r) < 4:
                    continue
                for route in sorted((root / "routes" / f"{i:05d}").glob("[0-9].json")):
                    record = json.loads(route.read_bytes())
                    if record["success"] and record["index"] < 3:
                        assert 3 not in r and record["upright"] and record["render"]
                        r[3] = route.with_suffix(".npz")
                refs[root, i] = r
    keep = [k for k, r in refs.items() if len(r) == 5]
    assert keep
    rng = np.random.default_rng(a.salt)
    queue = []
    while len(queue) < a.offset + a.count:
        queue.extend(rng.permutation(len(keep)).tolist())
    for pos in range(a.offset, a.offset + a.count):
        if pos % a.workers != a.rank:
            continue
        root, idx = keep[queue[pos]]
        j = a.start + pos
        gen = np.random.default_rng(a.salt + j)
        mode = str(gen.choice(["bowl", "wine"]))
        arrive = int(gen.choice(a.arrive))
        pause = int(gen.choice(a.pause))
        guide = float(gen.uniform(0.032, 0.063))
        yield j, root, idx, refs[(root, idx)], mode, arrive, pause, guide


def train_demos(a):
    net = Infer(a.weights)
    t = Table()
    try:
        for j, root, idx, refs, mode, arrive, pause, guide in runs(a):
            folder = a.out / mode / f"t{arrive + pause}" / str(j)
            if all((folder / f"{y}.json").exists() for y in range(5)):
                continue
            with np.load(refs[0]) as z:
                init = z["init"]
            plan, poses = proposal(t, net, init, mode, arrive)
            pred = int(mode == "wine")
            sig = None
            for y in range(5):
                if (folder / f"{y}.json").exists():
                    continue
                trial = Rejoin(t, init, plan, poses, pause)
                change = pred != int(y >= 3)
                link = (
                    trial.bridge(refs[y], y, guide) if change else trial.follow(net, y)
                )
                row, z = trial.collect(y)
                row.update(
                    case=j,
                    seed=a.salt + j,
                    mode=mode,
                    ref=idx,
                    subset=a.inputs.index(root),
                    guide=guide,
                    motion=arrive,
                    settle=pause,
                    change=change,
                    **link,
                )
                if sig is None:
                    sig = row["prefix"]
                assert sig == row["prefix"]
                store(folder / str(y), row, z)
                print(
                    j,
                    mode,
                    arrive,
                    pause,
                    y,
                    int(change),
                    int(row["success"]),
                    int(row["lift"][pred]),
                    row["steps"],
                    link.get("grasp_mm"),
                    flush=True,
                )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--inputs", type=Path, nargs="+", default=[Path("."), Path("diverse")]
    )
    p.add_argument("--nominal", type=int, default=96)
    p.add_argument("--jitter", type=int, default=180)
    p.add_argument("--start", type=int, default=16500)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--salt", type=int, default=20531703)
    p.add_argument(
        "--arrive",
        type=int,
        nargs="+",
        default=(10, 14, 18, 21, 24, 26, 28, 30, 31, 32, 33, 34, 36, 38),
    )
    p.add_argument("--pause", type=int, nargs="+", default=(0, 0, 0, 4, 6, 8, 10, 12))
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    train_demos(p.parse_args())
