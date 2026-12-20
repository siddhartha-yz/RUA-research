"""Collect π0.5 teacher traces for distillation. No paused rollout is counted as real time."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scene import STOCK, Table, camera, frozen
from wire import pi


def setup(p):
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--labels", default="01234")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--keep-failures", action="store_true")
    return p


def store(path, row, z):
    path.parent.mkdir(parents=True, exist_ok=True)
    if z is not None:
        q = path.with_suffix(".partial.npz")
        np.savez(q, **z)
        q.replace(path.with_suffix(".npz"))
    q = path.with_suffix(".partial.json")
    q.write_text(json.dumps(row, allow_nan=False, sort_keys=True))
    q.replace(path.with_suffix(".json"))


def pixels(obs):
    # 128 square, two cameras. Keep the same pixel orientation as openpi.
    img = np.stack(
        (
            obs["agentview_image"][::-1, ::-1],
            obs["robot0_eye_in_hand_image"][::-1, ::-1],
        )
    )
    z = img.astype(np.uint16)
    return (
        (z[:, ::2, ::2] + z[:, 1::2, ::2] + z[:, ::2, 1::2] + z[:, 1::2, 1::2] + 2) // 4
    ).astype("u1")


class Trace:
    def __init__(self, t, idx, label, spread, save=True):
        self.t = t
        self.i = idx
        self.y = label
        self.prompt = STOCK[label]
        self.init = t.train_start(idx, spread)
        self.obs = t.reset(self.init)
        self.base = t.snapshot()
        self.start = frozen(self.obs["agentview_image"])
        self.images = []
        self.poses = []
        self.phys = [self.base]
        self.cmd = []
        self.scores = []
        self.plans = []
        self.done = False
        self.save = save
        self.timing = []

    def view(self):
        return camera(self.obs, self.prompt)

    def play(self, plan, ms):
        if self.done:
            return
        self.plans.append(plan)
        self.timing.append(ms)
        for act in plan:
            if self.save:
                self.images.append(pixels(self.obs))
            self.poses.append(self.view()["hand"])
            self.cmd.append(act)
            self.obs, f = self.t.step(act)
            self.phys.append(self.t.snapshot())
            self.scores.append(f)
            if (self.t.end >= 0).any():
                self.done = True
                return

    def export(self, keep):
        success = bool(self.t.end[self.y] > 0)
        row = dict(
            idx=self.i,
            label=self.y,
            success=success,
            initial=frozen(self.init),
            start=frozen(self.base),
            image=self.start,
            **self.t.outcome(),
            ms=np.round(self.timing, 3).tolist(),
        )
        data = None
        if keep or success:
            data = {
                "init": self.init,
                "rgb": self.images,
                "hand": self.poses,
                "states": self.phys,
                "actions": self.cmd,
                "checks": self.scores,
                "plans": self.plans,
            }
        return row, data


def main(a, table_factory=Table):
    world = []
    worker = pi(a.steps, a.chunk, a.batch)
    try:
        print(worker.meta, flush=True)
        jobs = [
            (i, int(y)) for i in range(a.start, a.start + a.count) for y in a.labels
        ]
        jobs = [(i, y) for k, (i, y) in enumerate(jobs) if k % a.workers == a.rank]
        for _ in range(a.batch):
            world.append(table_factory())
        print("environments", len(world), flush=True)
        for k in range(0, len(jobs), a.batch):
            part = jobs[k : k + a.batch]
            paths = [a.out / f"{i:05d}/{y}" for i, y in part]
            if all(f.with_suffix(".json").exists() for f in paths):
                continue
            batch = [Trace(world[j], i, y, a.spread) for j, (i, y) in enumerate(part)]
            stamp = time.perf_counter()
            seed = 11171 + part[0][0] * 37
            for tick in range(0, a.max_steps, a.chunk):
                x = [b.view() for b in batch]
                assert len(x) <= a.batch
                worker.send(
                    x + [x[-1]] * (a.batch - len(x)), seed if tick == 0 else None
                )
                u, t = worker.get()
                ms = float(t[-1] - t[0]) / 1e6
                for b, z in zip(batch, u[: len(x)], strict=True):
                    b.play(z, ms)
                if all(b.done for b in batch):
                    break
            for path, b in zip(paths, batch, strict=True):
                row, fields = b.export(a.keep_failures)
                row.update(
                    batch=a.batch,
                    spread=a.spread,
                    seed=seed,
                    ode=a.steps,
                    chunk=a.chunk,
                )
                if hasattr(a, "sigma"):
                    row.update(arm_sigma=a.sigma, arm_salt=a.salt)
                store(path, row, fields)
                print(
                    row["idx"],
                    row["label"],
                    int(row["success"]),
                    row["steps"],
                    row["lift"],
                    row["first"],
                    row["stable"],
                    round(float(np.median(row["ms"])), 1),
                    round(time.perf_counter() - stamp, 2),
                    flush=True,
                )
    finally:
        worker.close()
        for t in world:
            t.close()


if __name__ == "__main__":
    main(setup(argparse.ArgumentParser()).parse_args())
