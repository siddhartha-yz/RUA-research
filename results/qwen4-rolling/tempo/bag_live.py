"""Unpaused two-object trials. A single learned policy attends to two ordered
language vectors using images and arm history. No action primitives, phase
detector, evaluator feedback or textual answers in the policy loop.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from act import open_actor
from bag_eval import outcome
from bag_model import Arm, intent
from bag_signal import Slots
from bag_world import Basket
from clockwork import NOW, TICK, Baseline, cap, imagehash, sleep_until
from demos import pixels, store
from joint import Shared, Stream
from pose import varying
from scene import NEUTRAL, frozen
from wire import Remote, pi


class Messages(Stream):
    def __init__(self, path):
        self.remote = Remote(
            "bag_stream.py",
            ["--slots", path],
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False

    def send(self, obs, text, effort, max_tokens):
        assert not self.live and not self.pipe.poll(0)
        self.live = True
        self.pipe.send((np.concatenate(pixels(obs), axis=1), text, max_tokens))


class Reach(Shared):
    def before(self, seed):
        self.arm = Arm()
        super().before(seed)
        if self.mode == "target":
            self.language = self.given.copy()
            self.ref = -2

    def inputs(self, t, clock, drain=False):
        if self.mode == "target":
            return
        for event in self.stream.read(drain):
            if event[0] == "end":
                self.meta = event[1]
                continue
            stage, ts, n, h, early = event
            assert h.shape == (2, self.readout.width)
            v, gap = self.readout(h[0], h[1] if stage == "both" else None, early)
            active = (
                stage == "both" or (self.mode != "wait" and gap >= self.minimum)
            ) and not drain
            if self.events:
                assert self.events[0]["stage"] == "front" and stage == "both"
                np.testing.assert_array_equal(self.h[0][0], h[0])
            self.events.append(
                {
                    "stage": stage,
                    "tick": t,
                    "token": n,
                    "short": early,
                    "ms": cap(ts - clock),
                    "received": cap(NOW() - clock),
                    "value": v.tolist(),
                    "margin": round(gap, 6),
                    "active": active,
                }
            )
            self.h.append(h)
            if active:
                self.ref = len(self.h) - 1
                self.language = v
                self.out.clear()

    def action(self, t, obs, question, previous, clock):
        if t == 0 and self.mode != "target":
            self.stream.send(obs, question, None, self.limit)
        arm = self.arm.observe(obs, previous)
        self.inputs(t, clock)
        if self.motor.ready():
            self.receive(t)
        if self.language is not None and not self.motor.busy and len(self.out) <= 1:
            self.pending = (t, self.ref, len(self.out))
            image = pixels(obs)
            self.motor.send(
                [(image, arm, self.language)], "begin" if not self.commands else None
            )
            if self.frames is not None:
                self.frames.append(image)
        if self.out:
            k, j, u = self.out.popleft()
            return u[:7], k, j
        return None, -1, -1

    def finish(self, t, ts):
        if self.motor.busy:
            self.receive(t)
        self.inputs(t, ts, True)
        if self.mode != "target":
            assert self.meta is not None and self.meta["effort"] == self.readout.effort
            for k in ("begin", "finished"):
                self.meta[k] = cap(self.meta[k] - ts)
        calls = np.asarray(self.commands, dtype=np.int64).reshape(-1, 9)
        calls[:, 5:] -= ts
        width = 8 if self.progress == "none" else 9
        plans = np.asarray(self.plans, dtype="f").reshape(-1, 8, width)
        assert np.all(plans[:, :, 7] == plans[:, :1, 7])
        extra = {}
        if width == 9:
            assert np.all(plans[:, :, 8] == plans[:, :1, 8])
            extra["attention"] = plans[:, 0, 7:]
        if self.frames is not None:
            assert len(self.frames) == len(calls)
            extra["motor_rgb"] = np.asarray(self.frames, dtype="u1").reshape(
                -1, 2, 128, 128, 3
            )
        return {
            "signals": self.events,
            "language": self.meta,
            "calls": len(calls),
            "model_ms": [cap(y - x) for x, y in calls[:, 6:8]],
            "alpha": [
                [int(c[0]), round(float(p[0, 7]), 5)]
                for c, p in zip(calls, plans, strict=True)
            ],
        }, {
            "plans": plans[:, :, :7],
            "calls": calls,
            "activations": np.asarray(self.h, dtype="f"),
            **extra,
        }


def trial(table, actor, init, targets, seed, text, limit):
    obs = table.reset(init)
    actor.before(seed)
    states = [table.snapshot()]
    trace, checks, commands, images = [], [], [], []
    prev = NEUTRAL.copy()
    first = imagehash(obs)
    origin = NOW()
    for i in range(limit):
        start = NOW()
        if start - origin >= limit * TICK:
            break
        u, call, offset = actor.action(i, obs, text, prev, origin)
        if u is None:
            assert call < 0
            u = NEUTRAL.copy()
            u[-1] = prev[-1]
        due = NOW()
        prev = u.copy()
        images.append(imagehash(obs))
        obs, check = table.step(u)
        states.append(table.snapshot())
        checks.append(check)
        commands.append(u)
        physical = NOW()
        sleep_until(origin + (i + 1) * TICK)
        now = NOW()
        trace.append(
            [
                call,
                offset,
                start - origin,
                due - origin,
                physical - origin,
                now - origin,
            ]
        )
        if table.done(targets) or now - origin >= limit * TICK:
            break
    end = NOW()
    n = len(commands)
    model, data = actor.finish(n, origin)
    r = outcome(table, targets)
    assert len(commands) == r["steps"] and images[0] == first
    a = np.asarray(trace, dtype=np.int64)
    move = np.flatnonzero(np.any(np.abs(np.asarray(commands)[:, :6]) > 1e-5, axis=1))
    flags = np.asarray(checks)[:, 14:21].astype(bool)
    ever = np.flatnonzero(flags[:, targets].all(axis=1))
    r.update(
        **model,
        first_ms=cap(a[move[0], 3]) if len(move) else None,
        elapsed_ms=cap(end - origin),
        begin=0,
        limit=limit,
        seed=seed,
        initial=frozen(init),
        start=frozen(states[0]),
        image=first,
        on_time=r["success"] and end - origin <= limit * TICK,
        first_joint=int(ever[0]) + 1 if len(ever) else None,
        first_joint_ms=cap(a[ever[0], 5]) if len(ever) else None,
        overruns=int(np.sum(a[:, 4] > np.arange(1, n + 1) * TICK)),
        max_late_ms=cap((a[:, 3] - np.arange(n) * TICK).max()),
        idle=int(np.sum(a[:, 0] < 0)),
    )
    r.setdefault("alpha", [])
    return r, dict(
        **data,
        init=init,
        states=states,
        actions=commands,
        checks=checks,
        images=images,
        trace=a,
    )


def run(a):
    rows = json.loads(a.tasks.read_bytes())
    modes = a.modes.split(",")
    assert a.locked or all(r["split"] == "dev" for r in rows)
    native = not a.weights
    assert set(modes) <= (
        {"raw", "direct"} if native else {"run", "wait", "direct", "target"}
    )
    if native:
        assert os.getenv("OPENPI_LIBERO") and not a.slots
    tasks = [
        (m, r) for r in rows if a.start <= r["case"] < a.start + a.count for m in modes
    ]
    assert tasks
    random.Random(308591).shuffle(tasks)
    table = motor = worker = None
    readout = None
    try:
        if native:
            worker = pi(a.steps, 10)
            name = "openpi"
        else:
            if a.slots:
                readout = Slots(a.slots)
                worker = Messages(a.slots)
                name = "ora" if readout.width == 4096 else "qwen4"
            else:
                assert modes == ["target"]

                class Constant:
                    live = False

                worker = Constant()
                name = "given"
            motor = open_actor(a.weights, a.progress)
            assert motor.meta["condition_width"] == 12
        table = Basket(mode=a.world)
        for i, (mode, q) in enumerate(tasks):
            items = list(map(int, q["code"]))
            key = q["layout"]
            folder = a.dest / mode / str(key) / str(q["pair"])
            if folder.with_suffix(".json").exists():
                continue
            if q["split"] == "official":
                assert q["world"] == a.world and items == table.origin
                init = table.official[a.world][q["index"]]
            else:
                init = varying(table.train_start(key), key, 0.02, 72981)
            text = q["direct"] if mode == "direct" else q["question"]
            if native:
                actor = Baseline(worker, "skip", 5)
            else:
                actor = Reach(worker, motor, readout, mode, a.chunk, True, a.limit)
                actor.progress = a.progress
                actor.minimum = a.minimum
                if mode == "target":
                    actor.given = intent(items)
                else:
                    worker.clear()
            r, z = trial(table, actor, init, items, 567013 + 7 * key, text, a.ticks)
            r.update(
                mode=mode,
                progress=a.progress,
                base=name,
                split=q["split"],
                case=q["case"],
                layout=key,
                pair=q["pair"],
                world=a.world,
                chunk=5 if native else a.chunk,
                minimum=a.minimum,
                label=q["code"],
                message=frozen(np.frombuffer(text.encode(), dtype="u1")),
            )
            if native and "adapter" in worker.meta:
                r["adapter"] = worker.meta["adapter"]
            store(folder, r, z)
            h = r.get("language") or {}
            print(
                i,
                mode,
                key,
                q["code"],
                int(r["on_time"]),
                r["steps"],
                r["ordered"],
                r["first_joint"],
                h.get("monitor", "-"),
                h.get("answer_at", "-"),
                flush=True,
            )
    finally:
        if table:
            table.close()
        if motor:
            motor.close()
        if worker and hasattr(worker, "close"):
            worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("tasks", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--progress", default="none", choices=("none", "watch", "carry", "leak")
    )
    p.add_argument("--slots", type=Path)
    p.add_argument("--world", choices=("soup", "butter"), default="soup")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--modes", default="run")
    p.add_argument("--limit", type=int, default=1536)
    p.add_argument("--ticks", type=int, default=520)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--minimum", type=float, default=0.0)
    p.add_argument("--locked", action="store_true")
    a = p.parse_args()
    assert 1 <= a.chunk <= 7
    run(a)
