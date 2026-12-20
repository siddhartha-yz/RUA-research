"""Continuous control under fixed-rate visual sampling. No change event is sent to any policy."""

import argparse
import hashlib
import os
import random
from pathlib import Path

import numpy as np
from act import open_actor
from clockwork import NOW, Baseline, cap, destination, timed
from demos import store
from joint import Shared
from motor_map import Latent
from pose import varying
from pulse_task import Display, tasks
from scene import STOCK, frozen
from shine import Live
from wire import Remote, pi

SAMPLES = (0, 10, 20, 30, 40)
LANGUAGE = (
    "stream",
    "brief",
    "role",
    "stale",
    "movie",
    "wait",
    "still",
    "last",
    "off",
    "burst",
    "tape",
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


class Channel(Live):
    def __init__(self):
        self.remote = Remote(
            "pulse_client.py",
            [],
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False

    def send(self, obs, text, effort, max_tokens):
        assert not self.pipe.poll(0) and not self.live and not self.frames
        self.live = True
        self.pipe.send((self.picture(obs), text, self.mode, effort, max_tokens))

    def add(self, obs, n):
        assert self.live and len(self.frames) == n
        view = self.picture(obs)
        self.pipe.send((n, NOW(), view))


class Read:
    def __init__(self, high, off=None):
        self.high = Latent(high, factor=True)
        assert self.high.history == 16 and self.high.cut == 16
        self.width = self.high.width
        self.off = Latent(off, factor=True) if off else None
        if self.off:
            assert self.off.history == 1 and self.off.model_width * 2 == self.width

    def __call__(self, stage, h):
        if stage == "dest" and self.off:
            return self.off(stage, h[: self.off.width])
        return self.high(stage, h)


class Watching(Shared):
    def before(self, seed):
        super().before(seed)
        self.exposures = []

    def action(self, t, obs, question, previous, clock):
        if t in SAMPLES:
            self.exposures.append(cap(NOW() - clock))
            if t:
                self.stream.add(obs, SAMPLES.index(t))
        return super().action(t, obs, question, previous, clock)

    def accept(self, stage, score):
        return stage == "dest" or abs(score) >= self.minimum

    def finish(self, t, ts):
        meta, z = super().finish(t, ts)
        info = meta["language"]
        for rows, times in [
            (info["deliveries"], ("sent", "received")),
            (info["turns"], ("request", "first", "done", "notify", "interrupted")),
        ]:
            for r in rows:
                for key in times:
                    if r[key] is not None:
                        r[key] = cap(r[key] - ts)
        pics = self.stream.frames
        assert (
            len(pics) == len(self.exposures) == len(SAMPLES)
            and len(info["deliveries"]) == 4
        )
        assert all(
            v["stage"] != "dest" or v["ms"] >= self.exposures[-1]
            for v in meta["signals"]
        )
        info["samples"] = self.exposures
        meta["views"] = [frozen(k)[:16] for k in pics]
        z["samples"] = np.stack(pics)
        return meta, z


def run(a):
    models = a.weights is not None
    modes = a.modes.split(",")
    assert all(k in (LANGUAGE if models else ("raw", "direct")) for k in modes)
    assert a.split == "dev" or a.locked
    jobs = [
        (m, q)
        for q in tasks(a.split)
        if a.start <= q["case"] < a.start + a.count
        for m in modes
    ]
    assert jobs
    random.Random(354760).shuffle(jobs)
    if models:
        heads = {k: Read(a.readout, a.off if k == "off" else None) for k in modes}
        h1, h2 = digest(a.weights), digest(a.readout)
    worker = Channel() if models else pi(10, 10)
    motor = table = None
    try:
        if models:
            motor = open_actor(a.weights)
        table = Display()
        for i, (mode, q) in enumerate(jobs):
            path = destination(a.out, mode, q)
            if path.with_suffix(".json").exists():
                continue
            layout = q["layout"]
            case = varying(table.train_start(layout, a.spread), layout, 0.02, 50231)
            table.configure(q["windows"], q["colors"], q["tint"])
            if models:
                worker.clear()
                worker.start(mode, None, None)
                actor = Watching(
                    worker, motor, heads[mode], "parallel", 4, True, a.limit
                )
                actor.effort = a.effort
                actor.minimum = a.minimum
            else:
                actor = Baseline(worker, "skip", 5)
            order = STOCK[q["goal"]] if mode == "direct" else q["question"]
            r, z = timed(table, actor, q, case, 657133 + layout * 31, order)
            r.update(
                kind=mode,
                layout=layout,
                spread=a.spread,
                windows=q["windows"],
                colors=q["colors"],
                tint=q["tint"],
            )
            if models:
                info = r["language"]
                r.update(
                    base="ora" if info["ora"] else "qwen4",
                    weights=h1,
                    readout=h2,
                    off=digest(a.off) if mode == "off" else None,
                    chunk=4,
                    minimum=a.minimum,
                )
                log = [
                    (
                        e["stage"],
                        e["tick"],
                        bool(e["active"]),
                        int(
                            np.argmax(
                                e["value"][:2]
                                if e["stage"] == "pick"
                                else e["value"][2:]
                            )
                        ),
                    )
                    for e in r["signals"]
                ]
                trace = (
                    info["streamed"],
                    info["place_monitor"],
                    [v["written"] for v in info["turns"]],
                )
            else:
                r.update(base="openpi", execute=5, device=worker.meta, ode=10)
                log = trace = None
            store(path, r, z)
            print(
                i,
                mode,
                q["case"],
                q["pair"],
                q["goal"],
                r["success"],
                round(r["elapsed_ms"]),
                log,
                trace,
                flush=True,
            )
    finally:
        if table:
            table.close()
        if motor:
            motor.close()
        worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--modes", default="stream")
    p.add_argument("--weights", type=Path)
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--off", type=Path, default=Path("offq/off.npz"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--limit", type=int, default=1536)
    p.add_argument("--minimum", type=float, default=0.15)
    p.add_argument("--spread", type=float, default=0.015)
    p.add_argument("--effort", choices=("low", "high"), default="high")
    p.add_argument("--locked", action="store_true")
    run(p.parse_args())
