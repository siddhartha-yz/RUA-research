"""Live LIBERO trials in which an optical event resolves the request.

All text is available initially. The later message to a model carries only
two camera views and the same framing for every task and both possible colors.
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
from act import open_actor
from beacon import Signal, orders
from clockwork import NOW, Baseline, cap, destination, printrow, timed
from demos import pixels, store
from joint import Readout, Shared, Stream
from scene import STOCK, frozen
from wire import Remote, pi

LANGUAGE = ("stream", "fresh", "off", "cut", "mask", "wait", "late")


class Live(Stream):
    def __init__(self):
        self.remote = Remote(
            "insert.py",
            [],
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False

    def start(self, mode, pre, style):
        self.mode = mode
        self.pre = pre
        self.style = style
        self.frames = []

    def picture(self, obs):
        pic = np.concatenate(pixels(obs), axis=1)
        self.frames.append(pic)
        return pic

    def send(self, obs, text, effort, max_tokens):
        assert not self.live and not self.pipe.poll(0)
        self.live = True
        self.pipe.send(
            (self.picture(obs), text, self.mode, max_tokens, self.pre, self.style)
        )

    def update(self, obs):
        assert self.live and len(self.frames) == 1
        image = self.picture(obs)
        self.pipe.send((NOW(), image))


class Simultaneous(Shared):
    def before(self, seed):
        super().before(seed)
        self.exposed = None

    def action(self, t, obs, question, previous, clock):
        if t == self.tick:
            self.exposed = cap(NOW() - clock)
            self.stream.update(obs)
        return super().action(t, obs, question, previous, clock)

    def finish(self, t, ts):
        info, record = super().finish(t, ts)
        raw = info["language"]
        for key in ("update_sent", "arrived", "notify", "interrupted", "first_after"):
            raw[key] = cap(raw[key] - ts) if raw[key] else None
        for turn in raw["turns"]:
            for k in ("request", "first", "done"):
                turn[k] = cap(turn[k] - ts)
        assert (
            self.exposed is not None
            and self.exposed <= raw["update_sent"] <= raw["arrived"]
        )
        assert raw["first_after"] >= raw["arrived"]
        for ev in info["signals"]:
            if ev["stage"] == "dest":
                assert ev["ms"] >= raw["first_after"] and ev["tick"] >= self.tick
        pictures = self.stream.frames
        assert len(pictures) == 2
        record["seen"] = np.stack(pictures)
        info["reveal_ms"] = self.exposed
        info["views"] = [frozen(img) for img in pictures]
        return info, record


def tasks(a):
    size = 5 * ((a.start + a.count + 4) // 5)
    data = []
    for g in a.groups.split(","):
        data.extend(
            q
            for q in orders(a.split, g, size, a.style)
            if a.start <= q["case"] < a.start + a.count
        )
    jobs = [(k, q) for q in data for k in a.modes.split(",")]
    random.Random(642801).shuffle(jobs)
    return jobs


def run(a):
    language = a.weights is not None
    assert all(
        m in (LANGUAGE if language else ("direct", "raw")) for m in a.modes.split(",")
    )
    if language:
        head = Readout(a.readout)
        assert head.cut == 1
    worker = Live() if language else pi(a.ode, 10)
    motor = t = None
    try:
        if language:
            motor = open_actor(a.weights)
        t = Signal()
        for j, (mode, q) in enumerate(tasks(a)):
            if j % a.workers != a.rank:
                continue
            path = destination(a.out, mode, q)
            if path.with_suffix(".json").exists():
                continue
            stage = q["when"]
            initial = t.train_start(q["layout"], a.spread)
            seed = 842723 + q["layout"] * 13
            t.schedule(stage, q["pair"], q["palette"])
            if language:
                worker.clear()
                worker.start(mode, a.pre, a.frame)
                actor = Simultaneous(
                    worker,
                    motor,
                    head,
                    "wait" if mode == "wait" else "parallel",
                    a.chunk,
                    True,
                    a.tokens,
                )
                actor.tick = stage
            else:
                actor = Baseline(worker, "skip", 5)
            msg = STOCK[q["goal"]] if mode == "direct" else q["question"]
            row, data = timed(t, actor, q, initial, seed, msg)
            if language:
                stats = row["language"]
                row.update(
                    flush=True,
                    base="ora" if os.getenv("TEMPO_ORA") == "1" else "qwen4",
                    prompt=os.getenv("TEMPO_QUESTION", "base"),
                    chunk=a.chunk,
                    skip=True,
                    read_at=1,
                    tokens=a.tokens,
                    pre=a.pre,
                    frame=a.frame,
                )
            else:
                stats = {}
                row.update(
                    ode=a.ode,
                    execute=5,
                    device=worker.meta,
                    reveal_ms=cap(data["trace"][stage, 2]),
                )
            row.update(
                kind=mode,
                when=stage,
                palette=q["palette"],
                layout=q["layout"],
                style=a.style,
                spread=a.spread,
            )
            store(path, row, data)
            printrow(mode, row)
            if stats:
                print(
                    "late",
                    stats["active"],
                    stats["pre_words"],
                    stats["post_words"],
                    stats["formatted"],
                    row["reveal_ms"],
                    stats["first_after"],
                    [x["cached"] for x in stats["turns"]],
                    flush=True,
                )
    finally:
        if t:
            t.close()
        if motor:
            motor.close()
        worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--readout", type=Path, default=Path("read1.npz"))
    p.add_argument("--split", default="dev")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--groups", default="trade,pass")
    p.add_argument("--modes", default="stream")
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--ode", type=int, default=10)
    p.add_argument("--tokens", type=int, default=1536)
    p.add_argument("--pre", type=int, default=384)
    p.add_argument("--style", default="plain")
    p.add_argument("--frame", default="plain")
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
