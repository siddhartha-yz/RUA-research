"""Paced, unpaused execution with a newly arriving message and a second RGB pair.

Before that event only the original request is sent to the models. The motor
policy never receives either text or a task label, nor any simulator state.
"""

import argparse
import json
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
from scene import STOCK, Table
from shine import Live, Simultaneous
from wire import Remote, pi


class Edits(Live):
    def __init__(self):
        self.remote = Remote(
            "amend_client.py",
            [],
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False

    def send(self, obs, text, effort, max_tokens):
        assert not self.live and not self.pipe.poll(0)
        self.live = True
        self.pipe.send((self.picture(obs), text, self.mode, effort, max_tokens))

    def update(self, obs, body):
        assert self.live and len(self.frames) == 1
        image = self.picture(obs)
        self.pipe.send((NOW(), image, body))


class Revised(Simultaneous):
    def update(self, t, obs, body, clock):
        self.tick = t
        self.exposed = cap(NOW() - clock)
        self.stream.update(obs, body)
        if self.policy == "hold":
            self.language = None
            self.ref = -2
            self.out.clear()

    def action(self, t, obs, question, previous, clock):
        return Shared.action(self, t, obs, question, previous, clock)

    def inputs(self, t, clock, drain=False):
        for ev in self.stream.read(drain):
            if ev[0] == "end":
                self.meta = ev[1]
                continue
            stage, stamp, n, h = ev
            initial = stage in ("start", "old")
            field = "pick" if stage in ("start", "pick") else "dest"
            if self.readout.history == 1:
                assert self.effort == "off" and field == "dest"
                h = h[: self.readout.width]
            v, score = self.readout(field, h)
            stale = initial and self.exposed is not None
            release = field == "dest" or (
                abs(score) >= (self.early if initial else self.minimum)
                and (initial or self.policy != "final")
            )
            active = release and not stale and not drain
            if not initial:
                assert self.exposed is not None
            self.events.append(
                {
                    "stage": stage,
                    "tick": t,
                    "token": n,
                    "ms": cap(stamp - clock),
                    "received": cap(NOW() - clock),
                    "value": v.tolist(),
                    "score": round(score, 6),
                    "active": active,
                    "stale": stale,
                }
            )
            self.h.append(h)
            if active:
                self.ref = len(self.h) - 1
                self.language = v
                self.out.clear()


class ChangeBaseline(Baseline):
    def update(self, t, obs, body, clock):
        self.exposed = cap(NOW() - clock)
        self.replace = body
        self.queue.clear()
        self.expires = self.server.busy

    def before(self, seed):
        super().before(seed)
        self.expires = False
        self.replace = None
        self.stale = -1

    def action(self, t, obs, question, previous, clock):
        return super().action(
            t,
            obs,
            self.replace if self.replace is not None else question,
            previous,
            clock,
        )

    def receive(self, tick):
        super().receive(tick)
        if self.expires:
            self.stale = len(self.events) - 1
            self.queue.clear()
            self.expires = False


class Arrival:
    """Test harness. No earlier signal about the time, type or content of the change."""

    def __init__(self, actor, tick, text):
        self.actor = actor
        self.tick = tick
        self.text = text

    def before(self, seed):
        self.actor.before(seed)

    def action(self, t, obs, question, previous, clock):
        if t == self.tick:
            self.actor.update(t, obs, self.text, clock)
        return self.actor.action(t, obs, question, previous, clock)

    def finish(self, t, clock):
        return self.actor.finish(t, clock)


def run(a):
    language = a.weights is not None
    tasks = json.loads(a.spec.read_bytes())
    jobs = [
        (m, q)
        for m in a.modes.split(",")
        for q in tasks
        if q["case"] >= a.start
        and q["case"] < a.start + a.count
        and q["when"] in a.times
        and q["family"] in a.families.split(",")
    ]
    assert jobs
    assert not any(q["split"] == "test" for m, q in jobs) or a.locked
    random.Random(628329).shuffle(jobs)
    if language:
        decoder = Latent(a.readout, factor=True)
        assert decoder.history == (1 if a.effort == "off" else 16)
        assert decoder.cut == 16 and not decoder.window
    runner = Edits() if language else pi(a.steps, 10)
    motor = table = None
    try:
        if language:
            motor = open_actor(a.weights)
        table = Table()
        for i, (mode, q) in enumerate(jobs):
            if i % a.workers != a.rank:
                continue
            tag = f"{mode}-t{q['when']}"
            f = destination(a.out, tag, q)
            if f.with_suffix(".json").exists():
                continue
            case = q["layout"]
            init = varying(table.train_start(case, a.spread), case, 0.020, 48809)
            text, body = q["question"], q["revision"]
            if language:
                runner.start(mode, None, None)
                runner.clear()
                actor = Revised(runner, motor, decoder, "parallel", 4, True, a.limit)
                actor.effort = a.effort
                actor.minimum = a.minimum
                actor.early = a.early if a.early is not None else a.minimum
                actor.policy = a.policy
                agent = "ora" if decoder.model_width == 4096 else "qwen4"
            else:
                actor = ChangeBaseline(runner, "skip", 5)
                if mode == "direct":
                    text = STOCK[q["was"]]
                    body = STOCK[q["goal"]]
                elif mode == "raw":
                    body = text + " " + body
                else:
                    raise ValueError(mode)
                agent = "openpi"
            method = Arrival(actor, q["when"], body)
            r, z = timed(table, method, q, init, 829235 + case * 7, text)
            r.update(
                kind=tag,
                when=q["when"],
                was=q["was"],
                old=q["old"],
                change=q["change"],
                layout=case,
                spread=a.spread,
                base=agent,
                mode=mode,
            )
            if language:
                r.update(
                    effort=a.effort,
                    policy=a.policy,
                    minimum=a.minimum,
                    early=actor.early,
                    clear=True,
                    chunk=4,
                )
                top = [
                    (
                        s["stage"],
                        s["tick"],
                        int(np.argmax(s["value"][:2]))
                        if s["stage"] in ("pick", "start")
                        else int(np.argmax(s["value"][2:])),
                    )
                    for s in r["signals"]
                    if s["active"]
                ]
                flag = int(r["language"]["active"])
            else:
                r.update(
                    ode=a.steps,
                    execute=5,
                    stale=actor.stale,
                    reveal_ms=actor.exposed,
                    device=runner.meta,
                )
                top = []
                flag = 0
            store(f, r, z)
            print(
                i,
                tag,
                q["family"],
                q["case"],
                int(q["change"]),
                q["goal"],
                int(r["success"]),
                round(r["elapsed_ms"]),
                flag,
                top,
                flush=True,
            )
    finally:
        if table is not None:
            table.close()
        if motor is not None:
            motor.close()
        runner.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("spec", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--readout", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--modes", default="stream")
    p.add_argument("--families", default="simple,reuse,decide")
    p.add_argument("--times", type=int, nargs="+", default=(20, 36))
    p.add_argument("--policy", choices=("hold", "carry", "final"), default="hold")
    p.add_argument("--minimum", type=float, default=0.0)
    p.add_argument("--early", type=float)
    p.add_argument("--effort", choices=("low", "high", "off"), default="high")
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=1536)
    p.add_argument("--locked", action="store_true")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args())
