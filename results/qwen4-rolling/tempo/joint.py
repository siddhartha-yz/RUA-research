"""One streaming language trajectory, reused by both LM and continuous motion readouts."""

import argparse
import os
import random
from collections import deque
from pathlib import Path

import numpy as np
from act import form, open_actor
from clockwork import NOW, cap, common, destination, initial, printrow, spec, timed
from demos import pixels, store
from scene import STOCK, Table
from wire import Remote


class Readout:
    """Frozen native LM rows plus a single calibrated pickup direction. Never sees raw instructions."""

    def __init__(self, p):
        with np.load(p) as z:
            self.w = z["weight"]
            self.b = float(z["bias"])
            self.cut = int(z["cut"])
            self.u = z["head"]
        self.width = len(self.w)
        assert (
            self.width in (2048, 4096)
            and self.u.shape == (10, self.width)
            and self.w.shape == (self.width,)
        )

    def __call__(self, stage, h):
        c = np.zeros(7, dtype="f")
        if stage == "pick":
            score = float(self.w @ h) + self.b
            c[int(score > 0)] = 1.0
            return c, score
        assert stage == "dest"
        values = (self.u @ h).reshape(5, 2).max(1)
        best = int(values.argmax())
        # Only this vocabulary projection can introduce a destination activation.
        c[2 + best] = 1.0
        c[int(best >= 3)] = 1.0
        return c, float(np.sort(values)[-1] - np.sort(values)[-2])


class Stream:
    def __init__(self, cut, style=None, history=1, adaptive=None):
        self.remote = Remote(
            "respond.py",
            ["--cut", cut, "--history", history]
            + (["--style", style] if style else [])
            + (["--adaptive", adaptive] if adaptive else []),
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False

    def send(self, obs, text, effort, max_tokens):
        assert not self.live and not self.pipe.poll(0)
        self.live = True
        image = np.concatenate(pixels(obs), axis=1)
        self.pipe.send((image, text, effort, max_tokens))

    def clear(self):
        assert not self.live and not self.pipe.poll(0)
        self.pipe.send("clear")
        assert self.pipe.poll(60) and self.pipe.recv() == "clear"

    def read(self, drain):
        while self.live and (drain or self.pipe.poll(0)):
            if not self.pipe.poll(120 if drain else 0):
                raise TimeoutError("stream")
            message = self.pipe.recv()
            if message[0] == "end":
                self.live = False
            yield message

    def close(self):
        if self.live:
            for _ in self.read(True):
                pass
        self.remote.close()


class Shared:
    def __init__(self, stream, motor, readout, mode, chunk, skip, limit):
        self.stream = stream
        self.motor = motor
        self.readout = readout
        self.mode = mode
        self.chunk = chunk
        self.skip = skip
        self.limit = limit
        self.effort = "low"

    def before(self, seed):
        self.pending = None
        self.language = None
        self.ref = -1
        self.h = []
        self.events = []
        self.meta = None
        self.out = deque()
        self.last_hand = None
        self.commands = []
        self.plans = []
        self.frames = [] if os.getenv("TEMPO_SAVE_INPUTS") == "1" else None
        assert not self.motor.busy and not self.stream.live

    def accept(self, stage, score):
        return stage == "dest" or self.mode not in ("wait", "off")

    def motor_input(self, h, vector):
        return vector

    def inputs(self, t, clock, drain=False):
        for event in self.stream.read(drain):
            if event[0] == "end":
                self.meta = event[1]
                continue
            stage, ts, n, h = event
            vector, score = self.readout(stage, h)
            accepted = self.accept(stage, score)
            self.events.append(
                {
                    "stage": stage,
                    "tick": t,
                    "token": n,
                    "ms": cap(ts - clock),
                    "received": cap(NOW() - clock),
                    "value": vector.tolist(),
                    "score": round(score, 6),
                    "active": accepted and not drain,
                }
            )
            self.h.append(h)
            if accepted and not drain:
                self.ref = len(self.h) - 1
                self.language = self.motor_input(h, vector)
                self.out.clear()

    def receive(self, t):
        y, times = self.motor.get()
        frame, generation, remaining = self.pending
        self.pending = None
        skip = min(remaining, t - frame) if self.skip else 0
        if generation == self.ref:
            self.out.extend(
                (len(self.plans), k, y[k]) for k in range(skip, skip + self.chunk)
            )
        self.commands.append([frame, t, generation, remaining, skip, *map(int, times)])
        self.plans.append(y)

    def action(self, t, obs, question, previous, clock):
        if t == 0:
            effort = "off" if self.mode in ("off", "short") else self.effort
            self.stream.send(obs, question, effort, self.limit)
        self.inputs(t, clock)
        if self.motor.ready():
            self.receive(t)
        if self.language is not None and not self.motor.busy and len(self.out) <= 1:
            packet, self.last_hand = form(obs, self.last_hand, previous, self.language)
            self.pending = (t, self.ref, len(self.out))
            self.motor.send([packet], None)
            if self.frames is not None:
                self.frames.append(packet[0])
        else:
            self.last_hand = np.concatenate(
                [
                    obs["robot0_eef_pos"],
                    obs["robot0_eef_quat"],
                    obs["robot0_gripper_qpos"],
                ]
            )
        if self.out:
            k, j, u = self.out.popleft()
            return u, k, j
        return None, -1, -1

    def finish(self, t, ts):
        if self.motor.busy:
            self.receive(t)
        self.inputs(t, ts, True)
        assert self.meta is not None
        for k in ("first_token", "begin", "finished"):
            self.meta[k] = cap(self.meta[k] - ts)
        calls = np.asarray(self.commands, dtype=np.int64).reshape(-1, 9)
        calls[:, 5:] -= ts
        log = {
            "signals": self.events,
            "language": self.meta,
            "calls": len(calls),
            "model_ms": [cap(y - x) for x, y in calls[:, 6:8]],
        }
        buffers = {}
        if self.frames is not None:
            assert len(self.frames) == len(calls)
            buffers["motor_rgb"] = np.asarray(self.frames, dtype=np.uint8).reshape(
                -1, 2, 128, 128, 3
            )
        return log, {
            **buffers,
            "plans": np.asarray(self.plans, dtype="f").reshape(-1, 8, 7),
            "activations": np.asarray(self.h, dtype="f").reshape(
                -1, self.readout.width
            ),
            "calls": calls,
        }


def main(a):
    read = Readout(a.readout)
    tasks = spec(a)
    jobs = [(m, q) for m in a.modes.split(",") for q in tasks]
    random.Random(983554).shuffle(jobs)
    qlm = Stream(read.cut)
    net = env = None
    try:
        net = open_actor(a.weights)
        print(net.meta, flush=True)
        env = Table()
        for j, (mode, q) in enumerate(jobs):
            if j % a.workers != a.rank:
                continue
            assert mode in ("parallel", "wait", "off", "short")
            path = destination(a.out, mode, q)
            if path.with_suffix(".json").exists():
                continue
            first, seed = initial(env, q, a.spread)
            actor = Shared(qlm, net, read, mode, a.chunk, not a.zero_skip, a.tokens)
            question = STOCK[q["goal"]] if mode == "short" else q["question"]
            if a.clear:
                qlm.clear()
            row, trace = timed(env, actor, q, first, seed, question, a.limit)
            row.update(
                kind=mode,
                flush=a.clear,
                prompt=os.getenv("TEMPO_QUESTION", "base"),
                base="ora" if os.getenv("TEMPO_ORA") == "1" else "qwen4",
                chunk=a.chunk,
                skip=not a.zero_skip,
                read_at=read.cut,
                tokens=a.tokens,
            )
            store(path, row, trace)
            printrow(mode, row)
    finally:
        if env:
            env.close()
        if net:
            net.close()
        qlm.close()


if __name__ == "__main__":
    p = common(argparse.ArgumentParser())
    p.add_argument("--readout", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--modes", default="parallel,wait,off,short")
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--zero-skip", action="store_true")
    p.add_argument(
        "--clear",
        action="store_true",
        help="Reset request caches between trials, before the clock starts.",
    )
    main(p.parse_args())
