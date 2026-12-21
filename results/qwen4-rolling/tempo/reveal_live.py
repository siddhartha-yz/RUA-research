"""At tick 40 deliver a second camera view and the rest of the instruction.

Only the evaluation loop holds the late message before release. In particular
the primary controller's interface never takes a two-part prompt ahead of time.
"""

import argparse
import os
import random
from pathlib import Path

from act import open_actor
from clockwork import NOW, Baseline, destination, timed
from contest_live import Contest, Head
from demos import store
from pose import varying
from pulse_live import Channel, digest
from pulse_task import Display
from reveal_tasks import UPDATE, make
from scene import STOCK
from wire import Remote, pi

LANGUAGE = (
    "carry",
    "erase",
    "movie",
    "direct_read",
    "erase_read",
    "static",
    "movie_off",
)
DIRECT = ("direct_read", "erase_read", "movie_off")


class Client(Channel):
    def __init__(self, a):
        self.remote = Remote(
            "reveal_client.py",
            ["--gate", a.gate] if a.gate else [],
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False
        self.budget = a.budget
        self.update = None

    def send(self, obs, text, effort, max_tokens):
        assert not self.live and not self.pipe.poll(0) and not self.frames
        assert self.update is None
        self.live = True
        self.pipe.send(
            (self.picture(obs), text, self.mode, effort, max_tokens, self.budget)
        )

    def add(self, obs, n):
        assert self.live and n == len(self.frames) == 1 and self.update
        image = self.picture(obs)
        self.pipe.send((NOW(), self.update, image))
        self.update = None


class Moving(Contest):
    def action(self, t, obs, messages, previous, clock):
        if t == UPDATE:
            self.stream.update = messages[1]
        return super().action(t, obs, messages[0], previous, clock)


class Raw(Baseline):
    def action(self, t, obs, messages, previous, clock):
        order = messages[0] if t < UPDATE else " ".join(messages)
        return super().action(t, obs, order, previous, clock)


def run(a, generator=make):
    modes = a.modes.split(",")
    using = bool(a.weights)
    assert a.split == "dev" or a.locked
    assert set(modes) <= (set(LANGUAGE) if using else {"raw", "direct"})
    if using:
        ora = os.getenv("TEMPO_ORA") == "1"
        if a.fixed:
            assert not ora
            a.gate = None
        assert (ora or a.fixed) == bool(not a.gate)
        assert not (ora and set(modes).intersection(DIRECT))
        heads = {
            m: Head(a.readout, a.gate, a.off if m in DIRECT else None) for m in modes
        }
        metadata = {
            "base": "ora" if ora else "qwen4",
            "mtp": os.getenv("TEMPO_MTP") == "1",
            "weights": digest(a.weights),
            "readout": digest(a.readout),
            "gate_tag": digest(a.gate) if a.gate else None,
            "fixed": bool(a.fixed or ora),
            "budget": a.budget,
            "effort": a.effort,
            "chunk": 4,
            "max_final": a.limit,
        }
        if a.locked:
            assert metadata["weights"] == "896f035a2affad73"
            assert metadata["readout"] == (
                "0ad4c0af71101081" if ora else "9d550e9ea045f58b"
            )
            assert ora or a.fixed or metadata["gate_tag"] == "cd0d88afe5acf5c4"
    jobs = [
        (m, q)
        for q in generator(a.split)
        if a.start <= q["case"] < a.start + a.count
        for m in modes
    ]
    assert jobs
    random.Random(542785).shuffle(jobs)
    worker = Client(a) if using else pi(10, 10)
    motor = table = None
    try:
        if using:
            motor = open_actor(a.weights)
        table = Display()
        for i, (m, q) in enumerate(jobs):
            file = destination(a.out, m, q)
            if file.with_suffix(".json").exists():
                continue
            layout = q["layout"]
            init = varying(table.train_start(layout, 0.015), layout, 0.02, 50231)
            table.configure(q["windows"], q["colors"], q["tint"])
            if using:
                worker.clear()
                worker.start(m, None, None)
                actor = Moving(worker, motor, heads[m], "parallel", 4, True, a.limit)
                actor.effort = a.effort
            else:
                actor = (
                    Raw(worker, "skip", 5)
                    if m == "raw"
                    else Baseline(worker, "skip", 5)
                )
            order = STOCK[q["goal"]] if m == "direct" else (q["early"], q["late"])
            r, z = timed(table, actor, q, init, 544983 + layout * 23, order)
            r.update(
                kind=m,
                layout=layout,
                spread=0.015,
                windows=q["windows"],
                colors=q["colors"],
                tint=q["tint"],
            )
            signals = []
            if using:
                r.update(**metadata, off=digest(a.off) if m in DIRECT else None)
                signals = [(s["stage"], s["tick"], s["token"]) for s in r["signals"]]
            else:
                r.update(base="openpi", execute=5, device=worker.meta, ode=10)
            store(file, r, z)
            print(
                i,
                m,
                q["case"],
                q["pair"],
                q["goal"],
                r["success"],
                r["steps"],
                signals,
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
    p.add_argument("--modes", default="carry")
    p.add_argument("--weights", type=Path)
    p.add_argument("--gate", type=Path)
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--off", type=Path, default=Path("offq/off.npz"))
    p.add_argument("--effort", choices=("high", "low"), default="low")
    p.add_argument("--budget", type=int, default=240)
    p.add_argument("--limit", type=int, default=768)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--locked", action="store_true")
    p.add_argument(
        "--fixed",
        action="store_true",
        help="release the learned mean-16 pickup on an explicit first instruction",
    )
    p.add_argument("--amount", action="store_true")
    args = p.parse_args()
    if args.amount:
        from amount_tasks import make as invoices

        run(args, invoices)
    else:
        run(args)
