"""A vocabulary-independent motor projection. Text is decoded only by a passive monitor.

Every value here is a function of pre-logit activations, before the first
answer word is available to the decoder. Token spans are bounded by the
model's own thinking delimiter, not by parsing a generated instruction.
"""

import argparse
import random
from pathlib import Path

from act import open_actor
from clockwork import common, destination, initial, printrow, spec, timed
from demos import store
from joint import Shared, Stream
from motor_map import Latent
from scene import STOCK, Table


class Unconstrained(Shared):
    def motor_input(self, h, vector):
        return h if self.raw else vector

    def accept(self, stage, score):
        if stage == "dest":
            return True
        return self.mode == "parallel" and abs(score) >= self.minimum


def run(a, tasks=None, table_class=Table, start=initial, run_trial=timed):
    read = Latent(a.readout, a.scale, a.factor)
    if tasks is None:
        tasks = spec(a)
    jobs = [(mode, q) for mode in a.modes.split(",") for q in tasks]
    random.Random(934506).shuffle(jobs)
    stream = Stream(
        read.cut, read.style, read.history, a.readout if read.window else None
    )
    if read.window:
        assert a.minimum == 0.0 and a.factor
    actor = env = None
    try:
        actor = open_actor(a.weights)
        raw = actor.meta["condition_width"] != 7
        if raw:
            assert actor.meta["condition_width"] == read.width
            assert (
                actor.meta["style"] == read.style and actor.meta["cut"] == read.pickup
            )
        print(actor.meta, flush=True)
        env = table_class()
        for j, (mode, q) in enumerate(jobs):
            assert mode in ("parallel", "wait", "off", "short")
            if j % a.workers != a.rank:
                continue
            path = destination(a.out, mode, q)
            if path.with_suffix(".json").exists():
                continue
            case, seed = start(env, q, a.spread)
            agent = Unconstrained(stream, actor, read, mode, a.chunk, True, a.tokens)
            agent.minimum = a.minimum
            agent.raw = raw
            agent.effort = a.effort
            assert a.effort != "high" or read.model_width == 2048
            question = STOCK[q["goal"]] if mode == "short" else q["question"]
            stream.clear()
            row, trace = run_trial(env, agent, q, case, seed, question, a.limit)
            row.update(
                kind=mode,
                flush=True,
                prompt=read.style,
                base="ora" if read.model_width == 4096 else "qwen4",
                history=read.history,
                chunk=a.chunk,
                skip=True,
                read_at=read.cut,
                tokens=a.tokens,
                project="hidden",
                raw=raw,
                scale=a.scale,
                factor=a.factor,
                minimum=a.minimum,
                effort="off" if mode in ("off", "short") else a.effort,
            )
            store(path, row, trace)
            printrow(mode, row)
    finally:
        if env:
            env.close()
        if actor:
            actor.close()
        stream.close()


def config(p):
    p = common(p)
    p.add_argument("--readout", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--modes", default="parallel,wait,off,short")
    p.add_argument("--tokens", type=int, default=1536)
    p.add_argument("--scale", type=float, default=32.0)
    p.add_argument("--factor", action="store_true")
    p.add_argument("--minimum", type=float, default=0.0)
    p.add_argument("--effort", choices=("low", "high"), default="low")
    return p


if __name__ == "__main__":
    run(config(argparse.ArgumentParser()).parse_args())
