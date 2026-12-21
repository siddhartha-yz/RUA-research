"""Read an object and a site independently from one ongoing LM session.
No parsing of user text, answer text, or goal-conditioned command catalogue.
The actor process has no access to Pro's recorded ground truth.
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
from clockwork import Baseline, timed
from compose_actor import digest, remote
from demos import store
from joint import Shared, Stream
from motor_map import Latent, soften
from pro_world import Pro, records
from wire import pi

CARDS = {
    "aligned": "91e709d42994ee8b",
    "translated": "9220e0647a15361a",
    "factored": "415638b7aecf1f1b",
}
LM = {"qwen": "9d550e9ea045f58b", "ora": "0ad4c0af71101081"}
ENC = "896f035a2affad73"
PRO = ("lan", "swap", "task")


class Axis(Latent):
    def __init__(self, file):
        super().__init__(file, factor=True)
        assert self.history == 16 and self.cut == 16

    def __call__(self, stage, h):
        if stage == "pick":
            return super().__call__(stage, h)
        assert stage == "dest" and h.shape == (self.width,)
        one, mean = h[: self.model_width], h[self.model_width :]
        item = self.i @ mean + self.bi
        place = self.u @ (mean if self.temporal_site else one) + self.bu
        v = np.zeros(7, dtype="f")
        v[:2] = soften(item, self.beta)
        v[2:6] = soften(place, self.beta)
        return v, float(np.diff(np.sort(place)[-2:])[0])


class Act(Shared):
    def accept(self, stage, score):
        return stage == "dest" or (stage == "pick" and abs(score) >= 0.15)

    def before(self, seed):
        super().before(seed)
        self.motor.conn.send("reset")
        assert self.motor.conn.recv() == []

    def finish(self, t, ts):
        meta, z = super().finish(t, ts)
        self.motor.conn.send("reset")
        curve = self.motor.conn.recv()
        assert len(curve) == len(z["calls"])
        z["curve"] = np.asarray(curve, dtype="f").reshape(-1, 5)
        return meta, z


def cases(suite):
    if suite == "pilot":
        return [("lan/8", 37500, 2)]
    if suite == "task":
        return [("task/8", 0, 50)]
    assert suite in {"lan", "swap"}
    return [(f"{suite}/{i}", 0, 10) for i in (1, 2, 4, 8, 9)]


def jobs(groups, choices, b, e, source=cases):
    for suite in groups:
        for key, offset, count in source(suite):
            work = [(i + offset, m) for i in range(b, min(e, count)) for m in choices]
            random.Random(344649 + offset + int(key[-1])).shuffle(work)
            if work:
                yield suite, key, work


def run(a, extra=None, source=cases):
    motor = None
    worker = None
    use = a.who != "pi"
    groups = a.groups.split(",")
    if set(groups) != {"pilot"}:
        assert a.locked and set(groups) <= set(PRO)
    choices = a.modes.split(",")
    book = records()
    try:
        if use:
            assert extra is not None or set(choices) <= set(CARDS)
            assert os.getenv("TEMPO_SAVE_INPUTS") == "1"
            assert (a.who == "ora") == (os.getenv("TEMPO_ORA") == "1")
            assert (extra is not None or digest(a.weights) == ENC) and digest(
                a.readout
            ) == LM[a.who]
            reader = Axis(a.readout)
            worker = Stream(reader.cut, reader.style, reader.history)
            if extra is None:
                for m in choices:
                    model = a.model / (m + "-3107")
                    assert digest(model / "final.pt") == CARDS[m]
                motor = remote(a.weights, [a.model / (m + "-3107") for m in choices])
            else:
                motor = extra(choices)
            assert set(motor.meta["catalog"]) == set(choices)
        else:
            assert choices == ["pi"] and not os.getenv("OPENPI_ADAPTER")
            worker = pi(10, 10)
        n = 0
        for suite, key, items in jobs(
            groups, choices, a.start, a.start + a.count, source
        ):
            table = Pro(book[key])
            try:
                for i, m in items:
                    path = a.out / m / (suite + "/" + key.split("/")[1]) / f"{i:03d}"
                    if path.with_suffix(".json").exists():
                        continue
                    goal = table.origin
                    question = table.instruction
                    if suite == "pilot":
                        from scene import STOCK

                        init = table.train_start(i, 0.015)
                        goal = (i - 37500) * 4
                        question = STOCK[goal]
                    else:
                        init = table.original[i]
                    q = {
                        "case": i,
                        "pair": 0,
                        "family": key,
                        "goal": goal,
                        "split": suite,
                    }
                    if use:
                        worker.clear()
                        motor.conn.send(m)
                        assert motor.conn.recv() == m
                        actor = Act(worker, motor, reader, "parallel", 4, True, 1024)
                        actor.effort = "low"
                    else:
                        actor = Baseline(worker, "skip", 5)
                    row, z = timed(
                        table, actor, q, init, 896603 + i * 29 + int(key[-1]), question
                    )
                    row.update(
                        chunk=4 if use else 5,
                        who=a.who,
                        mode=m,
                        question=question,
                        device=motor.meta["catalog"][m] if use else worker.meta,
                        readout=LM.get(a.who),
                    )
                    store(path, row, z)
                    n += 1
                    print(
                        n,
                        m,
                        key,
                        i,
                        row["success"],
                        row["steps"],
                        int(row["first"][goal]),
                        flush=True,
                    )
            finally:
                table.close()
    finally:
        if motor:
            motor.close()
        if worker:
            worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--who", choices=("qwen", "ora", "pi"), required=True)
    p.add_argument("--modes", default="aligned")
    p.add_argument("--groups", default="pilot")
    p.add_argument("--locked", action="store_true")
    p.add_argument("--model", type=Path, default=Path("motionA"))
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--readout", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=50)
    run(p.parse_args())
