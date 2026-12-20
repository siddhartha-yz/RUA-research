"""Cross the start time of a recorded forecast. Later decisions are fresh.

No new GPU inference for the first two queries. Preserve the recorded
response times in control ticks. The main simulation advances at wall rate.
"""

import argparse
import hashlib
import os
from pathlib import Path
import numpy as np
import torch
from closed import run, make_env, read, linear
from commands import NAMES
from orders import orders
from overlap import Planner
from robot import Robot


class Replay:
    def __init__(self, launch, request):
        self.due = launch + request["observed"] - request["at"]
        self.tick = launch
        self.request = request

    def done(self):
        return self.tick >= self.due

    def result(self):
        assert self.done() and self.tick == self.due
        return {
            k: self.request[k]
            for k in (
                "code",
                "effort",
                "finished",
                "reason_tokens",
                "total",
                "answer_tokens",
                "ms",
                "api_ms",
                "prompt",
                "elapsed_ms",
            )
        }


class Matched(Planner):
    def launch(self, tick, rgb, payload, effort=None, required=None):
        j = len(self.requests)
        if j >= 2:
            assert effort is None
            return super().launch(tick, rgb, payload, effort, required)
        r = self.tape[j]
        assert self.pending is None and self.buffered is None
        assert (effort is not None) == r["plan"] == bool(j)
        assert list(payload[2]) == r["history"]
        assert hashlib.sha256(rgb.tobytes()).hexdigest() == self.digest
        if j == 0:
            assert abs(r["gap"] - payload[0]) < 1e-6
        if j == 1:
            assert effort == r["effort"] == "low"
        self.requests.append(
            dict(
                at=tick,
                history=list(payload[2]),
                gap=payload[0],
                plan=bool(j),
                required=required,
                replayed=True,
            )
        )
        self.pending = Replay(tick, r)

    def collect(self, tick):
        if isinstance(self.pending, Replay):
            assert tick is not None
            self.pending.tick = tick
        super().collect(tick)

    def finish(self):
        assert self.requests[1]["required"] == self.tape[1]["required"]
        return super().finish()


def main(a):
    torch.set_num_threads(1)
    linear()
    a.study = "orders"
    a.oracle = False
    a.clock = True
    a.out.mkdir(exist_ok=True, parents=True)
    cases = {r["i"]: r for r in read(a.root / "input/pairs.json")}
    loop = Matched(
        Robot(a.servo, a.seed, a.camera, a.profile),
        Path(os.environ["Q4_DECISION_WORK"]),
    )
    current = env = None
    try:
        for p in orders():
            if not p["sample"]:
                continue
            i = p["scene"]
            row = cases[i]
            if row["task"] != current:
                if env is not None:
                    env.close()
                current = row["task"]
                env = make_env(current, 10, True)
            index = f"{p['num']:02d}{p['branch']}"
            modes = ["serial", "overlap"]
            if p["branch"]:
                modes.reverse()
            for now in modes:
                old = "serial" if now == "overlap" else "overlap"
                tag = now + index
                if (a.out / f"{i:03d}_{tag}_{a.seed}.json").exists():
                    continue
                src = a.source / f"{i:03d}_{old}{index}_{a.seed}.json"
                tape = read(src)
                assert (
                    tape["profile"] == a.profile
                    and tape["clock"]
                    and not tape["oracle"]
                )
                assert tape["requests"][0]["code"] == 10
                assert tape["requests"][1]["history"] == [10]
                assert tape["requests"][1]["effort"] == "low"
                assert tape["id"] == i and tape["label"] == old + index
                with np.load(src.with_suffix(".npz"), allow_pickle=False) as z:
                    loop.digest = z["views"][0].item()
                loop.tape = tape["requests"][:2]
                loop.mode = now
                # Use only the same job construction as the original scorer.
                # The goal is inaccessible to the controller and its language calls.
                job = (row, tag, p["request"], NAMES[p["y"]] + "_1", None, a.seed)
                run(env, loop, job, a)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "history", "servo", "camera", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--profile", default="travel")
    p.add_argument("--seed", type=int, default=20261219)
    main(p.parse_args())
