"""Compare first-use timing on a task with a future visual dependency."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
from act import open_actor
from clockwork import NOW, Baseline, cap, destination, timed
from contest_tasks import T, make
from demos import store
from hazard import Hazard
from joint import Shared
from pose import varying
from pulse_live import Channel, Read, digest
from pulse_task import Display
from scene import STOCK, frozen
from wire import Remote, pi

LANGUAGE = ("early", "wait", "locked", "cold", "stale", "off", "movie")


class Client(Channel):
    def __init__(self, a):
        extra = ["--readout", a.readout]
        if a.gate:
            extra += ["--gate", a.gate]
        self.remote = Remote(
            "contest_client.py",
            extra,
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False


class Head(Read):
    def __init__(self, high, gate=None, off=None):
        super().__init__(high, off)
        self.early = Hazard(gate) if gate else None

    def __call__(self, stage, h):
        if stage == "latent":
            assert (
                self.early and h.shape == (4096,) and np.array_equal(h[:2048], h[2048:])
            )
            return self.early.proposal(h[:2048])
        return super().__call__(stage, h)


class Contest(Shared):
    def before(self, seed):
        super().before(seed)
        self.exposures = []

    def action(self, t, obs, question, previous, clock):
        if t in (0, T):
            self.exposures.append(cap(NOW() - clock))
            if t:
                self.stream.add(obs, 1)
        return super().action(t, obs, question, previous, clock)

    def finish(self, t, ts):
        meta, z = super().finish(t, ts)
        m = meta["language"]
        for k in ("sent", "seen"):
            m[k] = cap(m[k] - ts)
        for r in m["turns"]:
            for k in ("request", "first", "done", "notify", "ack"):
                if r[k] is not None:
                    r[k] = cap(r[k] - ts)
        for event in m["gate"]:
            event[2] = cap(event[2] - ts)
        assert len(self.stream.frames) == len(self.exposures) == 2
        assert all(
            s["stage"] != "dest" or s["ms"] >= self.exposures[1]
            for s in meta["signals"]
        )
        m["samples"] = self.exposures
        meta["views"] = [frozen(k)[:16] for k in self.stream.frames]
        z["samples"] = np.stack(self.stream.frames)
        return meta, z


def run(a):
    using = a.weights is not None
    modes = a.modes.split(",")
    assert a.split == "dev" or a.locked
    assert set(modes) <= (set(LANGUAGE) if using else {"raw", "direct"})
    jobs = [
        (m, q)
        for q in make(a.split)
        if a.start <= q["case"] < a.start + a.count
        for m in modes
    ]
    random.Random(854628).shuffle(jobs)
    if using:
        if set(modes) - {"off", "movie"}:
            assert a.gate and os.getenv("TEMPO_ORA") != "1"
        heads = {
            m: Head(a.readout, a.gate, a.off if m == "off" else None) for m in modes
        }
        base = {
            "weights": digest(a.weights),
            "readout": digest(a.readout),
            "gate_tag": digest(a.gate) if a.gate else None,
        }
        if a.split == "test":
            assert base["weights"] == "896f035a2affad73"
            if os.getenv("TEMPO_ORA") == "1":
                assert base["readout"] == "0ad4c0af71101081"
            else:
                assert base["readout"] == "9d550e9ea045f58b"
                assert base["gate_tag"] == "cd0d88afe5acf5c4"
                if "off" in modes:
                    assert digest(a.off) == "fe21a23d789652b7"
    worker = Client(a) if using else pi(10, 10)
    table = motor = None
    try:
        if using:
            motor = open_actor(a.weights)
        table = Display()
        for i, (m, q) in enumerate(jobs):
            file = destination(a.out, m, q)
            if file.with_suffix(".json").is_file():
                continue
            layout = q["layout"]
            init = varying(table.train_start(layout, 0.015), layout, 0.02, 50231)
            table.configure(q["windows"], q["colors"], q["tint"])
            if using:
                worker.clear()
                worker.start(m, None, None)
                actor = Contest(worker, motor, heads[m], "parallel", 4, True, 1536)
                actor.effort = a.effort
            else:
                actor = Baseline(worker, "skip", 5)
            request = STOCK[q["goal"]] if m == "direct" else q["question"]
            r, z = timed(table, actor, q, init, 744483 + layout * 17, request)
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
                info = r["language"]
                r.update(
                    base="ora" if info["ora"] else "qwen4",
                    **base,
                    chunk=4,
                    off=digest(a.off) if m == "off" else None,
                )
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
    p.add_argument("--modes", default="early")
    p.add_argument("--weights", type=Path)
    p.add_argument("--gate", type=Path)
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--off", type=Path, default=Path("offq/off.npz"))
    p.add_argument("--effort", choices=("high", "low"), default="high")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--locked", action="store_true")
    run(p.parse_args())
