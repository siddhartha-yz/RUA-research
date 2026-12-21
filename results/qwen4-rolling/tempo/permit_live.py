"""One motor model, one running LM. Predict whether the next command may close the hand."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
from act import open_actor
from clockwork import NOW, Baseline, cap, destination, timed
from contest_live import Contest, Head
from demos import store
from permit import STAGES, Permit, mode_pair
from permit_tasks import make
from pose import varying
from pulse_live import Channel, digest
from pulse_task import Display
from scene import STOCK
from wire import Remote, pi


class Client(Channel):
    def __init__(self, a):
        self.remote = Remote(
            "permit_client.py",
            ["--readout", a.readout, "--gates", *a.gates],
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False


class Translator(Head):
    def __init__(self, mode, path, gate, off=None):
        _, key = mode_pair(mode)
        super().__init__(path, gate if key == "old" else None, off)
        self.gate = Permit(gate) if key != "old" else None
        if self.gate:
            assert self.gate.variant == key

    def read(self, mode, stage, h, prior):
        if stage not in STAGES:
            vec, score = self(stage, h)
            return vec, score, None
        assert np.array_equal(h[:2048], h[2048:])
        value, score = self.gate.propose(h[:2048], STAGES.index(stage))
        assert stage not in prior
        prior[stage] = value
        vec = None
        if stage == "approach":
            if mode != "firm" and "grasp" not in prior:
                vec = np.eye(7, dtype="f")[value]
        elif "grasp" in prior and mode != "only":
            obj = prior["grasp"]
            site = prior.get("place")
            # The motor vocabulary has five physically demonstrated pairs.
            # An incompatible pair cannot authorize a placement.
            target = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 3): 3, (1, 2): 4}.get(
                (obj, site)
            )
            if target is not None:
                vec = np.eye(7, dtype="f")[obj] + np.eye(7, dtype="f")[2 + target]
            elif stage == "grasp":
                vec = np.eye(7, dtype="f")[obj]
        return vec, score, value


class Arm(Contest):
    def before(self, seed):
        super().before(seed)
        self.prior = {}
        self.denied = []

    def inputs(self, t, clock, drain=False):
        for signal in self.stream.read(drain):
            if signal[0] == "end":
                self.meta = signal[1]
                continue
            stage, ts, n, h = signal
            v, prob, proposal = self.readout.read(self.mode, stage, h, self.prior)
            active = not drain and v is not None
            self.events.append(
                {
                    "stage": stage,
                    "tick": t,
                    "token": n,
                    "ms": cap(ts - clock),
                    "received": cap(NOW() - clock),
                    "value": None if v is None else v.tolist(),
                    "score": round(prob, 7),
                    "proposal": proposal,
                    "active": active,
                }
            )
            self.h.append(h)
            if active:
                self.ref = len(self.h) - 1
                self.language = v
                self.out.clear()

    def action(self, t, obs, question, previous, clock):
        u, k, j = super().action(t, obs, question, previous, clock)
        if self.ref < 0 or self.events[self.ref]["stage"] not in ("approach", "latent"):
            return u, k, j
        age = t - self.events[self.ref]["tick"]
        timer = self.mode in ("timer", "wall") and age >= 30
        guarded = self.mode in ("edge", "contact", "only", "strict", "hold_site")
        if timer or (guarded and u is not None and u[-1] > 0):
            # Discard the tentative generation, including in-flight pages.
            # The simulator holds the previous finger command until resumption.
            self.denied.append(
                {
                    "tick": t,
                    "ref": self.ref,
                    "call": k,
                    "slot": j,
                    "age": age,
                    "why": "timer" if timer else "gripper",
                    "ms": cap(NOW() - clock),
                }
            )
            self.out.clear()
            self.ref = -1
            self.language = None
            return None, -1, -1
        return u, k, j

    def finish(self, t, ts):
        meta, b = super().finish(t, ts)
        meta["denied"] = self.denied
        return meta, b


def run(a):
    using = a.weights is not None
    modes = a.modes.split(",")
    assert a.split == "dev" or a.locked
    assert using or set(modes) <= {"raw", "direct"}
    jobs = [
        (m, q)
        for q in make(a.split)
        if a.start <= q["case"] < a.start + a.count
        for m in modes
    ]
    random.Random(364151).shuffle(jobs)
    if using:
        specs = {k: Path(v) for k, v in [j.split("=", 1) for j in a.gates]}
        heads = {}
        tags = {}
        for m in modes:
            _, key = mode_pair(m)
            if m != "movie":
                assert os.getenv("TEMPO_ORA") != "1"
            if m not in ("movie", "off"):
                assert key in specs
            gate = specs.get(key)
            heads[m] = Translator(m, a.readout, gate, a.off if m == "off" else None)
            tags[m] = {
                "weights": digest(a.weights),
                "readout": digest(a.readout),
                "gate_tag": digest(gate) if gate else None,
            }
            assert tags[m]["weights"] == "896f035a2affad73"
            if os.getenv("TEMPO_ORA") == "1":
                assert tags[m]["readout"] == "0ad4c0af71101081"
            else:
                assert tags[m]["readout"] == "9d550e9ea045f58b"
                if a.split == "test" and m not in ("movie", "off"):
                    assert (
                        tags[m]["gate_tag"]
                        == {
                            "old": "e4049b370b0af5e7",
                            "permit": "64ca6992fdcf2571",
                            "locked": "696d50804813e352",
                            "strict": "1d506c5a50767ff7",
                            "defer_place": "64c78193072d66cf",
                        }[key]
                    )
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
                actor = Arm(worker, motor, heads[m], m, 4, True, 1536)
                actor.effort = a.effort
            else:
                actor = Baseline(worker, "skip", 5)
            request = STOCK[q["goal"]] if m == "direct" else q["question"]
            r, z = timed(table, actor, q, init, 822003 + layout * 17, request)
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
                    **tags[m],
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
    p.add_argument("--modes", default="contact")
    p.add_argument("--weights", type=Path)
    p.add_argument("--gates", nargs="*", default=[])
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--off", type=Path, default=Path("offq/off.npz"))
    p.add_argument("--effort", choices=("high", "low"), default="high")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--locked", action="store_true")
    run(p.parse_args())
