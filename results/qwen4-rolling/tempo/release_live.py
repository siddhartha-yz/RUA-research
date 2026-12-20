"""Unpaused packing with a learned first-decision risk score. No task-type switch in the actor."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from act import open_actor
from bag_live import Messages, Reach, trial
from bag_world import Basket
from clockwork import NOW, cap
from demos import store
from pose import varying
from release_read import Forecast
from scene import frozen
from wire import Remote


class Channel(Messages):
    def __init__(self, reader):
        self.remote = Remote(
            "release_client.py",
            ["--style", reader.style, "--effort", reader.effort],
            os.environ["QLM_PY"],
            os.environ["PYTHONPATH"],
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        self.pipe = self.remote.conn
        self.live = False


class Select(Reach):
    def inputs(self, t, clock, drain=False):
        for ev in self.stream.read(drain):
            if ev[0] == "end":
                self.meta = ev[1]
                continue
            stage, stamp, n, h = ev
            if stage == "front":
                assert n == 1 and not self.events and h.shape == (1, self.readout.width)
                v, risk = self.readout.early(h[0])
                h = np.vstack([h[0], np.zeros_like(h[0])])
                permit = self.mode == "always" or (
                    self.mode == "select" and risk <= self.readout.cutoff
                )
                if self.mode == "margin":
                    from release_read import MARGIN

                    permit = self.readout.margin(h[0]) >= MARGIN
            else:
                assert stage == "both" and h.shape == (2, self.readout.width)
                assert len(self.events) == int(self.readout.effort != "off")
                v = self.readout.late(*h)
                permit = True
                risk = None
            active = permit and not drain
            self.events.append(
                {
                    "stage": stage,
                    "tick": t,
                    "ms": cap(stamp - clock),
                    "received": cap(NOW() - clock),
                    "token": n,
                    "value": v.tolist(),
                    "risk": risk,
                    "active": active,
                }
            )
            self.h.append(h)
            if active:
                self.ref = len(self.h) - 1
                self.language = v
                # Drop only yet-unissued commands. Return messages from an
                # obsolete generation are rejected by Shared.receive.
                self.out.clear()


def run(a):
    tasks = json.loads(a.tasks.read_bytes())
    modes = a.modes.split(",")
    assert set(modes) <= {"always", "wait", "select", "margin"}
    assert a.locked or all(r["split"] == "dev" for r in tasks)
    samples = [
        (k, q) for q in tasks if a.start <= q["case"] < a.start + a.count for k in modes
    ]
    assert samples
    random.Random(159421).shuffle(samples)
    reader = Forecast(a.head)
    assert (os.getenv("TEMPO_ORA") == "1") == (reader.width == 4096)
    if reader.effort == "off":
        assert modes == ["wait"]
    h1, h2 = [
        hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in (a.weights, a.head)
    ]
    worker = Channel(reader)
    model = t = None
    try:
        model = open_actor(a.weights, "carry")
        t = Basket()
        for j, (name, q) in enumerate(samples):
            layout = q["layout"]
            dst = a.out / name / str(layout) / str(q["pair"])
            if dst.with_suffix(".json").is_file():
                continue
            seed = 567013 + 7 * layout
            init = varying(t.train_start(layout), layout, 0.02, 72981)
            worker.clear()
            actor = Select(worker, model, reader, name, 4, True, 1536)
            actor.progress = "carry"
            r, z = trial(
                t, actor, init, list(map(int, q["code"])), seed, q["question"], 520
            )
            r.update(
                mode=name,
                progress="carry",
                base="ora" if reader.width == 4096 else "qwen4",
                split=q["split"],
                case=q["case"],
                layout=layout,
                pair=q["pair"],
                world="soup",
                chunk=4,
                weights=h1,
                reader=h2,
                threshold=reader.cutoff,
                label=q["code"],
                message=frozen(np.frombuffer(q["question"].encode(), dtype="u1")),
                mtp=os.getenv("TEMPO_MTP", "0") == "1",
            )
            store(dst, r, z)
            print(
                j,
                name,
                q["case"],
                q["pair"],
                r["ordered"],
                r["steps"],
                [(e["stage"], e["tick"], bool(e["active"])) for e in r["signals"]],
                flush=True,
            )
    finally:
        if t:
            t.close()
        if model:
            model.close()
        worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("tasks", type=Path)
    p.add_argument("--weights", type=Path, default=Path("bagfit3/read/18000.pt"))
    p.add_argument("--head", type=Path, default=Path("offer/read.npz"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--modes", default="select")
    p.add_argument("--locked", action="store_true")
    run(p.parse_args())
