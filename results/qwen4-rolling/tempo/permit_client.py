"""Run up to three authorizations during the same streaming request.
Use the existing image interruption, cache and final answer protocol verbatim.
"""

import argparse
from multiprocessing.connection import Connection

import numpy as np
from contest_client import perform
from ground import Natural
from hazard import Hazard
from motor_map import Latent
from permit import STAGES, Permit, mode_pair
from respond import answer


class Sender(Permit):
    def publish(self, phase, n, stamp, h, pipe, entries):
        event = self.observe(h)
        if len(self.evidence) > len(entries):
            assert len(self.evidence) == len(entries) + 1
            entries.append([phase, n, stamp, *self.evidence[-1]])
        if event:
            mean, indices = event
            for j in indices:
                pipe.send((STAGES[j], stamp, self.tick, np.tile(mean, 2)))


def worker(a):
    pipe = Connection(a.sock)
    try:
        model = Natural("verify")
        gates = {}
        for spec in a.gates:
            name, path = spec.split("=", 1)
            gates[name] = (Hazard if name == "old" else Sender)(path)
        uniform = Latent(a.readout, factor=True)
        answer(
            model,
            np.zeros((128, 256, 3), "u1"),
            "Put the bowl on the plate.",
            "off",
            6,
            16,
            lambda *args: None,
        )
        pipe.send({"ready": True})
        while True:
            job = pipe.recv()
            if job is None:
                break
            if isinstance(job, str):
                assert job == "clear"
                model.http.post(
                    model.base + "/flush_cache", params={"timeout": 10}, timeout=30
                ).raise_for_status()
                pipe.send("clear")
                continue
            frame, order, name, effort, limit = job
            mode, key = mode_pair(name)
            data = perform(
                model,
                pipe,
                (frame, order, mode, effort, limit),
                gates.get(key),
                uniform,
            )
            data["permit_mode"] = name
            pipe.send(("end", data))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=int, required=True)
    p.add_argument("--readout", required=True)
    p.add_argument("--gates", nargs="*", default=[])
    worker(p.parse_args())
