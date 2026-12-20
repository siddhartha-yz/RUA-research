"""Only two vectors from one uninterrupted generation enter the action interface."""

import argparse
import time
from multiprocessing.connection import Connection

import numpy as np
from bag_language import Shop
from bag_signal import Slots, phase


def solve(model, decoder, c, image, question, cap):
    tick = time.perf_counter_ns()
    sent = []

    def callback(ts, n, rows, ready):
        if ready:
            short = n < decoder.depth
            first = phase(rows, "m1" if short else decoder.first)
            last = phase(rows, decoder.second)
            c.send(("both", ts, n, np.stack((first, last)), short))
            sent.append(n)
        elif n == decoder.depth and decoder.effort != "off":
            first = phase(rows, decoder.first)
            c.send(("front", ts, n, np.stack((first, np.zeros_like(first))), False))
            sent.append(n)

    result, _ = model.solve(image, question, decoder.effort, cap, callback)
    assert len(sent) == len(set(sent)) <= 2 and not result["cached"]
    return dict(**result, begin=tick, finished=time.perf_counter_ns())


def worker(a):
    c = Connection(a.sock)
    try:
        d = Slots(a.slots)
        model = Shop(d.style)
        assert model.width == d.width
        model.solve(
            np.zeros((128, 256, 3), "u1"), "Pack the milk and the butter.", "off", 8
        )
        c.send({"ready": True, "width": d.width})
        while True:
            job = c.recv()
            if job is None:
                break
            if isinstance(job, str):
                assert job == "clear"
                r = model.http.post(
                    model.base + "/flush_cache", params={"timeout": 10}, timeout=30
                )
                if r.status_code != 200:
                    raise RuntimeError("clear failed")
                c.send("clear")
            else:
                c.send(("end", solve(model, d, c, *job)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=int, required=True)
    p.add_argument("--slots", required=True)
    worker(p.parse_args())
