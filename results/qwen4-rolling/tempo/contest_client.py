"""One continuous LM stream. Send the optional pickup before computing the placement.

The language worker receives only the instruction and two ordinary camera
exposures. The trigger sees causal windows, never the eventual answer or
the clock of the second exposure. No generated text leaves this process.
"""

import argparse
import os
import time
import uuid
from collections import deque
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
from ground import Natural, monitor
from hazard import Hazard
from insert import event_module, rpc
from pulse_client import VISION
from respond import answer

NOW = time.perf_counter_ns
START = (
    "\nThis is the initial camera view. A second view will follow. "
    "Reason about everything already known. Work out which item to take as soon as possible. "
    "Wait for the second view before giving the final answer."
)
END = (
    "\n[Second camera view]\n",
    (
        "\nUse the color of the plate in this new image. Finish the request. "
        "Give the destination first, then the item itself."
    ),
)
BOTH = (
    "\nThe two images are the first and second camera views, in that order. "
    "Use the plate color from the second view. Give the destination first, then the item itself."
)


def bundle(c, order, effort):
    req = c.tokenize(order + BOTH, effort)
    j = req.index(248056) - 1
    assert req[j : j + 3] == VISION
    return req[:j] + VISION + req[j:]


def addition(c):
    return (
        c.encoder.chars(END[0], allow_special=False)
        + VISION
        + c.encoder.chars(END[1], allow_special=False)
    )


def perform(c, pipe, job, gate, uniform):
    frame, order, mode, effort, limit = job
    # 'uniform' is the earlier fixed-window readout. Its scores are
    # computed even in wait, irrespective of when the future image arrives.
    full = mode in ("early", "locked", "wait", "stale", "cold")
    assert full or mode in ("movie", "off")
    if mode == "off":
        effort = "off"
    control = event_module() if full else None
    assert not full or not c.ora
    if full and os.getenv("TEMPO_MTP") == "1":
        assert os.getenv("TEMPO_SPEC_EVENT") == "1"
    if gate:
        gate.reset()
    begin = NOW()
    key = page = None
    first = sent = seen = second = None
    notification = None
    turns = []
    fallback = False
    offered = False
    alive = True
    entries = []
    window = deque(maxlen=16)
    opening = []

    def receive():
        nonlocal sent, seen, second
        if second is not None:
            return
        if not pipe.poll(35):
            raise TimeoutError("expected another camera sample")
        n, sent, second = pipe.recv()
        seen = NOW()
        assert sent <= seen and n == 1 and frame.shape == second.shape

    def close():
        nonlocal key, page
        if page is not None:
            page[0] = 0
            page.close()
            page = None
        if key:
            rpc(c, "close_session", session_id=key)
            key = None

    def issue(phase, n, stamp, h):
        nonlocal offered, alive
        if offered or not alive or gate is None:
            return
        if hasattr(gate, "publish"):
            gate.publish(phase, n, stamp, h, pipe, entries)
            return
        result = gate.observe(h)
        if gate.n == 16:
            mean = np.mean(np.stack(gate.h), 0, dtype="f")
            _, gap = uniform("pick", np.tile(mean, 2))
            opening.append(float(gap))
            if mode == "locked" and abs(gap) >= 0.15:
                offered = True
                pipe.send(("pick", stamp, gate.n, np.tile(mean, 2)))
        if result is not None:
            alive = False
            if mode not in ("locked", "wait"):
                offered = True
                pipe.send(("latent", stamp, gate.n, np.tile(result, 2)))
        if len(gate.evidence) > len(entries):
            assert len(gate.evidence) == len(entries) + 1
            entries.append([phase, n, stamp, *gate.evidence[-1]])

    def turn(ids, pic, cap, phase, history=0):
        nonlocal first, notification
        extra = {"session_params": {"id": key}, "cache_salt": key} if key else {}
        current_early = phase == 0
        trace = {}
        start = NOW()
        row1 = None
        ids_out = []
        cut = 0 if effort == "off" else -1
        at = None
        window.clear()
        for stamp, seq, h in c.stream(ids, pic, cap, measure=trace, **extra):
            n = len(seq)
            assert n == 1 + len(ids_out)
            ids_out = seq
            if first is None:
                first = stamp
            if row1 is None:
                row1 = stamp
            window.append(h)
            if cut < 0 and seq[-1] == c.stop:
                cut = n
            if current_early and second is None and pipe.poll(0):
                receive()
                notification = control.notify(page)
            # Do not send a tentative choice based on the old view once
            # a second observation arrived. No generated ids enter the gate.
            if cut < 0 and full and (not current_early or second is None):
                issue(phase, n, stamp, h)
            if not current_early and cut >= 0 and n > cut and at is None:
                if (
                    c.ora
                    and not c.encoder.tok.decode(
                        seq[cut:], skip_special_tokens=True
                    ).strip()
                ):
                    continue
                at = n
                pipe.send(
                    (
                        "dest",
                        stamp,
                        n,
                        np.r_[h, np.mean(np.stack(window), 0, dtype="f")],
                    )
                )
        end = NOW()
        assert trace["prompt"] == history + len(ids) + 71 * (
            len(pic) if isinstance(pic, list) else 1
        )
        if history:
            assert trace["cached"] == history - 1
        ack = control.ack(page) if current_early else None
        if current_early:
            page[0] = 0
            if ack:
                assert ack[0] == notification <= ack[1] <= end and ack[2] == len(
                    ids_out
                )
        turns.append(
            {
                "phase": phase,
                "request": start,
                "first": row1,
                "done": end,
                "history": history,
                "prompt": trace["prompt"],
                "cached": trace["cached"],
                "written": len(ids_out),
                "cap": cap,
                "cut": cut,
                "answer_at": at,
                "notify": notification if current_early else None,
                "ack": ack[1] if ack else None,
            }
        )
        return ids_out, cut

    try:
        if full:
            key = uuid.uuid4().hex
            assert (
                rpc(
                    c,
                    "open_session",
                    capacity_of_str_len=8192,
                    session_id=key,
                    streaming=True,
                )
                == key
            )
            page = control.connect()
            control.bind(page, key)
            inputs = c.tokenize(order + START, effort)
            pre, early_stop = turn(inputs, frame, 640, 0)
            committed = turns[0]["prompt"] + len(pre)
            fallback = bool(
                early_stop >= 0 or (committed - 1) % 4 or not turns[0]["ack"]
            )
            if fallback or mode == "cold":
                close()
        receive()
        view = frame if mode == "stale" else second
        if key:
            out, stop = turn(addition(c), view, limit, 1, committed)
        else:
            out, stop = turn(bundle(c, order, effort), [frame, view], limit, 1)
        opening_site = watched = -1
        if stop >= 0:
            text = c.encoder.tok.decode(out[stop:], skip_special_tokens=True).strip()
            watched = monitor(text)
            opening_site = monitor(" ".join(text.split()[:4]))
        return {
            "first_token": first,
            "begin": begin,
            "finished": NOW(),
            "sent": sent,
            "seen": seen,
            "effort": effort,
            "ora": c.ora,
            "mtp": os.getenv("TEMPO_MTP") == "1",
            "mode": mode,
            "streamed": bool(key),
            "fallback": fallback,
            "gate": entries,
            "initial": opening,
            "turns": turns,
            "place_monitor": watched,
            "opening_site": opening_site,
        }
    finally:
        close()


def worker(a):
    from motor_map import Latent

    pipe = Connection(a.sock)
    try:
        c = Natural("verify")
        gate = Hazard(a.gate) if a.gate else None
        ordinary = Latent(a.readout, factor=True)
        answer(
            c,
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
                c.http.post(
                    c.base + "/flush_cache", params={"timeout": 10}, timeout=30
                ).raise_for_status()
                pipe.send("clear")
            else:
                pipe.send(("end", perform(c, pipe, job, gate, ordinary)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=int, required=True)
    p.add_argument("--gate", type=Path)
    p.add_argument("--readout", type=Path, required=True)
    worker(p.parse_args())
