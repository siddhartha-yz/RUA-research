"""One frozen LM, two causally separated messages, no access to the evaluation key.

Before the update we can move the hand and generate a prefix of the model's
work. We never use a parsed value as a motor signal. The optional reread is
deliberately a fresh prefill of the exact prefix. Counterfactual prefixes
can then go through the same call, with no change of cache or positions.
"""

import argparse
import hashlib
import time
import uuid
from collections import deque
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
from ground import Natural, monitor
from hazard import Hazard
from pulse_client import VISION
from respond import answer

NOW = time.perf_counter_ns
BEGIN = (
    "Robot task. Each image shows the table and wrist, side by side. "
    "Keep track of the item you are taking. Solve the available part now. "
    "Keep your reasoning concise. A new instruction and image will arrive."
)
END = (
    "Use this second view and the new instruction to finish. "
    "Reply briefly with the destination first, starting with the place name "
    "without an article, then the item."
)


def txt(c, s):
    return c.encoder.chars(s, allow_special=False)


def starting(c, order, effort):
    body = BEGIN + "\n" + order
    if c.ora:
        tok = c.encoder.tok
        s = tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "\n" + body},
                    ],
                }
            ],
            add_generation_prompt=True,
            enable_thinking=True,
            tokenize=False,
        )
        assert s.endswith("<think>\n")
        return c.encoder.chars(s)
    a, b = c.forms[effort]
    return a + txt(c, "\n" + body) + b


def later(c, instruction):
    return (
        txt(c, "\n\n[New camera view]\n")
        + VISION
        + txt(c, "\n[New user instruction]\n" + instruction + "\n" + END + "\n")
    )


def bundle(c, order, new, effort):
    base = starting(c, order, effort)
    if c.ora:
        s = c.encoder.tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "\n" + BEGIN + "\n" + order},
                        {"type": "image"},
                        {"type": "text", "text": "\n" + new + "\n" + END},
                    ],
                }
            ],
            add_generation_prompt=True,
            enable_thinking=True,
            tokenize=False,
        )
        return c.encoder.chars(s)
    b = c.forms[effort][1]
    assert base[-len(b) :] == b
    return base[: -len(b)] + later(c, new) + b


def emit(c, ids, views, limit, when, onrow, direct=False):
    fields = {}
    begin = NOW()
    start = None
    state = deque(maxlen=16)
    cut = 0 if direct else -1
    ready = None
    prev = 0
    output = []
    for stamp, seq, h in c.stream(
        ids, views, limit, measure=fields, cache_salt=uuid.uuid4().hex
    ):
        n = len(seq)
        assert n == prev + 1
        if not start:
            start = stamp
        prev = n
        state.append(h)
        output = seq
        if cut < 0 and seq[-1] == c.stop:
            cut = n
        if not when:
            if cut < 0:
                onrow("prefix", stamp, n, h)
        elif cut >= 0 and cut < n and ready is None:
            if (
                c.ora
                and not c.encoder.tok.decode(
                    seq[cut:], skip_special_tokens=True
                ).strip()
            ):
                continue
            ready = n
            onrow(
                "dest", stamp, n, np.r_[h, np.mean(np.stack(state), axis=0, dtype="f")]
            )
    done = NOW()
    assert start and 0 < prev <= limit and fields["cached"] == 0
    assert fields["prompt"] == len(ids) + 71 * len(views)
    row = {
        "phase": int(when),
        "request": begin,
        "first": start,
        "done": done,
        "history": 0,
        "prompt": fields["prompt"],
        "cached": fields["cached"],
        "written": prev,
        "cap": limit,
        "cut": cut,
        "answer_at": ready,
        "notify": None,
        "ack": None,
    }
    if not when:
        # Never include the original closing tag, any visible answer, or EOS.
        work = output[: cut - 1] if cut > 0 else output
        if c.ora:
            special = set(c.encoder.tok.all_special_ids)
        else:
            special = {248046, 248053, 248054, 248056, 248068, 248069}
        k = next((i for i, x in enumerate(work) if x in special), len(work))
        return row, work[:k]
    reply = (
        ""
        if not ready
        else c.encoder.tok.decode(output[cut:], skip_special_tokens=True).strip()
    )
    return row, (monitor(reply), monitor(" ".join(reply.split()[:4])))


def planner(c, first, rgb, effort, limit, deliver, gate):
    base = starting(c, first, effort)
    trace = []
    if gate:
        gate.reset()
    sent = False
    recent = deque(maxlen=16)

    def offer(stage, stamp, n, h):
        nonlocal sent
        assert stage == "prefix"
        if sent:
            return
        if gate:
            piece = gate.observe(h)
            if gate.evidence and gate.evidence[-1][0] == n:
                trace.append([0, n, stamp, *gate.evidence[-1]])
            if piece is not None:
                sent = True
                deliver("latent", stamp, n, np.tile(piece, 2))
        else:
            recent.append(h)
            if n == 16:
                sent = True
                deliver(
                    "pick",
                    stamp,
                    n,
                    np.tile(np.mean(np.stack(recent), 0, dtype="f"), 2),
                )

    row, work = emit(c, base, [rgb], limit, 0, offer)
    return base, row, work, trace


def finish(c, base, work, first, late, views, effort, mode, limit, deliver):
    if mode in ("movie", "movie_off"):
        ids = bundle(c, first, late, "off" if mode == "movie_off" else effort)
    else:
        assert mode in ("carry", "erase", "direct_read", "erase_read", "static")
        ids = base + ([] if mode in ("erase", "erase_read") else work) + later(c, late)
        if mode in ("direct_read", "erase_read"):
            assert not c.ora
            ids += [c.stop]
    assert ids.count(248056) == 2
    if mode == "static":
        views = [views[0], views[0]]
    return emit(
        c,
        ids,
        views,
        limit,
        1,
        deliver,
        mode in ("direct_read", "erase_read", "movie_off"),
    )


def perform(c, pipe, job, gate):
    frame, early, mode, effort, limit, budget = job
    begin = NOW()

    def deliver(*args):
        pipe.send(args)

    base, row, work, trace = planner(c, early, frame, effort, budget, deliver, gate)
    if not pipe.poll(30):
        raise TimeoutError("second message")
    sent, late, view = pipe.recv()
    seen = NOW()
    assert view.shape == frame.shape and sent <= seen
    result, (verbal, opening) = finish(
        c, base, work, early, late, [frame, view], effort, mode, limit, deliver
    )
    return {
        "first_token": row["first"],
        "begin": begin,
        "finished": NOW(),
        "ora": c.ora,
        "mode": mode,
        "effort": effort,
        "sent": sent,
        "seen": seen,
        "turns": [row, result],
        "gate": trace,
        "place_monitor": verbal,
        "opening_site": opening,
        "private_length": len(work),
        "input_hash": hashlib.sha256(early.encode()).hexdigest()[:16],
        "update_hash": hashlib.sha256(late.encode()).hexdigest()[:16],
    }


def worker(a):
    pipe = Connection(a.sock)
    try:
        c = Natural("verify")
        gate = Hazard(a.gate) if a.gate else None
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
                pipe.send(("end", perform(c, pipe, job, gate)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=int, required=True)
    p.add_argument("--gate", type=Path)
    worker(p.parse_args())
