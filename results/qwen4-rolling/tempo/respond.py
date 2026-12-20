"""Pass two causal activations, not text decisions, to the motor readout."""

import argparse
import time
from collections import deque
from multiprocessing.connection import Connection

import numpy as np
from language import CODES, Talk


def answer(client, image, problem, effort, limit, cut, emit, history=1, adaptive=None):
    start = time.perf_counter_ns()
    ids = client.tokenize(problem, effort)
    pool = np.zeros(client.width, dtype="f")
    nfill = 0
    first = None
    stop = 0 if effort == "off" else None
    answer_at = 0
    seen = 0
    picked = False
    tail = deque(maxlen=history)
    if adaptive is not None:
        from stream_gate import Decision

        gate = Decision(adaptive)
    for now, tok, h in client.stream(ids, image, limit):
        seen += 1
        n = len(tok)
        if history > 1:
            tail.append(h)
        if first is None:
            first = now
        if stop is None and client.stop in tok:
            stop = tok.index(client.stop) + 1
        if stop is None and adaptive is not None:
            early = gate.update(n, h)
            if early is not None:
                emit("pick", now, n, early)
                picked = True
        elif stop is None and n <= cut:
            pool += h
            nfill += 1
            if n == cut:
                assert nfill == cut
                early = pool / float(nfill)
                emit("pick", now, n, early if history == 1 else np.tile(early, 2))
                picked = True
        if not answer_at and stop is not None and n > stop:
            if (
                client.ora
                and not client.encoder.tok.decode(
                    tok[stop:], skip_special_tokens=True
                ).strip()
            ):
                continue
            answer_at = n
            final = np.concatenate([h, np.mean(tail, axis=0)]) if history > 1 else h
            emit("dest", now, n, final)
    end = time.perf_counter_ns()
    code = -1
    watched = -1
    if stop is not None:
        response = client.encoder.tok.decode(
            tok[stop:], skip_special_tokens=True
        ).strip()
        if hasattr(client, "check_text"):
            watched = client.check_text(response)
        elif len(response) == 1 and response in CODES:
            code = CODES.index(response)
    assert seen == n
    return {
        **({"rolling": gate.observations} if adaptive is not None else {}),
        "off": effort == "off",
        "first_token": first,
        "begin": start,
        "finished": end,
        "inputs": len(ids) + 71,
        "words": n,
        "thinking": stop if stop is not None else n,
        "formatted": code,
        "place_monitor": watched,
        "decision_at": answer_at,
        "partial": picked,
    }


def serve(a):
    conn = Connection(a.sock)
    try:
        adaptive = None
        if a.adaptive:
            from motor_map import Latent

            adaptive = Latent(a.adaptive, factor=True)
        if a.style:
            from ground import Natural

            client = Natural(a.style)
        else:
            client = Talk()
        # Only a neutral dummy is used before the first measured question.
        answer(
            client,
            np.zeros((128, 256, 3), "u1"),
            "Place the bowl on the plate.",
            "off",
            6,
            a.cut,
            lambda *args: None,
        )
        conn.send({"ready": True})

        def emit(*args):
            conn.send(args)

        while True:
            job = conn.recv()
            if job is None:
                break
            if isinstance(job, str) and job == "clear":
                reply = client.http.post(
                    client.base + "/flush_cache", params={"timeout": 10}, timeout=30
                )
                if reply.status_code != 200:
                    raise RuntimeError(
                        f"private server did not flush ({reply.status_code})"
                    )
                conn.send("clear")
                continue
            pic, text, effort, limit = job
            result = answer(
                client, pic, text, effort, limit, a.cut, emit, a.history, adaptive
            )
            conn.send(("end", result))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=int, required=True)
    p.add_argument("--cut", type=int, required=True)
    p.add_argument("--style")
    p.add_argument("--adaptive")
    p.add_argument("--history", type=int, default=1)
    serve(p.parse_args())
