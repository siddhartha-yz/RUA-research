"""Pass two causal activations, not text decisions, to the motor readout."""

import argparse
import time
from multiprocessing.connection import Connection

import numpy as np
from language import CODES, Talk


def answer(client, image, problem, effort, limit, cut, emit):
    start = time.perf_counter_ns()
    ids = client.tokenize(problem, effort)
    pool = np.zeros(client.width, dtype="f")
    nfill = 0
    first = None
    stop = 0 if effort == "off" else None
    answer_at = 0
    seen = 0
    picked = False
    for now, tok, h in client.stream(ids, image, limit):
        seen += 1
        n = len(tok)
        if first is None:
            first = now
        if stop is None and client.stop in tok:
            stop = tok.index(client.stop) + 1
        if stop is None and n <= cut:
            pool += h
            nfill += 1
            if n == cut:
                assert nfill == cut
                emit("pick", now, n, pool / float(nfill))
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
            emit("dest", now, n, h)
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
            result = answer(client, pic, text, effort, limit, a.cut, emit)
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
    serve(p.parse_args())
