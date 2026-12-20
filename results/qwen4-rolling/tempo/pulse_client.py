"""Qwen4 / Ora client for five periodic RGB samples. No simulator or task generator.

The action channel sends normalized hidden states before generating the answer.
Do not return model token streams, private rationale text, or frame interpretations.
"""

import argparse
import os
import time
import uuid
from collections import deque
from multiprocessing.connection import Connection

import numpy as np
from ground import Natural, monitor
from insert import event_module, rpc
from respond import answer

NOW = time.perf_counter_ns
VISION = [248053, 248056, 248054]
OPEN = (
    "This is the starting view. Four more camera samples will arrive, spaced half a second apart. "
    "Begin solving what you can now. Use every view. Wait for sample 5 before answering."
)
FINAL = (
    "This is the last of five consecutive views. Use this view and all earlier ones. "
    "Now give the destination first and item second."
)
BATCH = (
    "These five consecutive views cover the first two seconds, including the starting view. "
    "Use every view. Now give the destination first and item second."
)


def multiple(c, order, effort):
    base = c.tokenize(order + "\n" + BATCH, effort)
    slot = base.index(248056) - 1
    assert base[slot : slot + 3] == VISION
    return base[:slot] + VISION * 5 + base[slot + 3 :]


def update(c, mode, j, effort):
    text = c.encoder.chars
    comment = FINAL if j == 4 else f"Sample {j + 1} of 5. Continue."
    x = text("\n" + comment + "\n", allow_special=False)
    if mode == "role":
        return (
            text("</think><|im_end|>\n", allow_special=True)
            + c.encoder.start
            + VISION
            + x
            + c.forms[effort][1]
        )
    assert mode in ("stream", "brief", "stale", "burst", "tape")
    return text("\n[New camera sample]\n", allow_special=False) + VISION + x


def perform(c, pipe, job):
    frame, order, mode, effort, limit = job
    continuous = mode in ("stream", "brief", "stale", "role", "burst", "tape")
    paced = continuous and mode not in ("brief", "burst", "tape")
    assert not continuous or not c.ora
    sync_spec = os.getenv("TEMPO_SPEC_EVENT") == "1"
    if continuous and os.getenv("TEMPO_MTP") == "1":
        assert paced and sync_spec
    assert continuous or mode in ("movie", "wait", "still", "off", "last")
    gate = event_module() if paced else None
    begin = NOW()
    first = None
    key = page = None
    observed = [frame]
    deliveries = []
    turns = []
    state_rows = deque(maxlen=16)
    fallback = False
    committed = 0

    def receive():
        if not pipe.poll(30):
            raise TimeoutError("Frozen camera producer")
        n, sent, rgb = pipe.recv()
        assert (
            n == len(observed) and n <= 4 and rgb.shape == frame.shape and sent <= NOW()
        )
        observed.append(rgb)
        deliveries.append({"sample": n, "sent": sent, "received": NOW()})

    def close():
        nonlocal page, key
        if page is not None:
            page[0] = 0
            page.close()
            page = None
        if key is not None:
            rpc(c, "close_session", session_id=key)
            key = None

    def turn(ids, view, ncap, j, last, disable=False):
        nonlocal first, committed
        history = committed if key else 0
        added = len(ids) + 71 * (len(view) if isinstance(view, list) else 1)
        if key and not last:
            ncap += (1 - history - added - ncap) % 4
        notify = None
        params = {"session_params": {"id": key}, "cache_salt": key} if key else {}
        trace = {}
        output = []
        start = NOW()
        first_stamp = None
        cut = 0 if disable else -1
        at = None
        state_rows.clear()
        for stamp, seq, h in c.stream(ids, view, ncap, measure=trace, **params):
            assert len(seq) == len(output) + 1
            output = seq
            n = len(seq)
            if first is None:
                first = stamp
            if first_stamp is None:
                first_stamp = stamp
            state_rows.append(h)
            if cut < 0 and seq[-1] == c.stop:
                cut = n
            if j == 0 and n == 16 and not last:
                v = np.mean(np.stack(state_rows), axis=0, dtype="f")
                if mode != "wait":
                    pipe.send(("pick", stamp, n, np.tile(v, 2)))
            if not last and paced and notify is None and pipe.poll(0):
                receive()
                assert len(observed) == j + 2
                notify = gate.notify(page)
            if last and at is None and cut >= 0 and n > cut:
                if (
                    c.ora
                    and not c.encoder.tok.decode(
                        seq[cut:], skip_special_tokens=True
                    ).strip()
                ):
                    continue
                at = n
                avg = np.mean(np.stack(state_rows), axis=0, dtype="f")
                pipe.send(("dest", stamp, n, np.r_[h, avg]))
        end = NOW()
        assert output and trace["prompt"] == history + added
        if history:
            assert trace["cached"] == history - 1
        ack = None
        if page is not None:
            ack = gate.ack(page)
            page[0] = 0
            if ack is not None:
                assert ack[0] == notify and ack[2] == len(output) and ack[1] >= notify
        committed = history + added + len(output)
        turns.append(
            {
                "index": j,
                "request": start,
                "first": first_stamp,
                "done": end,
                "history": history,
                "added": added,
                "cached": trace["cached"],
                "written": len(output),
                "cap": ncap,
                "cut": cut,
                "answer_at": at,
                "notify": notify,
                "interrupted": ack[1] if ack else None,
            }
        )
        return output, cut

    try:
        if continuous:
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
            if paced:
                page = gate.connect()
                gate.bind(page, key)
        first_ids = c.tokenize(order + "\n" + OPEN, effort)
        for j in range(4 if continuous else 1):
            if len(observed) <= j:
                receive()
            ids = first_ids if not j else update(c, mode, j, effort)
            cap = 384 if paced else (16 if j == 0 else 2)
            if mode in ("burst", "tape"):
                cap = 48
            pic = frame if mode in ("stale", "tape") else observed[j]
            prev, cut = turn(ids, pic, cap, j, False)
            if continuous and (
                cut >= 0
                or (sync_spec and turns[-1]["interrupted"] is None)
                or (committed - 1) % 4
                or (len(prev) < turns[-1]["cap"] and not turns[-1]["interrupted"])
            ):
                close()
                fallback = True
                break
        while len(observed) < 5:
            receive()
        if key:
            image = frame if mode in ("stale", "tape") else observed[4]
            out, stop = turn(update(c, mode, 4, effort), image, limit, 4, True)
        else:
            final_effort = "off" if mode == "off" else effort
            if mode == "last":
                ids = c.tokenize(
                    order + "\nLast camera sample. Decide now.", final_effort
                )
                images = observed[-1]
            else:
                ids = multiple(c, order, final_effort)
                images = [frame] * 5 if mode in ("still", "stale", "tape") else observed
            out, stop = turn(ids, images, limit, 4, True, mode == "off")
        watched = first_site = -1
        if stop >= 0:
            visible = c.encoder.tok.decode(out[stop:], skip_special_tokens=True).strip()
            watched = monitor(visible)
            # Some answers mention both places in a justification. Keep the strict
            # whole-response score, plus a separately labeled opening-word check.
            first_site = monitor(" ".join(visible.split()[:4]))
        return {
            "first_token": first,
            "begin": begin,
            "finished": NOW(),
            "mode": mode,
            "effort": effort,
            "ora": c.ora,
            "mtp": os.getenv("TEMPO_MTP") == "1",
            "deliveries": deliveries,
            "turns": turns,
            "streamed": bool(key),
            "fallback": fallback,
            "place_monitor": watched,
            "opening_site": first_site,
        }
    finally:
        close()


def worker(sock):
    pipe = Connection(sock)
    try:
        c = Natural("verify")
        answer(
            c,
            np.zeros((128, 256, 3), "u1"),
            "Put the bowl on the plate.",
            "off",
            6,
            16,
            lambda *x: None,
        )
        pipe.send({"ready": True})
        while True:
            job = pipe.recv()
            if job is None:
                break
            if isinstance(job, str):
                assert job == "clear"
                r = c.http.post(
                    c.base + "/flush_cache", params={"timeout": 10}, timeout=30
                )
                if not r.ok:
                    raise RuntimeError("Flush failed")
                pipe.send("clear")
            else:
                pipe.send(("end", perform(c, pipe, job)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=int, required=True)
    worker(p.parse_args().sock)
