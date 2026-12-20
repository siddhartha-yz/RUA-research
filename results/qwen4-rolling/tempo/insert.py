"""Qwen4: one live generation, interrupted by an actual camera frame.

No evaluator code or goal in this process. No transcript or token IDs leave
the process. A request that ended too soon is accounted for as a cold restart.
"""

import argparse
import sys
import time
import uuid
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
from language import CODES, Talk

NOW = time.perf_counter_ns


def event_module():
    try:
        import stream_event
    except ImportError:
        sys.path.append(str(Path(__file__).resolve().parents[1] / "decision"))
        import stream_event
    return stream_event


def rpc(client, path, **args):
    r = client.http.post(client.base + "/" + path, json=args, timeout=(4, 20))
    if r.status_code != 200:
        raise RuntimeError(f"{path} status {r.status_code}")
    return r.json() if path == "open_session" else None


def session(client, pipe, job, send):
    picture, problem, mode, limit, budget, wording = job
    control = mode in ("stream", "wait", "mask", "cut")
    off = mode == "off"
    assert not client.ora or not control
    assert control or mode in ("fresh", "off", "late")
    gate = event_module() if control else None
    begin = NOW()
    first = None
    stop = client.stop
    first_answer = None
    raw_tokens = []
    prefix = []
    measured = []
    observed = None
    emitted_pick = False
    update_sent = arrived = notify = interrupted = 0
    event_state = None
    close_due = False
    key = page = None
    tokens_before_update = 0
    native_first = None

    def wait_for_frame():
        nonlocal observed, update_sent, arrived
        if observed is None:
            if not pipe.poll(30):
                raise TimeoutError("camera exposure")
            update_sent, observed = pipe.recv()
            arrived = NOW()
            assert 0 < update_sent <= arrived and observed.shape == picture.shape

    def finish_session():
        nonlocal page, close_due
        if page is not None:
            page[0] = 0
            page.close()
            page = None
        if close_due:
            rpc(client, "close_session", session_id=key)
            close_due = False

    def open_key():
        nonlocal key, page, close_due
        key = uuid.uuid4().hex
        assert (
            rpc(
                client,
                "open_session",
                capacity_of_str_len=8192,
                session_id=key,
                streaming=True,
            )
            == key
        )
        close_due = True
        page = gate.connect()
        gate.bind(page, key)

    def generate(ids, im, cap, history, pre, disable=False):
        nonlocal \
            first, \
            first_answer, \
            notify, \
            emitted_pick, \
            native_first, \
            tokens_before_update
        trace = {}
        params = {"session_params": {"id": key}, "cache_salt": key} if close_due else {}
        output = []
        when = NOW()
        last_stop = 0 if disable else None
        times = []
        inc = len(ids) + (71 if im is not None else 0)
        for stamp, seq, h in client.stream(ids, im, cap, measure=trace, **params):
            assert len(seq) == len(output) + 1
            output = seq
            times.append(stamp)
            if first is None:
                first = stamp
            if pre:
                if not emitted_pick:
                    send(("pick", stamp, 1, h))
                    emitted_pick = True
                if observed is None and pipe.poll(0):
                    wait_for_frame()
                    tokens_before_update = len(seq)
                    if control:
                        notify = gate.notify(page)
                        assert notify >= arrived
                continue
            if native_first is None:
                native_first = stamp
            if last_stop is None and seq[-1] == stop:
                last_stop = len(seq)
            if first_answer is None and last_stop is not None and len(seq) > last_stop:
                if (
                    client.ora
                    and not client.encoder.tok.decode(
                        seq[last_stop:], skip_special_tokens=True
                    ).strip()
                ):
                    continue
                first_answer = stamp
                send(("dest", stamp, len(prefix) + len(seq), h))
        end = NOW()
        assert output and trace["prompt"] == history + inc
        if history:
            assert trace["cached"] == history - 1
        measured.append(
            {
                "history": history,
                "added": inc,
                "cached": trace["cached"],
                "written": len(output),
                "request": when,
                "first": times[0],
                "done": end,
            }
        )
        return output, last_stop

    try:
        if mode != "late":
            if control:
                open_key()
            ids = client.tokenize(problem, "low")
            n = 1 if mode in ("fresh", "off") else budget
            if control:
                n += (-(len(ids) + 71 + n - 1)) % 4
            prefix, _ = generate(ids, picture, n, 0, True)
        if observed is None:
            tokens_before_update = len(prefix)
            wait_for_frame()
        if control:
            event_state = gate.ack(page)
            page[0] = 0
            if event_state is not None:
                stamp, interrupted, count = event_state
                assert stamp == notify and count == len(prefix) and interrupted >= stamp
        hist = sum(z["added"] + z["written"] for z in measured)
        active = bool(
            control and mode != "cut" and stop not in prefix and event_state is not None
        )
        if active:
            assert (hist - 1) % 4 == 0
            enc = client.encoder

            def words(txt):
                return enc.chars(txt, allow_special=False)

            if wording == "plain":
                before = "\n[Live update. The latest table and wrist views are here.]\n"
                after = "\n[Use this new image to choose the ticket owner. Continue reasoning.]\n"
            elif wording == "brief":
                before = "\n[Updated cameras]\n"
                after = "\n[Use the plate color here.]\n"
            elif wording == "picture":
                before = after = "\n"
            else:
                raise ValueError("prompt")
            ids = words(before) + enc.end[:-1] + words(after)
        else:
            finish_session()
            hist = 0
            ids = client.tokenize(problem, "off" if off else "low")
        view = picture if mode == "mask" else observed
        raw_tokens, cut = generate(ids, view, limit - len(prefix), hist, False, off)
        finished = NOW()
        visible = -1
        if cut is not None:
            content = client.encoder.tok.decode(
                raw_tokens[cut:], skip_special_tokens=True
            ).strip()
            if len(content) == 1 and content in CODES:
                visible = CODES.index(content)
        thinking_post = len(raw_tokens) if cut is None else cut
        thinking_pre = prefix.index(stop) + 1 if stop in prefix else len(prefix)
        return {
            "first_token": first,
            "begin": begin,
            "finished": finished,
            "formatted": visible,
            "off": off,
            "thinking": thinking_pre + thinking_post,
            "words": len(prefix) + len(raw_tokens),
            "partial": emitted_pick,
            "pre_words": len(prefix),
            "before_delivery": tokens_before_update,
            "pre_complete": stop in prefix,
            "active": active,
            "alert": bool(notify),
            "turns": measured,
            "update_sent": update_sent,
            "arrived": arrived,
            "notify": notify,
            "interrupted": interrupted,
            "first_after": native_first,
            "post_words": len(raw_tokens),
            "post_think": thinking_post,
        }
    finally:
        finish_session()


def worker(a):
    from respond import answer

    pipe = Connection(a.sock)
    try:
        client = Talk()
        answer(
            client,
            np.zeros((128, 256, 3), "u1"),
            "Move the bowl to the plate.",
            "off",
            6,
            1,
            lambda *x: None,
        )
        pipe.send({"ready": True})
        while True:
            job = pipe.recv()
            if job is None:
                break
            if isinstance(job, str):
                assert job == "clear"
                res = client.http.post(
                    client.base + "/flush_cache", params={"timeout": 10}, timeout=30
                )
                if res.status_code != 200:
                    raise RuntimeError("flush failed")
                pipe.send("clear")
                continue
            pipe.send(("end", session(client, pipe, job, pipe.send)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=int, required=True)
    worker(p.parse_args())
