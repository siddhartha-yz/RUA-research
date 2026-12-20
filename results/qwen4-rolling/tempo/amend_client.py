"""Interrupt an unfinished utterance on a new text/image pair. No labels or answer codes cross this boundary."""

import argparse
import time
import uuid
from multiprocessing.connection import Connection

import numpy as np
from ground import Natural, monitor, request
from insert import event_module, rpc
from respond import answer

NOW = time.perf_counter_ns


def perform(c, pipe, job):
    frame, order, how, effort, limit = job
    control = how in ("stream", "fresh", "role")
    assert not (control and c.ora)
    gate = event_module() if control else None
    begin = NOW()
    key = page = None
    event = None
    notify = arrived = sender = blocked = 0
    first = None
    delivered = 0
    turns = []
    opening = 16
    saved = None

    def receive():
        nonlocal event, sender, arrived
        if event is None:
            if not pipe.poll(100):
                raise TimeoutError("observation")
            sender, view, words = pipe.recv()
            arrived = NOW()
            assert sender <= arrived and view.shape == frame.shape and words
            event = (view, words)

    def start():
        nonlocal key, page
        session = uuid.uuid4().hex
        assert (
            rpc(
                c,
                "open_session",
                capacity_of_str_len=8192,
                session_id=session,
                streaming=True,
            )
            == session
        )
        key = session
        page = gate.connect()
        gate.bind(page, key)

    def close():
        nonlocal key, page
        if page is not None:
            page[0] = 0
            page.close()
            page = None
        if key is not None:
            rpc(c, "close_session", session_id=key)
            key = None

    def turn(ids, image, ncap, hist, pre):
        nonlocal first, notify, delivered
        trace = {}
        extra = {"session_params": {"id": key}, "cache_salt": key} if key else {}
        tokens = []
        times = []
        when = NOW()
        rows = []
        cut = 0 if effort == "off" else -1
        answer_at = 0
        n_input = len(ids) + 71
        for stamp, seq, h in c.stream(ids, image, ncap, measure=trace, **extra):
            assert len(seq) == len(tokens) + 1
            tokens = seq
            n = len(seq)
            if first is None:
                first = stamp
            times.append(stamp)
            rows.append(h)
            if pre and event is None and pipe.poll(0):
                receive()
                delivered = n
                if control:
                    notify = gate.notify(page)
                    assert notify >= arrived
            if cut < 0 and tokens[-1] == c.stop:
                cut = n
            send = not pre or event is None
            if cut < 0 and n == opening and send:
                v = np.mean(rows, axis=0, dtype="f")
                pipe.send(("start" if pre else "pick", stamp, n, np.tile(v, 2)))
            if cut >= 0 and n > cut and not answer_at:
                if (
                    c.ora
                    and not c.encoder.tok.decode(
                        tokens[cut:], skip_special_tokens=True
                    ).strip()
                ):
                    continue
                answer_at = n
                if send:
                    h2 = np.r_[h, np.mean(rows[-16:], axis=0, dtype="f")]
                    pipe.send(("old" if pre else "dest", stamp, n, h2))
        end = NOW()
        assert tokens and trace["prompt"] == hist + n_input
        if hist:
            assert trace["cached"] == hist - 1
        turns.append(
            {
                "request": when,
                "first": times[0],
                "done": end,
                "added": n_input,
                "cached": trace["cached"],
                "history": hist,
                "written": len(tokens),
                "complete": cut >= 0,
                "thinking": cut if cut >= 0 else len(tokens),
                "answer_at": answer_at,
            }
        )
        return tokens, cut

    try:
        assert how in ("stream", "fresh", "serial", "brief", "role")
        assert how != "brief" or effort != "off"
        if control:
            start()
        seq = c.tokenize(order, effort)
        budget = 16 if how == "brief" else limit
        if control:
            budget -= (len(seq) + 71 + budget - 1) % 4
        prior, _ = turn(seq, frame, budget, 0, True)
        if event is None:
            delivered = len(prior)
            receive()
        if control:
            saved = gate.ack(page)
            page[0] = 0
            if saved is not None:
                at, blocked, count = saved
                assert at == notify and count == len(prior) and blocked >= at
        latest, revision = event
        carry = bool(
            how in ("stream", "role")
            and c.stop not in prior
            and saved is not None
            and effort != "off"
        )
        if carry:
            hist = turns[0]["added"] + len(prior)
            assert (hist - 1) % 4 == 0
            enc = c.encoder
            pre = enc.chars(
                "\n[New views and an updated instruction from the user.]\n",
                allow_special=False,
            )
            post = enc.chars(
                "\n"
                + revision
                + "\n[Follow the revised order. Verify your answer, then give the destination first and the item second.]\n",
                allow_special=False,
            )
            seq = pre + enc.end[:-1] + post
            if how == "role":
                # Retain the earlier unfinished thought in the session, but
                # identify the new input as a user turn, not the model's own words.
                end = enc.chars("</think><|im_end|>\n", allow_special=True)
                assert end[0] == c.stop
                tail = c.forms[effort][1]
                call = request(
                    "The following is the updated instruction. Keep earlier facts when needed. "
                    + revision,
                    "verify",
                )
                pre = end + enc.start + enc.end[:-1]
                seq = pre + enc.chars("\n" + call, allow_special=False) + tail
        else:
            close()
            hist = 0
            seq = c.tokenize(
                order + "\nUpdated instruction from the user. " + revision, effort
            )
        output, stop = turn(seq, latest, limit, hist, False)
        end = NOW()
        watched = -1
        if stop >= 0:
            watched = monitor(
                c.encoder.tok.decode(output[stop:], skip_special_tokens=True).strip()
            )
        return {
            "turns": turns,
            "active": carry,
            "before_delivery": delivered,
            "mode": how,
            "update_sent": sender,
            "arrived": arrived,
            "alert": notify > 0,
            "notify": notify,
            "interrupted": blocked,
            "first_after": turns[1]["first"],
            "pre_complete": turns[0]["complete"],
            "first_token": first,
            "begin": begin,
            "finished": end,
            "words": len(prior) + len(output),
            "thinking": sum(t["thinking"] for t in turns),
            "decision_at": turns[1]["answer_at"],
            "place_monitor": watched,
            "formatted": -1,
            "off": effort == "off",
        }
    finally:
        close()


def worker(args):
    conn = Connection(args.sock)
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
        conn.send({"ready": True})
        while True:
            job = conn.recv()
            if job is None:
                break
            if isinstance(job, str):
                assert job == "clear"
                r = c.http.post(
                    c.base + "/flush_cache", params={"timeout": 10}, timeout=30
                )
                if r.status_code != 200:
                    raise RuntimeError("flush failed")
                conn.send("clear")
                continue
            conn.send(("end", perform(c, conn, job)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=int, required=True)
    worker(p.parse_args())
