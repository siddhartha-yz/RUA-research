"""Compare wall-clock preemption with periodic empty continuations."""

import argparse
import json
import os
import random
import threading
import time
import uuid
from pathlib import Path

import stream_event
from stream_run import CODES, LIMIT, STOP, Study, clock, orders, plan_request

MODES = ["poll16", "poll48", "notify"]
SIZES = {"poll16": 16, "poll48": 48, "notify": 160}


class Delivery:
    def __init__(self, page, delay, use_event):
        self.page = page
        self.delay = delay
        self.use_event = use_event
        self.started = threading.Event()
        self.cancel = threading.Event()
        self.when = None
        self.thread = threading.Thread(target=self.work)
        self.thread.start()

    def start(self, stamp):
        self.target = stamp + self.delay / 1000
        self.started.set()

    def work(self):
        self.started.wait()
        if self.cancel.is_set() or self.cancel.wait(max(0, self.target - clock())):
            return
        if self.use_event:
            self.when = stream_event.notify(self.page) / 1e9
        else:
            self.when = clock()

    def close(self):
        self.cancel.set()
        self.started.set()
        self.thread.join()


def ms(x):
    return round(x * 1000, 3)


class EventStudy(Study):
    def run_event(self, case, latest, mode, change, delay):
        text = plan_request(self.initial[case["scene"]], case["request"])
        im = self.images[case["scene"]]
        ids = self.pre + self.enc.end[:-1] + self.token("\n" + text) + self.post
        n = SIZES[mode]
        correction = self.token(
            "\n[Urgent correction from user. Replace the previous order with this one in its entirety: "
            + latest["request"]
            + " Answer based on this updated request.]\n"
        )
        key = uuid.uuid4().hex
        sid = self.rpc(
            "open_session", capacity_of_str_len=8192, session_id=key, streaming=True
        )
        assert sid == key
        page = stream_event.connect()
        stream_event.bind(page, key)
        parts = []
        tokens = []
        stamps = []
        use_event = mode == "notify"
        notifier = Delivery(page, delay, use_event)
        history = 0

        def add(inp, k, image=None, first=None):
            nonlocal history
            out, t, part = self.turn(key, inp, k, history, image, first=first)
            parts.append(part)
            history += part["new"] + part["generated"]
            tokens.extend(out)
            stamps.extend(t)

        try:
            start = clock()
            cap = n + (-(len(ids) + 71 + n - 1)) % 4
            add(ids, cap, im, first=notifier.start)
            while (
                not use_event
                and notifier.when is None
                and len(tokens) < 160
                and STOP not in tokens
                and len(tokens) == cap
            ):
                cap += n
                add([], n)
            ready = clock()
            notifier.close()
            state = stream_event.ack(page)
            page[0] = 0
            if state is not None:
                sent_ns, accepted_ns, count = state
                assert use_event and sent_ns / 1e9 == notifier.when
                assert count == len(tokens) and count < cap
                assert sent_ns <= accepted_ns <= round(ready * 1e9) + 1
            arrived = notifier.when
            before = len(tokens)
            signalled = arrived is not None and arrived <= ready
            ok = signalled and STOP not in tokens and (history - 1) % 4 == 0
            if use_event:
                ok = ok and state is not None
            else:
                ok = ok and before == cap
            if ok:
                submit = clock()
                add(correction, LIMIT - before)
            done = clock()
        finally:
            notifier.close()
            page[0] = 0
            page.close()
            self.rpc("close_session", session_id=key)
        code = -1
        if STOP in tokens:
            text = self.enc.tok.decode(
                tokens[tokens.index(STOP) + 1 :], skip_special_tokens=True
            ).strip()
            if text in list(CODES):
                code = CODES.index(text)
        row = {
            "num": case["num"],
            "branch": case["branch"],
            "mode": mode,
            "change": change,
            "delay": delay,
            "parts": parts,
            "signal": ok,
            "ack": state is not None,
            "total": len(tokens),
            "before": before,
            "valid": code != -1,
            "old": code == case["y"],
            "correct": ok and code == latest["y"],
            "initial_ms": ms(stamps[0] - start),
            "total_ms": ms(done - start),
        }
        if signalled:
            row.update(
                actual_ms=ms(arrived - stamps[0]),
                prior=sum(t < arrived for t in stamps[:before]),
                release_ms=ms(ready - arrived),
            )
        if ok:
            row.update(
                submit_ms=ms(submit - arrived),
                next_ms=ms(stamps[before] - arrived),
                answer_ms=ms(done - arrived),
            )
        if state:
            row["observed_ms"] = ms(accepted_ns / 1e9 - arrived)
        return row


def schedule():
    rng = random.Random(12202026)
    source = orders()
    assert len(source) == 48 and all(
        p["num"] == source[i ^ 1]["num"] and p["y"] != source[i ^ 1]["y"]
        for i, p in enumerate(source)
    )
    delays = [rng.randint(220, 540) for _ in range(24)]
    order = list(range(2, len(source)))
    rng.shuffle(order)
    for j in [0, 1] + order:
        block = [(m, x) for m in MODES for x in (False, True)]
        rng.shuffle(block)
        yield [
            (source[j], source[j ^ int(c)], m, c, delays[source[j]["num"]])
            for m, c in block
        ]


def main(args):
    assert (
        time.get_clock_info("perf_counter").implementation
        == time.get_clock_info("monotonic").implementation
    )
    study = EventStudy(args.root, args.images)
    old = []
    if args.out.exists():
        old = [json.loads(line) for line in args.out.read_text().splitlines()]
        assert len(old) % 6 == 0
    with args.out.open("a") as f:
        for idx, block in enumerate(schedule(), -2):
            if 0 <= idx < len(old) // 6:
                for i, (p, q, m, c, d) in enumerate(block):
                    r = old[6 * idx + i]
                    assert (
                        r["num"],
                        r["branch"],
                        r["mode"],
                        r["change"],
                        r["delay"],
                    ) == (p["num"], p["branch"], m, c, d)
                continue
            rows = [study.run_event(*job) for job in block]
            if idx < 0:
                assert all(r["ack"] for r in rows if r["mode"] == "notify")
                print("warm", idx, flush=True)
                continue
            f.write("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            f.flush()
            os.fsync(f.fileno())
            print(
                idx + 1,
                "of 46",
                "signals",
                sum(int(r["signal"]) for r in rows),
                flush=True,
            )
            if idx + 1 >= args.stop:
                break


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stop", type=int, default=46)
    main(p.parse_args())
