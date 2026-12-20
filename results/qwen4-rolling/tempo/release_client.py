"""One LM utterance: a forecast at prefill, and a pair of late, pre-word states.

The motor never receives a parsed word. A comma and the thinking boundary
identify where to sample hidden states, independently of which product is named.
No environment, score function, or answer key is imported by the live process.
"""

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
from bag_language import Shop, monitor

NOW = time.perf_counter_ns


def prompt(task):
    return (
        "Two cameras show the table and the gripper. You have to pack two products in order. "
        "If the first product is immediately clear, identify it at once. Otherwise leave it pending and work it out. "
        "Carefully solve the entire request and verify the order. Keep the calculations concise.\n"
        + task
        + "\nReturn only two product names IN PICKUP ORDER, separated by a single comma. "
        "Start with the name of the first product without an article."
    )


CUE = "First item (name or pending):"


class Checkpoint(Shop):
    def __init__(self):
        super().__init__("normal")
        self.separators = set()
        for marker in (",", ", ", ",\n", " ,"):
            t = self.encoder.chars(marker, allow_special=False)
            if len(t) == 1:
                self.separators.add(t[0])
        assert self.separators

    def inputs(self, task, style, effort):
        assert style in ("offer", "plain")
        cue = (
            self.encoder.chars(CUE, allow_special=False)
            if style == "offer" and effort != "off"
            else []
        )
        line = "\n" + prompt(task)
        if self.ora:
            contents = [{"type": "image"}, {"type": "text", "text": line}]
            text = self.encoder.tok.apply_chat_template(
                [{"role": "user", "content": contents}],
                add_generation_prompt=True,
                enable_thinking=effort != "off",
                tokenize=False,
            )
            assert text.endswith("</think>\n\n" if effort == "off" else "<think>\n")
            tokens = self.encoder.chars(text)
            assert tokens.count(248056) == 1
            return tokens + cue
        first, last = self.forms[effort]
        words = self.encoder.chars(line, allow_special=False)
        return first + words + last + cue

    def decide(self, frame, task, style, effort, cap, send=None):
        start = NOW()
        seq = self.inputs(task, style, effort)
        marks = {}
        boundary = 0 if effort == "off" else -1
        confirmed = -1
        trace = {}
        stamps = {}
        first = []
        for stamp, ids, h in self.stream(seq, frame, cap, measure=trace):
            n = len(ids)
            if n == 1:
                marks["open"] = h
                stamps["open"] = stamp
                if send is not None and effort != "off":
                    send(("front", stamp, 1, h[None]))
            if n <= 16:
                first.append(h)
                if n == 16:
                    marks["mean"] = np.mean(first, axis=0, dtype="f")
            if boundary < 0 and ids[-1] == self.stop:
                boundary = n
                continue
            if boundary >= 0 and n > boundary and "first" not in marks:
                if (
                    self.ora
                    and not self.encoder.tok.decode(
                        ids[boundary:], skip_special_tokens=True
                    ).strip()
                ):
                    continue
                marks["first"] = h
                stamps["first"] = stamp
            if (
                confirmed < 0
                and "first" in marks
                and boundary >= 0
                and n > boundary + 1
                and ids[-2] in self.separators
            ):
                marks["second"] = h
                stamps["second"] = stamp
                confirmed = n
                if send is not None:
                    send(("both", stamp, n, np.stack([marks["first"], h])))
        final = (
            self.encoder.tok.decode(ids[boundary:], skip_special_tokens=True).strip()
            if 0 <= boundary < n
            else ""
        )
        meta = dict(
            begin=start,
            finished=NOW(),
            style=style,
            effort=effort,
            width=self.width,
            n=n,
            think_end=boundary,
            answer_at=confirmed,
            monitor=monitor(final, "normal"),
            **trace,
        )
        meta["marks"] = {k: round((ts - start) / 1e6, 5) for k, ts in stamps.items()}
        return meta, marks


def record(a):
    from transformers import AutoTokenizer

    assert AutoTokenizer
    tasks = json.loads(a.tasks.read_bytes())
    assert len(tasks) == len({(q["case"], q["pair"]) for q in tasks})
    assert {q["split"] for q in tasks} in ({"train"}, {"dev"})
    random.Random(64920).shuffle(tasks)
    local = threading.local()

    def one(item):
        j, q = item
        stem = a.dest / q["split"] / f"{q['case']:03d}-{q['pair']:02d}"
        if stem.with_suffix(".json").is_file():
            return
        stem.parent.mkdir(exist_ok=True, parents=True)
        if not hasattr(local, "model"):
            local.model = Checkpoint()
        with np.load(a.views / f"{q['layout']}.npz") as z:
            frame = z["pic"]
        r, h = local.model.decide(frame, q["question"], a.style, a.effort, a.limit)
        r.update(
            {k: q[k] for k in ("case", "pair", "layout", "code", "split", "family")}
        )
        r.pop("begin")
        r.pop("finished")
        tmp = stem.with_suffix(".partial.npz")
        np.savez(tmp, **h)
        tmp.replace(stem.with_suffix(".npz"))
        tmp = stem.with_suffix(".part")
        tmp.write_text(json.dumps(r, allow_nan=False))
        tmp.replace(stem.with_suffix(".json"))
        print(
            j,
            len(tasks),
            r["n"],
            r["answer_at"],
            int(r["monitor"] == r["code"]),
            flush=True,
        )

    if a.jobs > 1:
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(one, enumerate(tasks)))
    else:
        for v in enumerate(tasks):
            one(v)


def serve(a):
    conn = Connection(a.sock)
    try:
        model = Checkpoint()
        model.decide(
            np.zeros((128, 256, 3), "u1"), "Pack milk and butter.", "plain", "off", 8
        )
        conn.send({"ready": True, "width": model.width})
        while True:
            job = conn.recv()
            if job is None:
                break
            if isinstance(job, str):
                assert job == "clear"
                req = model.http.post(
                    model.base + "/flush_cache", params={"timeout": 10}, timeout=30
                )
                assert req.ok
                conn.send("clear")
            else:
                frame, task, cap = job
                meta, _ = model.decide(frame, task, a.style, a.effort, cap, conn.send)
                assert not meta["cached"]
                conn.send(("end", meta))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--style", choices=("offer", "plain"), default="offer")
    p.add_argument("--effort", choices=("off", "high"), default="high")
    p.add_argument("--sock", type=int)
    p.add_argument("--dest", type=Path)
    p.add_argument("--tasks", type=Path)
    p.add_argument("--views", type=Path, default=Path("bag-views"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--limit", type=int, default=1536)
    a = p.parse_args()
    if a.sock is not None:
        serve(a)
    else:
        record(a)
