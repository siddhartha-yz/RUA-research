"""One continuous utterance. Use the hidden vectors before the words, never the decoded product names, to drive the motors."""

import argparse
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from language import Talk

DEPTHS = (1, 4, 8, 16, 32, 64, 96, 128)
WORDS = ("soup", "cheese", "tomato", "ketchup", "orange", "milk", "butter")


def request(q, style="reverse"):
    normal = "Give the first pickup first and the second pickup last."
    reverse = (
        "Report them in REVERSE order: the SECOND pickup first, then the FIRST pickup."
    )
    assert style in ("reverse", "normal")
    return (
        "The images show the table and gripper. Identify the first pickup immediately. "
        "Work out the other pickup carefully. If the request gives no order, use the order of mention. "
        "Check the reasoning and both items, keeping your thinking concise.\n"
        + q
        + "\nAnswer with just two product names, separated by a comma. "
        + (normal if style == "normal" else reverse)
    )


def monitor(visible, style):
    # Evaluate once decoding has finished. Never feed the result to a policy.
    body = re.findall("[a-z]+", visible.lower())
    observed = [str(WORDS.index(x)) for x in body if x in WORDS]
    if len(observed) != 2:
        return ""
    return "".join(observed if style == "normal" else reversed(observed))


class Shop(Talk):
    def __init__(self, style="reverse"):
        super().__init__()
        self.style = style

    def tokenize(self, question, effort):
        cue = self.style == "commit"
        line = "\n" + request(question, "reverse" if cue else self.style)
        if self.ora:
            assert not cue
            stream = self.encoder.tok.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": line}],
                    }
                ],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=effort != "off",
            )
            ids = self.encoder.chars(stream)
            assert ids.count(248056) == 1 and stream.endswith(
                "</think>\n\n" if effort == "off" else "<think>\n"
            )
            return ids
        pre, post = self.forms[effort]
        ids = pre + self.encoder.chars(line, allow_special=False) + post
        if cue and effort != "off":
            # Same open clause for every trial. It contains no object or
            # action label. Read the hidden state before the next word.
            ids += self.encoder.chars(
                "The first product to put in the basket is the", allow_special=False
            )
        return ids

    def solve(self, frame, question, effort, limit, hook=None):
        tick = time.perf_counter_ns()
        seq = self.tokenize(question, effort)
        end = 0 if effort == "off" else -1
        answer = -1
        marks = {}
        stamp = []
        rows = []
        first_data = {}
        for ts, ids, h in self.stream(seq, frame, limit, measure=first_data):
            n = len(ids)
            assert n == len(rows) + 1
            rows.append(h)
            stamp.append(ts)
            if end < 0 and ids[-1] == self.stop:
                end = n
            ready = (
                answer < 0
                and 0 <= end < n
                and (
                    not self.ora
                    or bool(
                        self.encoder.tok.decode(
                            ids[end:], skip_special_tokens=True
                        ).strip()
                    )
                )
            )
            if ready:
                answer = n
            if hook is not None and (answer < 0 or ready):
                hook(ts, n, rows, bool(ready))
            if n in DEPTHS and (answer < 0 or ready):
                marks[f"m{n}"] = np.mean(rows, axis=0)
            if ready:
                marks["last"] = h
                for s in (8, 16, 32, 64):
                    marks[f"z{s}"] = np.mean(rows[-s:], axis=0)
        text = (
            self.encoder.tok.decode(ids[end:], skip_special_tokens=True).strip()
            if 0 <= end < n
            else ""
        )
        done = time.perf_counter_ns()
        response = {
            "ttft_ms": round((stamp[0] - tick) / 1e6, 4),
            "decision_ms": round((stamp[answer - 1] - tick) / 1e6, 4)
            if answer > 0
            else None,
            "ms": round((done - tick) / 1e6, 4),
            "n": n,
            "answer_at": answer,
            "think_end": end,
            "width": self.width,
            "monitor": monitor(text, self.style),
            "effort": effort,
            "style": self.style,
            **first_data,
        }
        return response, marks


def run(a):
    # Materialize the lazy tokenizer import before starting client threads.
    from transformers import AutoTokenizer

    assert AutoTokenizer is not None
    instances = json.loads(a.source.read_bytes())
    reqs = [(r, effort) for r in instances for effort in a.efforts]
    random.Random(421444).shuffle(reqs)
    root = a.dest / a.style
    local = threading.local()
    assert not any(r["split"] == "test" for r in instances)

    def work(arg):
        j, (r, effort) = arg
        name = root / effort / r["split"] / f"{r['case']:04d}-{r['pair']:02d}"
        if name.with_suffix(".json").exists():
            return
        name.parent.mkdir(exist_ok=True, parents=True)
        if not hasattr(local, "agent"):
            local.agent = Shop(a.style)
        with np.load(a.views / f"{r['layout']}.npz") as z:
            image = z["pic"]
        res, vec = local.agent.solve(
            image, r["question"], effort, 96 if effort == "off" else a.limit
        )
        res.update(
            {k: r[k] for k in ("case", "pair", "layout", "code", "split", "family")}
        )
        temp = name.with_suffix(".partial.npz")
        np.savez(temp, **{k: v.astype("f2") for k, v in vec.items()})
        temp.replace(name.with_suffix(".npz"))
        temp = name.with_suffix(".part")
        temp.write_text(json.dumps(res, allow_nan=False))
        temp.replace(name.with_suffix(".json"))
        print(
            j,
            len(reqs),
            effort,
            res["n"],
            res["answer_at"],
            int(res["monitor"] == res["code"]),
            flush=True,
        )

    if a.jobs == 1:
        for arg in enumerate(reqs):
            work(arg)
    else:
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(work, enumerate(reqs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--views", type=Path, default=Path("bag-views"))
    p.add_argument(
        "--style", default="reverse", choices=("reverse", "normal", "commit")
    )
    p.add_argument("--limit", type=int, default=1536)
    p.add_argument("--efforts", nargs="+", default=["high", "off"])
    p.add_argument("--jobs", type=int, default=4)
    run(p.parse_args())
