"""Record activations when Qwen4 receives no menu of robotics commands.

This collector never stores reasoning text or token IDs. The final answer is
scored for an independent monitor after generation, never passed to a motor.
Use one private instance. Never mix the concurrent collector with timing runs.
"""

import argparse
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from collect import bank, rgb
from language import Talk

STYLE = {
    "both": "Answer briefly with the destination first and then the item being moved. Start with the place name without an article.",
    "where": "Name the final destination only. Start with the place name, without an article.",
    "full": "Write the final delivery as a brief command with the item and place.",
    "action": "Give a short answer. What should be done?",
}


def request(body, style="where"):
    if style == "precise":
        return (
            "The two cameras show the table and wrist. Solve the request exactly. "
            "In your reasoning, compute each result separately, keeping it next to the item "
            "or place it belongs to. Show the necessary calculations compactly. "
            "Compare the results and check the selected item and destination.\n"
            + body
            + "\n"
            + STYLE["both"]
        )
    if style == "verify":
        return (
            "The cameras show the table and gripper. Solve the request step by step. "
            "Check each candidate using every condition, compare the final results, "
            "and verify your choice against the original request. Keep your thinking concise.\n"
            + body
            + "\n"
            + STYLE["both"]
        )
    return (
        "The cameras show the table and gripper. Think through the request carefully and concisely.\n"
        + body
        + "\n"
        + STYLE[style]
    )


class Natural(Talk):
    def __init__(self, style="where"):
        super().__init__()
        self.style = style

    def tokenize(self, question, effort):
        return self.ids(question, effort, self.style)

    def check_text(self, text):
        return monitor(text)

    def ids(self, text, effort="low", style="where"):
        if self.ora:
            content = [
                {"type": "image"},
                {"type": "text", "text": "\n" + request(text, style)},
            ]
            stream = self.encoder.tok.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                enable_thinking=effort != "off",
                tokenize=False,
            )
            seq = self.encoder.chars(stream)
            assert seq.count(248056) == 1
            assert stream.endswith("</think>\n\n" if effort == "off" else "<think>\n")
            return seq
        first, last = self.forms[effort]
        prompt = request(text, style)
        return first + self.encoder.chars("\n" + prompt, allow_special=False) + last


def monitor(text):
    # Only a descriptive end-of-generation measurement. No robot interface.
    s = " ".join(re.findall(r"[a-z]+", text.lower()))
    hits = [
        k
        for k, alts in enumerate(
            (("plate",), ("stove",), ("cabinet", "drawer"), ("rack",))
        )
        if any(x in s.split() for x in alts)
    ]
    return hits[0] if len(hits) == 1 else -1


def destination_id(y):
    return y if y < 4 else 2


def collect(client, frame, problem, style, effort, limit):
    prompt = client.ids(problem, effort, style)
    stop = 0 if effort == "off" else -1
    hidden = []
    millis = []
    content = -1
    for stamp, ids, h in client.stream(prompt, frame, limit):
        assert len(ids) == len(hidden) + 1
        if ids[-1] == client.stop and stop < 0:
            stop = len(ids)
        if (
            content < 0
            and 0 <= stop < len(ids)
            and (
                not client.ora
                or client.encoder.tok.decode(
                    ids[stop:], skip_special_tokens=True
                ).strip()
            )
        ):
            content = len(ids) - 1
        hidden.append(h.astype("f2"))
        millis.append(stamp)
    n = len(hidden)
    visible = ""
    if 0 <= stop < n:
        visible = client.encoder.tok.decode(
            ids[stop:], skip_special_tokens=True
        ).strip()
    row = {
        "n": n,
        "ready": 0 <= content < n,
        "stop": content,
        "think_end": stop,
        "width": client.width,
        "monitor": monitor(visible),
        "effort": effort,
        "style": style,
    }
    return row, {
        "h": np.stack(hidden),
        "dt": np.round((np.asarray(millis) - millis[0]) / 1e6, 4),
    }


def generate(a, model, source=bank):
    a.image_map = json.loads(a.image_map.read_bytes()) if a.image_map else {}
    items = [x for x in source(a) if a.both or x[2] == "low"]
    if getattr(a, "high", False):
        assert not model.ora and not any(x[2] == "off" for x in items)
        items = [(q, f, "high") for q, f, _ in items]
    random.Random(7451243).shuffle(items)
    if a.maximum is not None:
        items = items[: a.maximum]
    root = a.out / a.style / a.split
    root.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def one(ix):
        k, (q, f, effort) = ix
        name = f"{q['family']}-{q['case']:04d}-{q['pair']}-{effort}"
        path = root / name
        if path.with_suffix(".json").exists():
            return
        if not hasattr(local, "client"):
            local.client = model if a.parallel == 1 else Natural()
        record, data = collect(
            local.client, rgb(f), q["question"], a.style, effort, a.limit
        )
        fields = ("split", "family", "case", "pair", "goal", "object")
        record.update(
            {j: q[j] for j in fields}, img=f.parent.name, site=destination_id(q["goal"])
        )
        if "shared" in q:
            record["shared"] = q["shared"]
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path.with_suffix(".npz"))
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(path.with_suffix(".json"))
        print(
            k,
            len(items),
            name,
            record["n"],
            record["stop"],
            record["monitor"] == record["site"],
            flush=True,
        )

    if a.parallel == 1:
        for ix in enumerate(items):
            one(ix)
    else:
        # Threads own clients. Requests may share server prefixes but not conversation state.
        with ThreadPoolExecutor(max_workers=a.parallel) as ex:
            list(ex.map(one, enumerate(items)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("dev", "train"))
    p.add_argument("out", type=Path)
    p.add_argument("--image-map", type=Path)
    p.add_argument("--style", choices=(*STYLE, "verify", "precise"), default="where")
    p.add_argument("--maximum", type=int)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--limit", type=int, default=896)
    p.add_argument("--count", type=int, default=80)
    p.add_argument("--both", action="store_true")
    p.add_argument("--high", action="store_true")
    a = p.parse_args()
    generate(a, Natural())
