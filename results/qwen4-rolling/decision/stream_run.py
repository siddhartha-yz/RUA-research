"""Single-session interrupt test. Store no model text, prompts, raw tokens or media."""

import argparse
import json
import os
import random
import time
import uuid
from pathlib import Path

from encode import pack_unfiltered
from PIL import Image

from client import Agent
from commands import CODES
from orders import orders
from reason import plan_request

clock = time.perf_counter
LIMIT = 768
STEP = 48
STOP = 248069
MODES = ["continue", "empty", "image"]


class Study:
    def __init__(self, root, images):
        self.a = Agent()
        self.url = self.a.url.removesuffix("/generate")
        self.enc = self.a.enc
        data = json.loads((root / "input/pairs.json").read_text())
        self.initial = {row["i"]: row["initial"] for row in data}
        self.images = {
            i: Image.open(images / f"{i:03d}.png").convert("RGB")
            for i in {case["scene"] for case in orders()}
        }
        first, last = self.enc.tok.apply_chat_template(
            [{"role": "user", "content": "__question__"}],
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort="low",
        ).split("__question__")
        self.pre = self.enc.chars(first, allow_special=True)
        self.post = self.enc.chars(last, allow_special=True)
        assert self.post[-1] == 248068
        self.line = self.token("\n")
        assert len(self.line) == 1 and self.enc.end[:-1] == [248053, 248056, 248054]

    def token(self, text):
        return self.enc.chars(text, allow_special=False)

    def rpc(self, path, **obj):
        r = self.a.s.post(self.url + "/" + path, json=obj, timeout=(5, 40))
        r.raise_for_status()
        if r.content and path == "open_session":
            return r.json()

    def turn(self, key, ids, k, history, media=None, first=None):
        if history:
            assert (history - 1) % 4 == 0, "QSA needs complete compression groups"
        expected = history + len(ids) + (71 if media is not None else 0)
        obj = {
            "input_ids": ids,
            "session_params": {"id": key},
            "cache_salt": key,
            "return_prompt_token_ids": True,
            "stream": True,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": k,
                "skip_special_tokens": False,
            },
        }
        if media is not None:
            obj["image_data"] = [pack_unfiltered(media)]
        times = []
        last = None
        with self.a.s.post(self.a.url, stream=True, json=obj, timeout=(5, 75)) as res:
            res.raise_for_status()
            for line in res.iter_lines(chunk_size=256):
                if not line.startswith(b"data:"):
                    continue
                if line.startswith(b"data: [DONE]"):
                    break
                now = clock()
                msg = json.loads(line[5:])
                m = msg["meta_info"]
                length = len(msg["output_ids"])
                assert len(times) <= length <= k
                if first is not None and length and not times:
                    first(now)
                times.extend([now] * (length - len(times)))
                last = msg
        assert last is not None and len(times) > 0
        m = last["meta_info"]
        local = last["prompt_token_ids"]
        if media is None:
            assert local == ids
        else:
            slot = ids.index(248056)
            assert (
                len(local) == len(ids) + 71
                and local[:slot] == ids[:slot]
                and local[slot + 72 :] == ids[slot + 1 :]
            )
        assert m["prompt_tokens"] == expected
        assert m["cached_tokens"] == max(0, history - 1)
        assert len(times) == m["completion_tokens"]
        part = {
            "history": history,
            "new": len(local),
            "cached": m["cached_tokens"],
            "generated": len(times),
        }
        return last["output_ids"], times, part

    def run(self, case, updated, mode, change):
        text = plan_request(self.initial[case["scene"]], case["request"])
        im = self.images[case["scene"]]
        ids = self.pre + self.enc.end[:-1] + self.token("\n" + text) + self.post
        n = STEP + (-(len(ids) + 71 + STEP - 1)) % 4
        end = n + STEP
        assert 48 <= n <= 51
        correction = self.token(
            "\n[Urgent correction from user. Replace the previous order with this one in its entirety: "
            + updated["request"]
            + " Answer based on this updated request.]\n"
        )
        key = uuid.uuid4().hex
        sid = self.rpc(
            "open_session", capacity_of_str_len=8192, session_id=key, streaming=True
        )
        assert sid == key
        parts = []
        times = []
        tokens = []
        history = 0

        def add(inp, capacity, image=None):
            nonlocal history
            out, stamp, part = self.turn(key, inp, capacity, history, image)
            history += part["new"] + len(out)
            parts.append(part)
            tokens.extend(out)
            times.extend(stamp)

        signal = None
        try:
            start = clock()
            add(ids, LIMIT if mode == "fresh" else end if mode == "continue" else n, im)
            if mode in ("empty", "image") and len(tokens) == n and STOP not in tokens:
                if mode == "image":
                    add(self.line + self.enc.end[:-1] + self.line, STEP, im)
                else:
                    add([], STEP)
            sent = mode != "fresh" and len(tokens) == end and STOP not in tokens
            prefix = tuple(tokens[:end])
            if sent:
                signal = clock()
                add(correction, LIMIT - end)
            finish = clock()
        finally:
            self.rpc("close_session", session_id=key)
        code = -1
        if STOP in tokens:
            text = self.enc.tok.decode(
                tokens[tokens.index(STOP) + 1 :], skip_special_tokens=True
            ).strip()
            if text in list(CODES):
                code = CODES.index(text)

        def ms(v):
            return round(1000 * v, 3)

        row = {
            "num": case["num"],
            "branch": case["branch"],
            "mode": mode,
            "change": change,
            "n": n,
            "parts": parts,
            "signal": sent,
            "total": len(tokens),
            "valid": code != -1,
            "old": code == case["y"],
            "correct": code == updated["y"] and (mode == "fresh" or sent),
            "initial_ms": ms(times[0] - start),
            "total_ms": ms(finish - start),
        }
        if sent:
            row.update(
                from_token_ms=ms(times[end - 1] - times[n - 1]),
                interval_first_ms=ms(times[n] - times[n - 1]),
                after_400=sum(float(t - times[n - 1]) <= 0.4 for t in times[n:end]),
                before_ms=ms(signal - start),
                next_ms=ms(times[end] - signal),
                answer_ms=ms(finish - signal),
            )
        return row, prefix


def cases(study, block, rng):
    tasks = [("fresh", False)] + [(m, k) for m in MODES for k in (False, True)]
    rng.shuffle(tasks)
    p, q = block
    rows = []
    prefixes = {}
    for mode, change in tasks:
        row, prefix = study.run(p, q if change else p, mode, change)
        rows.append(row)
        prefixes[mode, change] = prefix
    for row in rows:
        m = row["mode"]
        if m != "fresh":
            row["same_prefix"] = prefixes[m, True] == prefixes[m, False]
            row["same_initial"] = all(
                prefixes[k, j][: row["n"]] == prefixes[m, False][: row["n"]]
                for k in MODES
                for j in (True, False)
            )
            row["same_no_image"] = (
                prefixes["empty", row["change"]] == prefixes["continue", row["change"]]
            )
    return rows


def main(a):
    study = Study(a.root, a.images)
    source = orders()
    assert len(source) == 48 and all(
        p["num"] == source[i ^ 1]["num"] and p["y"] != source[i ^ 1]["y"]
        for i, p in enumerate(source)
    )
    rng = random.Random(20261220)
    schedule = list(range(2, len(source)))
    rng.shuffle(schedule)
    done = 0
    if a.out.exists():
        with a.out.open() as f:
            history = [json.loads(line) for line in f]
        done = len(history) // 7
        assert len(history) == done * 7
        for i, row in enumerate(history):
            p = source[schedule[i // 7]]
            assert (row["num"], row["branch"]) == (p["num"], p["branch"])
    for warm in range(2):
        cases(study, (source[warm], source[warm ^ 1]), rng)
        print("warm", warm, flush=True)
    with a.out.open("a") as f:
        for idx, j in enumerate(schedule):
            if idx < done:
                discard = list(range(7))
                rng.shuffle(discard)
                continue
            rows = cases(study, (source[j], source[j ^ 1]), rng)
            payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            print(
                idx + 1,
                "of",
                len(schedule),
                "signals",
                sum(int(r["signal"]) for r in rows),
                flush=True,
            )
            if idx + 1 >= a.stop:
                break


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stop", type=int, default=46)
    main(parser.parse_args())
