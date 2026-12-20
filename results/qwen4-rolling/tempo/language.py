"""Stream a single Qwen4 utterance. Consumers receive real model states, never rationale text."""

import json
import os
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from scene import STOCK

from encode import Encoder, pack_unfiltered

CODES = "ABCDE"
START = 248068
STOP = 248069


def form(question):
    options = "\n".join(f"{k}. {s}" for k, s in zip(CODES, STOCK, strict=True))
    task = os.getenv("TEMPO_QUESTION", "base")
    if task == "brief":
        return (
            "The two views show the table and wrist. Solve the request carefully and concisely.\n"
            + question
            + "\nSelect one option.\n"
            + options
            + "\nReturn only its uppercase letter, no other text."
        )
    assert task == "base"
    return (
        "Robot task. External camera on the left, wrist on the right.\n"
        + question
        + "\nWhich final action satisfies the instructions? Answer with one capital letter only. Options:\n"
        + options
    )


class Talk:
    def __init__(self):
        self.root = Path(os.environ["Q4_DECISION_WORK"])
        assert self.root.is_dir() and not self.root.stat().st_mode & 0o077
        self.http = requests.Session()
        self.http.trust_env = False
        self.http.headers.update(
            Authorization="Bearer "
            + json.loads((self.root / "access.yaml").read_bytes())["api-key"]
        )
        self.base = f"http://127.0.0.1:{int(os.environ['Q4_DECISION_PORT'])}"
        self.ora = os.getenv("TEMPO_ORA") == "1"
        self.width = 4096 if self.ora else 2048
        self.stop = STOP
        if self.ora:
            from types import SimpleNamespace

            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(os.environ["Q4"], local_files_only=True)

            def encode(t, allow_special=False):
                return tok.encode(t, add_special_tokens=False)

            self.encoder = SimpleNamespace(tok=tok, chars=encode)
            self.stop = tok.convert_tokens_to_ids("</think>")
            assert encode("</think>") == [self.stop]
        else:
            self.encoder = Encoder(Path(os.environ["Q4"]))
        self.codes = {}
        self.forms = {}
        for k, v in enumerate(CODES):
            for t in ("", " "):
                ids = self.encoder.chars(t + v, allow_special=False)
                assert len(ids) == 1
                self.codes[ids[0]] = k
        for effort in ("off", "low", "high"):
            e = self.encoder
            if self.ora:
                continue
            template = e.tok.apply_chat_template(
                [{"role": "user", "content": "__question__"}],
                add_generation_prompt=True,
                tokenize=False,
                **(
                    {"enable_thinking": False}
                    if effort == "off"
                    else {"reasoning_effort": effort}
                ),
            )
            pre, post = template.split("__question__")
            a = e.chars(pre, allow_special=True) + e.end[:-1]
            b = e.chars(post, allow_special=True)
            assert b[-1] == (STOP if effort == "off" else START)
            self.forms[effort] = (a, b)

    def tokenize(self, question, effort):
        if self.ora:
            content = [
                {"type": "image"},
                {"type": "text", "text": "\n" + form(question)},
            ]
            text = self.encoder.tok.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                enable_thinking=effort != "off",
                tokenize=False,
            )
            ids = self.encoder.chars(text)
            assert ids.count(248056) == 1
            assert text.endswith("</think>\n\n" if effort == "off" else "<think>\n")
            return ids
        pre, post = self.forms[effort]
        return (
            pre + self.encoder.chars("\n" + form(question), allow_special=False) + post
        )

    def head(self):
        p = Path(os.environ["Q4"])
        f = (
            (p / "model.safetensors")
            if self.ora
            else (
                p
                / json.loads((p / "model.safetensors.index.json").read_bytes())[
                    "weight_map"
                ]["lm_head.weight"]
            )
        )
        with f.open("rb") as h:
            info = json.loads(h.read(int.from_bytes(h.read(8), "little")))[
                "lm_head.weight"
            ]
            size = h.tell()
            assert info["dtype"] == "BF16" and info["shape"] == [
                252175 if self.ora else 248320,
                self.width,
            ]
            stride = self.width * 2
            rows = []
            for i in self.codes:
                h.seek(size + info["data_offsets"][0] + stride * i)
                raw = np.frombuffer(h.read(stride), dtype="<u2")
                rows.append((raw.astype("<u4") << 16).view("<f4"))
        return np.stack(rows)

    def stream(self, ids, image, cap, *, measure=None, **options):
        data = {
            "input_ids": ids,
            "return_prompt_token_ids": True,
            "stream": True,
            "return_hidden_states": True,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": cap,
                "skip_special_tokens": False,
            },
        }
        images = image if isinstance(image, list) else [] if image is None else [image]
        if images:
            assert ids.count(248056) == len(images)
            data["image_data"] = [
                pack_unfiltered(Image.fromarray(pic)) for pic in images
            ]
        data.update(options)
        last = 0
        with self.http.post(
            self.base + "/generate", stream=True, json=data, timeout=(5, 80)
        ) as res:
            if not res.ok:
                raise RuntimeError("generate status " + str(res.status_code))
            for line in res.iter_lines(chunk_size=4096):
                if not line.startswith(b"data:"):
                    continue
                if line.startswith(b"data: [DONE]"):
                    break
                msg = json.loads(line[5:])
                ts = time.perf_counter_ns()
                tokens = msg["output_ids"]
                n = len(tokens)
                if n <= last:
                    continue
                meta = msg["meta_info"]
                assert n == meta["completion_tokens"] and n <= cap, (
                    n,
                    meta["completion_tokens"],
                    cap,
                    last,
                )
                if measure is not None:
                    measure.update(
                        prompt=int(meta["prompt_tokens"]),
                        cached=int(meta.get("cached_tokens", 0)),
                    )
                h = np.array(meta["hidden_states"], dtype=np.float32)
                # StreamingSession._trim_overshoot truncates req.output_ids
                # before the hidden-state hook sees an accepted NEXTN block.
                # Only a completed final packet can lose a 1..draft suffix.
                count, trailing = divmod(h.size, self.width)
                if (
                    os.getenv("TEMPO_SPEC_EVENT") == "1"
                    and "session_params" in options
                    and meta.get("finish_reason")
                    and not trailing
                    and 0 < count - (n - last) <= int(os.environ["TEMPO_NDRAFT"])
                ):
                    if measure is not None:
                        measure["overshoot"] = count - (n - last)
                    h = h[: (n - last) * self.width]
                assert h.shape == ((n - last) * self.width,) and np.isfinite(h).all(), (
                    h.shape,
                    last,
                    n,
                )
                if n - last > 1:
                    assert os.getenv("TEMPO_MTP") == "1"
                if last == 0:
                    local = msg["prompt_token_ids"]
                    offset = 0
                    for index, token in enumerate(ids):
                        if token == 248056 and images:
                            offset += 71
                        else:
                            assert local[index + offset] == token
                    assert len(local) == len(ids) + 71 * len(images)
                for offset, row in enumerate(h.reshape(-1, self.width)):
                    yield ts, tokens[: last + offset + 1], row
                last = n
        assert last > 0

    def ask(self, picture, question, effort="low", cap=640, callback=None):
        tick = time.perf_counter_ns()
        prompt = self.tokenize(question, effort)
        timepoints = []
        ans = None
        answer_at = 0
        n_reason = -1
        first = None
        for now, tokens, h in self.stream(prompt, picture, cap):
            n = len(tokens)
            answer = False
            if first is None:
                first = h
            if n_reason < 0:
                if effort == "off":
                    n_reason = 0
                elif self.stop in tokens:
                    n_reason = tokens.index(self.stop) + 1
            if n_reason >= 0 and n > n_reason and ans is None:
                code = self.codes.get(tokens[-1])
                if (
                    code is not None
                    and not self.encoder.tok.decode(
                        tokens[n_reason:-1], skip_special_tokens=True
                    ).strip()
                ):
                    answer = True
                    ans = h
                    answer_at = n
            if callback is not None:
                callback(n, now, h, answer)
            timepoints.append([n, now])
        end = time.perf_counter_ns()
        decision = -1
        if n_reason >= 0:
            result = self.encoder.tok.decode(
                tokens[n_reason:], skip_special_tokens=True
            ).strip()
            if len(result) == 1 and result in CODES:
                decision = CODES.index(result)
        meta = {
            "effort": effort,
            "n": n,
            "inputs": len(prompt) + 71,
            "reason": (n if n_reason < 0 else n_reason),
            "answer_at": answer_at,
            "valid": decision != -1,
            "code": decision,
            "received": len(timepoints),
            "ttft_ms": (timepoints[0][1] - tick) * 1e-6,
            "ms": (end - tick) * 1e-6,
        }
        return meta, first, ans, np.asarray(timepoints)


if __name__ == "__main__":
    client = Talk()
    head = client.head()
    print("head", head.shape)
    with np.load("dry/00000/0.npz") as f:
        pic = np.concatenate(f["rgb"][0], axis=1)
    for e in ("off", "low"):
        for problem in (
            "Put the bowl on the stove.",
            "Move the bowl. Ada picked the plate, Kim picked the stove, and Joe chose the cabinet top. Ada swaps her choice with Joe. Then Joe swaps his choice with Kim. Use Kim's final choice.",
        ):
            meta, first, ans, times = client.ask(pic, problem, e)
            print(meta, "maximum step gap", np.diff(times[:, 0], prepend=0).max())
            for name, h in (("initial", first), ("final", ans)):
                if h is not None:
                    scores = (head @ h).reshape(-1, 2).max(1)
                    print(
                        name,
                        h.shape,
                        round(float(np.linalg.norm(h)), 2),
                        scores.round(2),
                    )
