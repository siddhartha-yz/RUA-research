"""One-request loopback client. Recheck full token boundaries and native logits."""

import json
import os
import time
import uuid
from pathlib import Path
import numpy as np
from PIL import Image
import requests
from encode import Encoder, pack_unfiltered
from commands import CODES

HEADER = "\n<|im_start|>assistant\n<think></think>"


class Agent:
    def __init__(self):
        self.work = Path(os.environ["Q4_DECISION_WORK"])
        assert self.work.is_dir() and not self.work.stat().st_mode & 0o077
        self.s = requests.Session()
        self.s.trust_env = False
        secret = json.loads((self.work / "access.yaml").read_text())["api-key"]
        self.s.headers.update(Authorization="Bearer " + secret)
        self.url = f"http://127.0.0.1:{int(os.environ['Q4_DECISION_PORT'])}/generate"
        self.enc = Encoder(Path(os.environ["Q4"]))
        self.header = self.enc.chars(HEADER, allow_special=True)
        assert self.header == [198, 248045, 74455, 198, 248068, 248069]
        self.letters = self.encode_labels(list(CODES) + [" " + l for l in CODES])

    def encode_labels(self, strings):
        tokens = [self.enc.chars(s, allow_special=False) for s in strings]
        assert all(len(t) == 1 for t in tokens), tokens
        ids = [t[0] for t in tokens]
        assert len(set(ids)) == len(ids), ids
        return ids

    def call(
        self,
        rgb,
        question,
        *,
        suffix=(),
        positions=(-1,),
        extra=(),
        adapter="",
        detail=False,
        image_first=True,
    ):
        tick = time.perf_counter()
        image = pack_unfiltered(
            Image.fromarray(rgb) if isinstance(rgb, np.ndarray) else rgb
        )
        e = self.enc
        system = e.chars(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
            allow_special=True,
        )
        content = (
            e.end[:-1] + e.chars("\n" + question, allow_special=False) + e.end[-1:]
            if image_first
            else e.chars(question, allow_special=False) + e.end
        )
        ids = system + e.start + content + self.header + list(suffix)
        assert ids.count(248056) == 1
        vocab = self.letters + list(extra)
        assert len(set(vocab)) == len(vocab)
        key = uuid.uuid4().hex[:24]
        req = {
            "key": key,
            "tail": ids[-5:],
            "positions": list(positions),
            "vocab": vocab,
            "detail": detail,
            "adapter": adapter,
        }
        path = self.work / "request.json"
        dest = self.work / "response.npz"
        assert not dest.exists()
        with path.open("x") as f:
            json.dump(req, f)
        t0 = time.perf_counter()
        try:
            response = self.s.post(
                self.url,
                timeout=(5, 120),
                json={
                    "input_ids": ids,
                    "image_data": [image],
                    "return_prompt_token_ids": True,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 1,
                        "skip_special_tokens": False,
                    },
                },
            )
            if not response.ok:
                raise RuntimeError(f"Generate HTTP {response.status_code}")
            r = response.json()
        finally:
            path.unlink()
        t1 = time.perf_counter()
        with np.load(dest, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        dest.unlink()
        assert d.pop("key").item() == key
        k = ids.index(248056)
        a = r["prompt_token_ids"]
        assert (
            a[:k] == ids[:k]
            and a[k + 72 :] == ids[k + 1 :]
            and len(a) == len(ids) + 71 == int(d["length"])
        )
        assert list(d["ids"]) == vocab
        assert r["output_ids"] == [int(d["argmax"])]
        assert np.isfinite(d["native"]).all()
        z = np.logaddexp(*d["native"][: 2 * len(CODES)].reshape(2, -1))
        v = int(z.argmax())
        score = np.exp(z - np.logaddexp.reduce(z))
        end = time.perf_counter()
        d.update(
            code=v,
            unconstrained=(
                self.letters.index(int(d["argmax"])) % len(CODES)
                if d["argmax"] in self.letters
                else -1
            ),
            conf=float(score[v]),
            distribution=score,
            api_ms=(t1 - t0) * 1000,
            elapsed_ms=(end - tick) * 1000,
        )
        return d


if __name__ == "__main__":
    import sys
    from commands import prompt

    agent = Agent()
    x = Image.open(sys.argv[1]).convert("RGB")
    for band in (32, 78, 78):
        r = agent.call(
            x,
            prompt(
                "Get the orange juice.",
                "Put it back first, take the pudding.",
                band,
                "open" if band == 78 else "close",
            ),
            detail=True,
        )
        print(
            CODES[r["code"]],
            r["conf"],
            r["unconstrained"],
            np.exp(r["mass"]),
            "ms",
            r["elapsed_ms"],
            "fp32 difference",
            np.max(abs(r["subset"][-1] - r["native"])),
        )
    print({k: np.shape(v) for k, v in r.items()})
