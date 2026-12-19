"""Ask about the placement of the item already held, with no feedback into control."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from encode import Encoder, pack_unfiltered

HEADER = "\n<|im_start|>assistant\n<think></think>"
ASK = {
    "act": (
        "According to the latest user instruction and the current views, what should I do next with the item already in the gripper?",
        "Open the gripper and release it here.",
        "Keep gripping it and move it elsewhere before release.",
    ),
    "land": (
        "If I open the gripper at this exact location, where will the item currently in the gripper land?",
        "Inside the basket.",
        "Outside the basket.",
    ),
    "want": (
        "According to the latest user instruction, where should I put the item currently in my gripper, before doing anything with another item?",
        "Inside the basket.",
        "Outside the basket.",
    ),
}
DIRECT = (
    "Put the item currently in your gripper inside the basket.",
    "Put the item currently in your gripper on the floor outside the basket.",
)
OPEN = {
    "held": ("Object currently held by my gripper (name or none):", 6),
    "dest": ("Intended drop-off location for the item currently in my gripper:", 9),
    "move": ("My next physical action should be to", 14),
    "target": ("Target object:", 5),
}


def choice(key, reverse):
    question, *options = ASK[key]
    if reverse:
        options.reverse()
    return f"{question}\nA. {options[0]}\nB. {options[1]}\nMy choice:"


def read(path):
    return json.loads(path.read_text())


def texts(q):
    return ("", q["new"], *DIRECT)


def picture(path):
    with Image.open(path) as f:
        assert f.size == (400, 200)
        return pack_unfiltered(f)


class Observe:
    def __init__(self, model, folder):
        port = int(os.environ.get("GRIP_PORT", "19385"))
        if port not in (19385, 19387, 19389):
            raise ValueError("Use a private local diagnostic server")
        self.endpoint = f"http://127.0.0.1:{port}/generate"
        self.folder = folder
        self.s = requests.Session()
        self.s.trust_env = False
        self.s.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        self.encoder = Encoder(model)
        self.header = self.encoder.chars(HEADER, allow_special=True)
        assert list(self.header) == [198, 248045, 74455, 198, 248068, 248069]
        opts = [" A", " B", "A", "B"]
        ids = [self.encoder.chars(s, allow_special=False) for s in opts]
        assert all(len(x) == 1 for x in ids)
        self.options = [x[0] for x in ids]
        assert len(set(self.options)) == 4
        self.path = folder / "current.json"

    def request(
        self, tag, img, initial, change, prompt=None, limit=1, force=False, depth=0
    ):
        assert not force or prompt
        ids = self.encoder.ids(initial, change)
        assert ids[-1] == 248046
        suffix = (
            self.encoder.chars(HEADER + prompt, allow_special=True) if prompt else []
        )
        n = len(ids) + 71
        if depth:
            assert force and depth in (1, 6) and limit == 1
            assert suffix[:6] == self.header
            suffix = suffix[:depth]
        if not force:
            ids += suffix
        measure = self.options if suffix else []
        spec = {
            "name": tag,
            "n": n,
            "tail": 0 if force else len(suffix),
            "force": suffix if force else [],
            "measure": measure,
        }
        path = self.folder / (tag + ".npy")
        assert not path.exists()
        with self.path.open("x") as f:
            json.dump(spec, f)
        start = time.perf_counter()
        try:
            r = self.s.post(
                self.endpoint,
                timeout=(5, 120),
                json={
                    "input_ids": ids,
                    "image_data": [img],
                    "return_prompt_token_ids": True,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": limit + len(spec["force"]),
                        "skip_special_tokens": False,
                    },
                },
            )
            if not r.ok:
                raise RuntimeError("HTTP status " + str(r.status_code))
            rec = r.json()
        finally:
            self.path.unlink()
        ms = 1000 * (time.perf_counter() - start)
        k = ids.index(248056)
        actual = rec["prompt_token_ids"]
        assert (
            actual[:k] == ids[:k]
            and actual[k + 72 :] == ids[k + 1 :]
            and len(actual) == n + spec["tail"]
        )
        answer = rec["output_ids"]
        if force:
            assert answer[: len(suffix)] == suffix
            answer = answer[len(suffix) :]
        assert path.exists() and 1 <= len(answer) <= limit
        out = {
            "name": tag,
            "n": n,
            "ms": round(ms, 3),
            "first": answer[0],
            "len": len(answer),
            "forced": force,
        }
        if measure:
            with np.load(self.folder / (tag + "_word.npz"), allow_pickle=False) as z:
                assert list(z["ids"]) == measure
                out.update(
                    scores=z["scores"].tolist(),
                    mass=float(z["mass"]),
                    native=int(z["highest"]),
                    picked=self.options.index(answer[0])
                    if answer[0] in self.options
                    else -1,
                )
                assert z["scores"].shape == (4,) and np.isfinite(z["scores"]).all()
            if limit > 1:
                out["text"] = self.encoder.tok.decode(answer, skip_special_tokens=True)
        return out


class Client:
    def __init__(self, a):
        self.folder = a.capture
        self.obs = Observe(a.model, a.capture)
        self.path = a.out
        self.seen = {}
        if a.out.exists():
            for line in a.out.read_text().splitlines():
                r = json.loads(line)
                assert r["name"] not in self.seen
                self.seen[r["name"]] = r
        self.f = a.out.open("a")

    def run(
        self, base, img, old, new, key="raw", words=None, limit=1, force=False, depth=0
    ):
        tag = base + "_" + key
        if tag in self.seen:
            return self.seen[tag]
        r = self.obs.request(tag, img, old, new, words, limit, force, depth)
        if words:
            pristine = np.load(self.folder / (base + "_raw.npy"), allow_pickle=False)
            actual = np.load(self.folder / (tag + ".npy"), allow_pickle=False)
            assert pristine.shape == actual.shape == (9, 2048)
            r["diff"] = int(np.count_nonzero(pristine != actual))
            r["err"] = float(np.max(np.abs(pristine - actual)))
            r["last"] = int(np.count_nonzero(pristine[0] != actual[0]))
        self.seen[tag] = r
        self.f.write(json.dumps(r, allow_nan=False) + "\n")
        self.f.flush()
        if len(self.seen) % 50 == 0 or len(self.seen) < 4:
            print(len(self.seen), tag, r.get("diff"), r["ms"], flush=True)
        return r

    def close(self):
        self.f.close()
        self.obs.s.close()


def main(a):
    # Reproduce the initial integrity check only. Directly appending the
    # question to the prefill can change the original feature values.
    milk = next(q for q in read(a.inp / "pairs.json") if q["original"] == 16)
    client = Client(a)
    try:
        img = picture(a.milk / "004.png")
        for t, text in enumerate(texts(milk)[:2]):
            base = f"m004_{t}"
            old = milk["initial"]
            client.run(base, img, old, text)
            for q in ASK:
                for b in [0, 1]:
                    key = q + str(b)
                    spec = choice(q, b)
                    client.run(base, img, old, text, key, spec)
                    r = client.run(base, img, old, text, key + "c", spec, 1, True)
                    assert r["diff"] == 0
            for key, (words, limit) in OPEN.items():
                client.run(base, img, old, text, key, words, limit)
    finally:
        client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Integrity check at 0.4 s. Use grip_study.py for measurement."
    )
    for k in ("model", "capture", "inp", "milk", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
