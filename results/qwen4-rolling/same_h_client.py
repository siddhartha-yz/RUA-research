"""One client, one isolated worker. No answer options are supplied to the model."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from encode import Encoder, pack_unfiltered


def generate(s, enc, folder, tag, picture, initial, change, mode, limit=None):
    ids = enc.ids(initial, change)
    assert ids[-1] == 248046
    header = "\n<|im_start|>assistant\n<think></think>"
    supplied = header + ("Target object:" if mode == "name" else "")
    prompt = enc.chars(supplied, allow_special=True)
    assert len(prompt) == (9 if mode == "name" else 6)
    assert (
        list(
            enc.tok.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Look."},
                            {"type": "image"},
                        ],
                    }
                ],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                reasoning_effort="off",
            )
        )[-6:]
        == prompt[:6]
    )
    path = folder / (tag + ".npz")
    assert not path.exists()
    meta = folder / "current.json"
    with meta.open("x") as f:
        json.dump({"mode": mode, "tag": tag, "count": len(ids) + 71}, f)
    start = time.perf_counter()
    try:
        resp = s.post(
            "http://127.0.0.1:19385/generate",
            timeout=(5, 120),
            json={
                "input_ids": ids,
                "image_data": [picture],
                "return_prompt_token_ids": True,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": len(prompt)
                    + (limit or (12 if mode == "name" else 48)),
                    "skip_special_tokens": False,
                },
            },
        )
        received = time.perf_counter_ns()
        if not resp.ok:
            raise RuntimeError(f"Generation failed, HTTP {resp.status_code}")
        rec = resp.json()
    finally:
        meta.unlink()
    duration = 1000 * (time.perf_counter() - start)
    actual = rec["prompt_token_ids"]
    pad = ids.index(248056)
    assert actual[:pad] == ids[:pad] and actual[pad + 72 :] == ids[pad + 1 :]
    assert len(actual) == len(ids) + 71
    output = rec["output_ids"]
    if not path.exists() or output[: len(prompt)] != prompt:
        raise RuntimeError(
            f"Incomplete monitor capture, {path.exists()=}, {output[:len(prompt)]=}"
        )
    tail = output[len(prompt) :]
    with np.load(path, allow_pickle=False) as v:
        assert v["h"].shape == (9, 2048) and np.isfinite(v["h"]).all()
        assert int(v["n"]) == len(actual)
        same = int(v["mismatched"]) == 0
    return {
        "tag": tag,
        "mode": mode,
        "n": len(actual),
        "text": enc.tok.decode(tail, skip_special_tokens=True),
        "forced": len(prompt),
        "generated": len(tail),
        "finish": rec["meta_info"]["finish_reason"]["type"],
        "exact_logits": same,
        "diagnostic_ms": round(duration, 3),
        "received_ns": received,
    }


def collect(batch, captures, model, out, subset):
    inputs = json.loads((batch / "inputs.json").read_text())
    assert len({q["n"] for q in inputs}) == len(inputs)
    enc = Encoder(model)
    seen = set()
    if out.exists():
        seen = {json.loads(s)["tag"] for s in out.read_text().splitlines()}
    with requests.Session() as s, out.open("a") as f:
        s.trust_env = False
        s.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for q in inputs:
            i = q["n"]
            if subset == "milk" and i != 16:
                continue
            with Image.open(batch / f"{i:03d}.png") as image:
                assert image.size == (400, 200)
                picture = pack_unfiltered(image)
            assert len(q["new"]) == 2
            for b, text in enumerate(q["new"]):
                for mode in ("name", "free") if i < 24 else ("name",):
                    tag = f"{mode}_{i:03d}_{b}"
                    if tag in seen:
                        continue
                    v = generate(
                        s, enc, captures, tag, picture, q["initial"], text, mode
                    )
                    f.write(json.dumps(v, allow_nan=False) + "\n")
                    f.flush()
                    seen.add(tag)
                    if i == 16 or len(seen) % 20 == 0:
                        print(
                            len(seen),
                            tag,
                            v["generated"],
                            v["exact_logits"],
                            flush=True,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("batch", "capture", "model", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--subset", choices=("all", "milk"), default="all")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    collect(a.batch, a.capture, a.model, a.out, a.subset)
