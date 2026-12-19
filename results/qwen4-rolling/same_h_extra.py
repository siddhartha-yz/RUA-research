"""Additional, independent checks. No control loop uses these word completions."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from encode import Encoder, pack_unfiltered
from same_h_client import generate

# Index 0 is already a main-trial observation. Sample densely around the last contact.
TICKS = (*range(1, 11), 15, 20, 30, 40, 60, 80, 100, 120, 129)


def prompts(names, reverse):
    # Same object order and exactly the same words within each pair.
    labels = list(names)[::-1] if reverse else list(names)
    return [
        "New request. "
        + " ".join(f"{'Move' if x == target else 'Ignore'} the {x}." for x in labels)
        for target in names
    ]


def picture(path):
    with Image.open(path) as im:
        assert im.size == (400, 200)
        return pack_unfiltered(im)


def cases(batch, images):
    inputs = {d["n"]: d for d in json.loads((batch / "inputs.json").read_text())}
    for j in TICKS:
        yield (
            f"milk_{j:03d}",
            picture(images / f"{j:03d}.png"),
            inputs[16]["initial"],
            inputs[16]["new"][1],
        )
    entries = json.loads((batch / "labels.json").read_text())
    for i in range(24, len(entries)):
        obj = entries[i]
        assert obj["kind"] == "pair"
        p = picture(batch / f"{i:03d}.png")
        for order in (0, 1):
            for b, text in enumerate(prompts(obj["names"], order)):
                yield f"verbs_{i:03d}_{order}_{b}", p, inputs[i]["initial"], text


def run(a):
    e = Encoder(a.model)
    seen = set()
    if a.out.exists():
        seen = {json.loads(s)["tag"] for s in a.out.read_text().splitlines()}
    with requests.Session() as s, a.out.open("a") as f:
        s.trust_env = False
        s.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for tag, img, old, new in cases(a.batch, a.images):
            if tag in seen:
                continue
            v = generate(s, e, a.capture, tag, img, old, new, "name", limit=4)
            f.write(json.dumps(v, allow_nan=False) + "\n")
            f.flush()
            seen.add(tag)
            if tag.startswith("milk") or len(seen) % 20 == 0:
                print(len(seen), tag, v["exact_logits"], flush=True)
    assert len(seen) == len(TICKS) + 4 * 106


def project(a):
    from transformers import AutoTokenizer

    from readonly_lm import read_head
    from same_h_lm import read, token_info

    t = AutoTokenizer.from_pretrained(
        a.model, trust_remote_code=True, local_files_only=True
    )
    entries = json.loads((a.batch / "labels.json").read_text())
    inp, specs, keys = [], [], []
    for i in range(24, len(entries)):
        for order in (0, 1):
            pair = []
            for b in (0, 1):
                name = f"verbs_{i:03d}_{order}_{b}"
                with np.load(a.capture / (name + ".npz"), allow_pickle=False) as z:
                    inp.append(z["h"][0])
                    pair.append(int(z["n"]))
                    keys.append(name)
                    specs.append(token_info(t, entries[i]["names"]))
            assert pair[0] == pair[1]
    rows = read(read_head(a.model), np.stack(inp), specs)
    with a.out.open("x") as f:
        json.dump(dict(zip(keys, rows, strict=True)), f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "capture", "batch", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--project", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if a.project:
        project(a)
    else:
        run(a)
