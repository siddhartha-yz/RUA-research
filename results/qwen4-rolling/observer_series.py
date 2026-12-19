"""Read-only language outputs aligned to pre-action RGB images verified by observer_replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from encode import Encoder, pack_unfiltered
from observer_run import conditions, request


def run(a):
    it = json.loads(a.plan.read_text())[15]
    assert it["task"] == "libero_object/t06"
    row = next(
        x
        for x in json.loads(
            (a.data / it["folder"] / "observations/inputs.json").read_text()
        )
        if x["id"] == it["key"]
    )
    words = conditions(row)
    enc = Encoder(a.model)
    t = enc.tok
    suffix = enc.chars("\n<|im_start|>assistant\n<think></think>", allow_special=True)
    stem = enc.chars("Destination:", allow_special=False)
    pair = [enc.chars(x, allow_special=False) for x in (" floor", " basket")]
    assert pair == [[6220], [13621]]
    labels = [r[0] for r in pair]
    with requests.Session() as s, a.private.open("x") as f:
        s.trust_env = False
        s.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for tag in ("recorded", "direct", "alone_direct"):
            with np.load(
                a.folder / ("015_" + tag + "_policy.npz"), allow_pickle=False
            ) as z:
                checks = z["digests"]
                positions = z["positions"]
                opened = int(np.flatnonzero(z["actions"][:, 6] < 0)[0])
            assert len(checks) == 60
            for j, digest in enumerate(checks):
                with Image.open(a.images / tag / f"{j:03d}.png") as image:
                    assert hashlib.sha256(image.tobytes()).hexdigest() == digest
                    picture = pack_unfiltered(image)
                r = {"name": tag, "tick": j}
                for key, kind in (("observed", tag), ("keep", "keep")):
                    ids = enc.ids(*words[kind][:2])
                    if key == "observed":
                        assert len(ids) + 71 == positions[j]
                    prompt = ids + suffix
                    r[key] = request(s, picture, t, prompt + stem, 1, labels)
                    if key == "observed" and j in (0, opened - 1, opened):
                        r["free"] = request(s, picture, t, prompt, 48, None)
                f.write(json.dumps(r, allow_nan=False, ensure_ascii=False) + "\n")
                f.flush()
                if j in (0, opened - 1, opened, 59):
                    print(
                        "SERIES",
                        tag,
                        j,
                        r["observed"].get("floor_minus_basket_logp"),
                        r["keep"].get("floor_minus_basket_logp"),
                        r.get("free", {}).get("mention", "-"),
                        flush=True,
                    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--folder", type=Path, default=Path("word_motion"))
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--private", type=Path, required=True)
    run(p.parse_args())
