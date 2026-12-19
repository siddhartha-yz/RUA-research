"""Test a single location-compatibility question. No answers are fed back."""

import argparse
import time
from pathlib import Path

import numpy as np

from grip_query import OPEN, Client, picture, read, texts

PROMPT = "If I release the item in my gripper right here, would the drop location match where the latest instruction asks me to put this item?"


def question(j):
    opts = (("Yes.", "No."), ("No.", "Yes."))[j]
    return f"{PROMPT}\nA. {opts[0]}\nB. {opts[1]}\nMy choice:"


def run(a):
    c = Client(a)
    start = time.monotonic()
    try:
        for row in read(a.inp / "pairs.json"):
            i = row["i"]
            if row["suite"] != "libero_object" or not a.first <= i <= a.last:
                continue
            for physical, offset in ((False, 0), (True, 0), (False, 2)):
                for b in range(4):
                    index = offset + b % 2
                    base = f"w{i:03d}_{b}" if physical else f"p{i:03d}_{b // 2}_{index}"
                    tag = "z" + base
                    src = (
                        a.samples / (base + ".png")
                        if physical
                        else a.frames / f"{i:03d}_{b // 2}.png"
                    )
                    if not src.exists():
                        assert (
                            physical
                            and read(a.samples / (base + ".json"))["open"] is None
                        )
                        continue
                    inp = [
                        tag,
                        picture(src),
                        row["initial"],
                        texts(row)[index],
                    ]
                    c.run(*inp)
                    original = (
                        a.samples / (base + ".npy")
                        if physical
                        else a.reference / (base + "_raw.npy")
                    )
                    assert np.array_equal(
                        np.load(original, allow_pickle=False),
                        np.load(a.capture / (tag + "_raw.npy"), allow_pickle=False),
                    )
                    for j in range(2):
                        prompt = question(j)
                        result = c.run(*inp, f"match{j}c", prompt, 1, True)
                        assert result["diff"] == 0
                    if physical:
                        for key in ("held", "target"):
                            prompt, n = OPEN[key]
                            result = c.run(*inp, key + "c", prompt, n, True)
                            assert result["diff"] == 0
                    print(
                        tag, len(c.seen), round(time.monotonic() - start, 2), flush=True
                    )
    finally:
        c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "frames", "reference", "samples", "capture", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
