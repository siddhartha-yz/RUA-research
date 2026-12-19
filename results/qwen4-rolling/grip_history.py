"""Gather action-only feature rows, including the ten observations before opening."""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from encode import pack_unfiltered
from grip_query import Client, picture, read, texts


def history_name(i, side, t, slot, tick):
    assert 0 <= slot < 10
    return f"h{i:03d}_{side}_{0 if tick + slot < 10 else t}_{slot}"


def requests(a):
    examples = read(a.inp / "pairs.json")
    milk = next(x for x in examples if x["original"] == 16)
    if a.part in ["current", "milk", "all"]:
        for j in range(11):
            img = picture(a.milk / f"{j:03d}.png")
            for t, text in enumerate(texts(milk)):
                yield f"m{j:03d}_{t}", img, milk["initial"], text
    if a.part == "milk":
        return
    for history in (False, True):
        if a.part == "current" and history:
            return
        if a.part == "history" and not history:
            continue
        for row in sorted(
            examples,
            key=lambda x: (x["suite"] != "libero_object", x["original"] != 16, x["i"]),
        ):
            i = row["i"]
            for side, j in enumerate(row["ticks"]):
                with np.load(a.frames / f"{i:03d}_{side}.npz", allow_pickle=False) as q:
                    rgb = q["rgb"]
                assert rgb.shape == (11, 200, 400, 3)
                for slot in range(10) if history else [10]:
                    img = pack_unfiltered(Image.fromarray(rgb[slot]))
                    count = (
                        1
                        if j + slot < 10
                        else (4 if row["suite"] == "libero_object" else 2)
                    )
                    for t, text in enumerate(texts(row)[:count]):
                        base = (
                            history_name(i, side, t, slot, j)
                            if history
                            else f"p{i:03d}_{side}_{t}"
                        )
                        yield base, img, row["initial"], text


def main(a):
    client = Client(a)
    start = time.monotonic()
    n = 0
    try:
        for base, img, old, new in requests(a):
            if (a.capture / "pause").exists():
                break
            r = client.run(base, img, old, new)
            n += 1
            if n % 200 == 0:
                print(n, r["name"], round(time.monotonic() - start, 2), flush=True)
    finally:
        client.close()
    print(n, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "capture", "inp", "frames", "milk", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--part", choices=["all", "milk", "current", "history"], default="all"
    )
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
