"""Re-read the dataset's original current RGB with the same serial server, unchanged words."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from coverage_cases import read, save
from coverage_run import assignment


def copy(a):
    a.out.mkdir(parents=True, exist_ok=False)
    for r in read(a.inp / "pairs.json"):
        pic = a.prepared / r["base"] / "observations" / (r["id"] + "_current.png")
        shutil.copyfile(pic, a.out / f"{r['i']:03d}.png")


def lengths(a):
    from encode import Encoder

    tok = Encoder(a.model)
    data = []
    for r in read(a.inp / "pairs.json"):
        item = {"i": r["i"]}
        for k, text in (("go", r["new"]), ("stay", "")):
            ids = tok.ids(r["initial"], text)
            assert ids.count(248056) == 1 and ids[-4:] == tok.end
            item[k] = len(ids) - 1 + 72
        data.append(item)
    assert len(data) == 32
    save(a.out, data)


def run(a):
    from encode import pack_unfiltered
    from grip_query import Observe

    rows = read(a.inp / "pairs.json")
    owners = assignment(rows)
    a.out.mkdir(exist_ok=True, parents=True)
    engine = Observe(a.model, a.capture)
    try:
        for row in rows:
            i = row["i"]
            if owners[i] != a.worker:
                continue
            dest = a.out / f"{i:03d}.npy"
            if dest.is_file():
                continue
            with Image.open(a.pictures / f"{i:03d}.png") as im:
                assert im.mode == "RGB" and im.size == (400, 200)
                pic = pack_unfiltered(im)
            both = []
            for b in range(2):
                name = f"same{i:03d}_{b}"
                path = a.capture / (name + ".npy")
                if not path.exists():
                    engine.request(name, pic, row["initial"], row["new"] if b else "")
                both.append(np.load(path, allow_pickle=False))
            both = np.stack(both)
            assert both.shape == (2, 9, 2048) and np.isfinite(both).all()
            np.save(dest, both, allow_pickle=False)
            print(i, flush=True)
    finally:
        engine.s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inp", "prepared", "out", "capture", "model", "pictures"):
        p.add_argument("--" + key, type=Path, required=key in ("inp", "out"))
    p.add_argument("--worker", type=int, choices=(1, 2, 3))
    p.add_argument("--lengths", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    a = p.parse_args()
    if a.lengths:
        lengths(a)
    elif a.prepared:
        copy(a)
    else:
        run(a)
