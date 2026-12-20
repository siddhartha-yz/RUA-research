"""Post-hoc continuation for observed arrival times outside the two replay schedules."""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from revision_run import Worker, read, write


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    rows = [r for r in read(a.base / "input/pairs.json") if r["division"] != "train"]
    w = Worker(a)
    try:
        for f in sorted(a.wall.glob("??-?.json")):
            record = read(f)
            if record["match"] is not None:
                continue
            source, k = record["source"], record["trial"]
            t, first = record["submit"], record["first"]
            assert t < first < 10 and first != t + 2
            row = rows[source]
            w.prepare(row, a.tag, a.check)
            baseline = w.root / f"{k:02d}"
            w.root = a.dest / w.root.name
            sub = w.root / f"{k:02d}"
            sub.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(baseline / "keep.npz", sub / "keep.npz")
            result = w.play(k, "measured", t, first - t)
            with (
                np.load(baseline / "fresh.npz", allow_pickle=False) as b,
                np.load(sub / "measured.npz", allow_pickle=False) as y,
            ):
                np.testing.assert_array_equal(b["extra"], y["extra"])
                np.testing.assert_array_equal(b["plans"][1], y["plans"][1])
            write(
                a.dest / f.name,
                {"source": source, "trial": k, "lag": first - t, **result["score"]},
            )
    finally:
        w.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for f in ["base", "check", "wall", "dest"]:
        p.add_argument(f, type=Path)
    p.add_argument("--tag", default="w8")
    p.add_argument("--lead", type=int, default=6)
    p.add_argument("--model", type=Path, default=os.getenv("Q4"))
    p.add_argument("--simulator", type=Path, default=os.getenv("LP"))
    p.add_argument("--capture", type=Path, default=os.getenv("Q4_JOINT_CAPTURE"))
    main(p.parse_args())
