"""Collect serial Qwen4 inputs for accepted, independently replayed training data."""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from grip_query import Observe
from revision_report import read
from revision_run import Worker, checksum


class Client:
    picture = Worker.picture

    def __init__(self, a):
        self.camera = Observe(a.model, a.capture)
        self.a = a


def main(a):
    rows = {
        r["i"]: r for r in read(a.base / "input/pairs.json") if r["division"] == "train"
    }
    assert set(rows) == set(range(100, 119))
    camera = Client(a)
    a.dest.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    n = 0
    while True:
        todo = sorted(
            f
            for f in a.src.glob("*.json")
            if not (a.dest / (f.stem + ".npz")).exists() and read(f)["accepted"]
        )
        if not todo:
            if not a.count or sum(1 for _ in a.src.glob("*.json")) == a.count:
                break
            if time.monotonic() - start > 1800:
                raise TimeoutError("missing training frames")
            time.sleep(1.0)
            continue
        for f in todo:
            m = read(f)
            row = rows[m["i"]]
            with np.load(f.with_suffix(".npz"), allow_pickle=False) as z:
                images = z["images"].copy()
                label = z["label"].copy()
                local = z["local"].copy()
                slots = z["slots"].copy()
            assert images.shape == (6, 200, 400, 3) and m["accepted"]
            reps = []
            digests = []
            for frame in images:
                raw = frame.tobytes()
                digests.append(checksum(raw))
                reps.append(camera.picture(raw, row))
            h = np.stack(reps)
            assert h.shape == (6, 9, 2048) and np.isfinite(h).all()
            if m["group"] == "nominal":
                with np.load(
                    a.base / f"dev/w8/{row['i']:03d}/initial.npz", allow_pickle=False
                ) as ref:
                    assert digests[0] == str(ref["hash"])
                    np.testing.assert_array_equal(h[0], ref["h"])
            out = a.dest / f.with_suffix(".npz").name
            tmp = out.with_suffix(".partial.npz")
            np.savez_compressed(
                tmp,
                h=h,
                images=np.array(digests),
                local=local,
                slots=slots,
                label=label,
            )
            tmp.replace(out)
            n += 1
            print(n, out.stem, round(time.monotonic() - start, 2), flush=True)
    assert len(list(a.dest.glob("*.npz"))) == sum(
        int(read(f)["accepted"]) for f in a.src.glob("*.json")
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    for k in ["base", "src", "dest"]:
        p.add_argument(k, type=Path)
    p.add_argument("--model", type=Path, default=os.getenv("Q4"))
    p.add_argument("--capture", type=Path, default=os.getenv("Q4_JOINT_CAPTURE"))
    p.add_argument("--count", type=int)
    main(p.parse_args())
