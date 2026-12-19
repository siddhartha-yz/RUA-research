"""Reissue requests with no overlapping clients. Old inputs and outputs are read only."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from encode import Encoder, load_image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=Path("changed"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrent-check", action="store_true")
    a = ap.parse_args()
    e = Encoder(a.model)
    paths = sorted(a.source.glob("train-*/observations/*.json"))
    assert len(paths) == 378
    # For a parallel repeat only, uniformly sample 96 pairs in sorted archive order.
    if a.concurrent_check:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, 96, dtype=int)]
    a.out.mkdir(parents=True, exist_ok=False)

    def issue(path):
        words = json.loads(path.read_text())
        rgb = load_image(path.with_suffix(".png"))
        variants = words["new"] if a.concurrent_check else [*words["new"], ""]
        a1 = np.stack(
            [e.get(rgb, words["initial"], txt)[0] for txt in variants]
        ).astype(np.float16)
        assert np.isfinite(a1).all()
        np.savez(a.out / (path.stem + ".npz"), h=a1[:2], base=a1[2:])

    t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4 if a.concurrent_check else 1) as pool:
        for i, _ in enumerate(pool.map(issue, paths), 1):
            if i % 50 == 0 or i == len(paths):
                print(i, round(time.perf_counter() - t, 3), flush=True)


if __name__ == "__main__":
    main()
