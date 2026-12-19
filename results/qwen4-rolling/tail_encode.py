"""Extract frozen features for causal post-fork refreshes only.

Use the original 9 x 2048 representation. The actual model input is exactly the
text known at the fork and one recorded same-or-earlier two-camera image.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from encode import Encoder


def encode_shard(a, client, folder, workers):
    rows = {
        r["id"]: r
        for r in json.loads(
            (a.data / folder.name / "observations" / "inputs.json").read_text()
        )
    }
    files = sorted((folder / "images").glob("*.npz"))
    assert len(files) == 2 * len(rows)

    def job(path):
        dst = a.out / path.name
        key, b = path.stem.split("_")
        text = rows[key]
        new = text["new"] if int(b) else ""
        if dst.exists():
            with np.load(dst) as z:
                assert z["h"].shape[1:] == (9, 2048)
                return len(z["h"])
        with np.load(path, allow_pickle=False) as z:
            images = z["rgb"]
        features = []
        for im in images:
            assert im.shape == (200, 400, 3) and im.dtype == np.uint8
            h, _ = client.get(im, text["initial"], new)
            features.append(h.astype(np.float16))
        h = np.stack(features)
        assert h.shape == (len(images), 9, 2048) and np.isfinite(h).all()
        with dst.with_suffix(".part").open("wb") as f:
            np.savez(f, h=h)
        os.replace(dst.with_suffix(".part"), dst)
        return len(h)

    return sum(workers.map(job, files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--pack", type=Path, default=Path("pack"))
    p.add_argument("--out", type=Path, default=Path("tail"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument(
        "--wait",
        type=int,
        default=0,
        help="Maximum seconds waiting for all 24 ready markers",
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    client = Encoder(a.model)
    t = time.monotonic()
    completed = set()
    total = 0
    with ThreadPoolExecutor(a.jobs) as pool:
        while len(completed) < 24:
            pending = sorted(
                p.parent
                for p in a.pack.glob("train-*/complete.json")
                if p.parent not in completed
            )
            if not pending:
                if time.monotonic() - t > a.wait:
                    raise FileNotFoundError("Expected the 24 completed packs")
                time.sleep(1)
                continue
            for folder in pending:
                begin = time.monotonic()
                n = encode_shard(a, client, folder, pool)
                total += n
                completed.add(folder)
                print(
                    len(completed),
                    folder.name,
                    n,
                    total,
                    "seconds",
                    round(time.monotonic() - begin, 1),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    assert len(list(a.out.glob("*.npz"))) == 1518


if __name__ == "__main__":
    main()
