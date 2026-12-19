"""Hold both messages fixed, replace only the live camera pair. Never issue motion."""

import argparse
import time
from pathlib import Path

import numpy as np

from grip_query import DIRECT, OPEN, Client, picture, read
from grip_words import wording


def run(a):
    rows = sorted(
        (v for v in read(a.inp / "pairs.json") if wording(v)), key=lambda v: v["i"]
    )
    assert len(rows) == 13
    client = Client(a)
    start = time.monotonic()
    try:
        for offset in (6, 7, 0):
            for j, r in enumerate(rows):
                donor = rows[(j + offset) % len(rows)]
                stem = f"w{donor['i']:03d}_1"
                meta = read(a.samples / (stem + ".json"))
                assert meta["open"] is not None and meta["held"]
                old, new = (r["initial"], r["new"]) if offset else (DIRECT[0], "")
                if offset:
                    assert donor["object"] != r["object"]
                base = f"v{r['i']:03d}_{offset}"
                inp = [base, picture(a.samples / (stem + ".png")), old, new]
                client.run(*inp)
                same = np.load(a.samples / f"w{r['i']:03d}_1.npy", allow_pickle=False)
                raw = np.load(a.capture / (base + "_raw.npy"), allow_pickle=False)
                assert not np.array_equal(raw, same)
                for q in ("held", "target") if offset else ("held",):
                    prompt, n = OPEN[q]
                    v = client.run(*inp, q + "c", prompt, n, True)
                    assert v["diff"] == 0 and v["forced"]
                print(
                    base,
                    stem,
                    len(client.seen),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        assert len(client.seen) == 104
    finally:
        client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "samples", "capture", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
