"""Repeat fixed language requests. No motion, label, choice result or future frame as input."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from grip_match import question
from grip_query import ASK, HEADER, OPEN, Client, choice, picture, read
from grip_words import wording


def prompts(milk):
    for key in ("held", "target"):
        yield key + "c", *OPEN[key], 0
    if milk:
        for key in (*ASK, "match"):
            for j in range(2):
                yield (
                    f"{key}{j}c",
                    (question(j) if key == "match" else choice(key, j)),
                    1,
                    0,
                )
        for k in (1, 6):
            yield f"post{k}c", OPEN["target"][0], 1, k


def run(a):
    rows = [v for v in read(a.inp / "pairs.json") if wording(v)]
    assert len(rows) == 13
    milk = next(q for q in rows if q["original"] == 16)
    assert milk["i"] == 23
    c = Client(a)
    started = time.monotonic()
    try:
        for rep in range(8):
            for r in rows if rep < 2 else [milk]:
                i = r["i"]
                stem = f"w{i:03d}_1"
                base = f"u{i:03d}_{rep}"
                img = picture(a.samples / (stem + ".png"))
                call = [base, img, r["initial"], r["new"]]
                ids = c.obs.encoder.ids(*call[2:])
                details = [ids, img]
                c.run(*call)
                assert np.array_equal(
                    np.load(a.samples / (stem + ".npy"), allow_pickle=False),
                    np.load(a.capture / (base + "_raw.npy"), allow_pickle=False),
                )
                for name, text, n, k in prompts(r is milk):
                    prefix = c.obs.encoder.chars(HEADER + text, allow_special=True)
                    details.append([name, prefix[: k or None], n])
                    result = c.run(*call, name, text, n, True, k)
                    assert result["diff"] == 0
                digest = hashlib.sha256(
                    json.dumps(details, separators=(",", ":")).encode()
                ).hexdigest()
                log = a.capture / (base + "_input.sha256")
                if log.exists():
                    assert log.read_text() == digest
                else:
                    assert (
                        not rep
                        or digest
                        == (a.capture / f"u{i:03d}_0_input.sha256").read_text()
                    )
                    with log.open("x") as file:
                        file.write(digest)
                print(
                    base, len(c.seen), round(time.monotonic() - started, 2), flush=True
                )
        assert len(c.seen) == 8 * 13 + 24 * 3
    finally:
        c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "samples", "capture", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
