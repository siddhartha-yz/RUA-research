"""Ask for the held and target nouns separately on every natural basket pair."""

import argparse
import time
from pathlib import Path

from grip_query import Client, picture, read, texts
from grip_study import unit


def main(a):
    client = Client(a)
    start = time.monotonic()
    try:
        for r in read(a.inp / "pairs.json"):
            if r["suite"] != "libero_object":
                continue
            for side in range(2):
                stem = f"p{r['i']:03d}_{side}"
                rgb = picture(a.frames / (stem[1:] + ".png"))
                for t, new in enumerate(texts(r)[:2]):
                    tag = f"{stem}_{t}"
                    assert tag + "_raw" in client.seen
                    unit(client, tag, rgb, r["initial"], new, (), ("held", "target"))
                    print(
                        tag,
                        len(client.seen),
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
    finally:
        client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "capture", "inp", "frames", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
