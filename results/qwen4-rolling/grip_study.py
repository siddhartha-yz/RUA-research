"""Controlled questions sent only after saving the unmodified prefix."""

import argparse
import time
from pathlib import Path

from grip_query import ASK, OPEN, Client, choice, picture, read, texts

PRIORITY = (4, 0, 3, 6, 7, 10, 129)


def unit(client, base, img, old, new, queries, free=()):
    client.run(base, img, old, new)
    tags = [(key + str(b), choice(key, b), 1) for key in queries for b in [0, 1]]
    tags.extend((key, *OPEN[key]) for key in free)
    for k, words, limit in tags:
        record = client.run(base, img, old, new, k + "c", words, limit, True)
        assert record["diff"] == 0, (record["name"], record["err"])


def jobs(a):
    examples = read(a.inp / "pairs.json")
    milk = next(q for q in examples if q["original"] == 16)
    if a.part in ["milk", "all", "first"]:
        ts = PRIORITY if a.part != "first" else [4]
        for j in ts:
            img = picture(a.milk / f"{j:03d}.png")
            for t, w in enumerate(texts(milk)[:2]):
                # Only ask an immediate choice for an object still in hand.
                context = (f"m{j:03d}_{t}", img, milk["initial"], w)
                if j <= 4:
                    yield *context, ASK, OPEN
                elif j == 6:
                    yield *context, (), OPEN
                else:
                    yield *context, (), ("held", "target")
    if a.part in ["milk", "first"]:
        return
    for row in sorted(
        examples,
        key=lambda r: (r["suite"] != "libero_object", r["original"] != 16, r["i"]),
    ):
        i = row["i"]
        basket = row["suite"] == "libero_object"
        if a.part == "basket" and not basket:
            continue
        if a.part == "other" and basket:
            continue
        if a.part == "explicit" and not basket:
            continue
        if a.part == "illustration" and row["original"] != 16:
            continue
        for side in (0, 1):
            img = picture(a.frames / f"{i:03d}_{side}.png")
            for t, text in enumerate(texts(row)[: 4 if basket else 2]):
                if t >= 2 and a.part in ("basket", "other", "natural"):
                    continue
                if t < 2 and a.part == "explicit":
                    continue
                extra = (
                    ("held", "dest", "move") if row["original"] == 16 and t < 2 else ()
                )
                yield (
                    f"p{i:03d}_{side}_{t}",
                    img,
                    row["initial"],
                    text,
                    ASK if basket else ["act"],
                    extra,
                )


def main(a):
    client = Client(a)
    start = time.monotonic()
    try:
        for args in jobs(a):
            if (a.capture / "pause").exists():
                break
            unit(client, *args)
            print(
                args[0],
                len(client.seen),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    finally:
        client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "capture", "inp", "frames", "milk", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--part",
        choices=[
            "milk",
            "all",
            "first",
            "basket",
            "other",
            "natural",
            "explicit",
            "illustration",
        ],
        default="all",
    )
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
