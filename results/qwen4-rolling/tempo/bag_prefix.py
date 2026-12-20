"""Uncouple the first pickup from the nontarget words in the rest of the request.

Supervise only the explicit first pickup. No second target or ordered pair labels.
Reuse a single set of independent order lines with all six possible first items.
"""

import argparse
import json
import random
from pathlib import Path

from bag_tasks import ITEMS, TRAINERS, describe


def training(n=60):
    rng = random.Random(59453)
    records = []
    for j in range(n):
        text = rng.sample(TRAINERS, 5)
        rng.shuffle(text)
        suffixes = []
        # The names, products and examples below do not depend on the first item.
        catalog = rng.sample(ITEMS, rng.choice([3, 4, 5]))
        for x, y in zip(text[: len(catalog)], catalog, strict=True):
            ref = describe(y)
            sentence = rng.choice(
                [
                    f"{x} would like the {ref}.",
                    f"The {ref} is for {x}.",
                    f"{x} wrote down {ref}.",
                ]
            )
            suffixes.append(sentence)
        a, b, c, d, e = text
        if j % 4 == 0:
            suffixes.append(
                f"{a} traded with {b}. {c} traded with {a}. Use {c}'s latest request if it's different from your first pickup. Otherwise, use {b}'s."
            )
        elif j % 4 == 1:
            suffixes.append(
                f"{b} is {a}'s brother. {a} shares a car with {c}. Add the request from {b}'s sibling, unless it has already been packed."
            )
        elif j % 4 == 2:
            suffixes.append(
                f"{a} spent {rng.randint(5, 20)} coins. {b} and {c} spent {rng.randint(6, 18)} and {rng.randint(6, 18)} coins respectively. Also pack the request of the person who spent the most if possible."
            )
        else:
            suffixes.append(
                f"Ignore any further notes from {d} and {e}. The cashier has selected {a}. Also pack that person's choice if it has not been packed yet."
            )
        prefix = rng.choice(
            [
                "Begin by placing the {} in the basket.",
                "Put the {} in the shopping basket before handling the other requests.",
                "First pack the {}. The second item will be decided by the instructions below.",
                "For pickup one, choose the {}.",
                "Load the {} in the basket as the first item.",
            ]
        )
        tail = " ".join(suffixes)
        for x, key in enumerate(ITEMS):
            records.append(
                {
                    "question": prefix.format(describe(key)) + " " + tail,
                    "code": key,
                    "layout": 21500 + j % 24,
                    "case": j,
                    "pair": x,
                    "family": "initial",
                    "split": "initial",
                }
            )
    assert len({r["question"] for r in records}) == len(records)
    return records


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--count", type=int, default=60)
    args = a.parse_args()
    args.out.write_text(json.dumps(training(args.count), indent=2) + "\n")
