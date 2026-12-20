"""Construct paired training tasks without the held-out accounting rule.

Each unlabeled pickup can have two compatible continuations for the same item
or require different items. Only a physical compatibility target is attached
to the early representation, never the result of an unsolved swap sequence.
"""

import argparse
import random
from collections import Counter
from itertools import permutations
from pathlib import Path

from bills import label, make
from orders import PEOPLE, certify


def training(n=160):
    rng = random.Random(687219)
    swaps = ((0, 1), (1, 2), (0, 2))
    out = []
    for idx in range(n):
        names = rng.sample(PEOPLE["train"], 3)
        shared = idx % 2 == 0
        if shared:
            if idx % 4 == 0:
                sites = [0, 1, 2]
            else:
                sites = [3, 4, rng.choice([3, 4])]
            expected = rng.sample(sorted(set(sites)), 2)
        else:
            expected = [rng.randrange(3), rng.randrange(3, 5)]
            sites = expected + [rng.choice([x for x in range(5) if x not in expected])]
        rng.shuffle(sites)
        rng.shuffle(expected)
        for _ in range(500):
            ops = rng.sample(swaps, rng.choice((2, 3)))
            who = rng.randrange(3)
            variants = list(permutations(ops))
            picks = [
                [a for a in variants if certify(sites, a, who) == y] for y in expected
            ]
            if all(picks):
                answers = [rng.choice(v) for v in picks]
                break
        else:
            raise RuntimeError("no pair")
        order = rng.choice((0, 1, 2))
        if order == 0:
            header = f"Perform the delivery on {names[who]}'s final card. Start with:"
            rows = " ".join(
                f"{u}: {label(s)}." for u, s in zip(names, sites, strict=True)
            )
            tail = " "
        elif order == 1:
            header = "Deliver exactly one item according to the final assignments."
            rows = " ".join(
                f"{u} has {label(s)}." for u, s in zip(names, sites, strict=True)
            )
            tail = f" Use {names[who]}'s last assignment."
        else:
            header = f"Work out {names[who]}'s final delivery and carry it out."
            rows = " ".join(
                f"{u} ({label(s)})." for u, s in zip(names, sites, strict=True)
            )
            tail = ""
        prompts = []
        for j, seq in enumerate(answers):
            op = " ".join(f"{names[u]} swaps with {names[v]}." for u, v in seq)
            question = f"{header} {rows} {op}{tail}".strip()
            y = expected[j]
            prompts.append(question)
            out.append(
                {
                    "question": question,
                    "object": int(y >= 3),
                    "goal": y,
                    "case": idx,
                    "pair": j,
                    "split": "cards",
                    "family": "cards",
                    "shared": shared,
                }
            )
        assert Counter(prompts[0].split()) == Counter(prompts[1].split())
        assert (out[-1]["object"] == out[-2]["object"]) == shared
    assert len({x["question"] for x in out}) == 2 * n
    return out


def pictures(root):
    import numpy as np
    from demos import pixels
    from scene import Table

    table = Table()
    try:
        for j in range(10000, 10040):
            path = root / str(j) / "image.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                continue
            v = table.train_start(j)
            obs = table.reset(v)
            np.savez_compressed(path, rgb=np.array([pixels(obs)]), init=v)
    finally:
        table.close()


def bank(a):
    if a.split == "cards":
        ids = sorted(set(a.image_map.values()))
        for q in training(a.count):
            name = ids[(q["case"] * 131 + 7) % len(ids)]
            base = Path("teach" if int(name) < 200 else "jitter") / name
            f = next(f for f in sorted(base.glob("[0-4].npz")))
            yield q, f, "low"
    else:
        assert a.split == "points"
        for q in make("dev"):
            f = Path("points_frames") / str(q["layout"]) / "image.npz"
            for e in ("high",) if a.high else ("low", "off"):
                yield q, f, e


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("cards", "points", "pictures", "check"))
    p.add_argument("out", type=Path)
    p.add_argument("--style", default="both")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--limit", type=int, default=896)
    p.add_argument("--count", type=int, default=160)
    p.add_argument("--image-map", type=Path, default=Path("lookup.json"))
    p.add_argument("--maximum", type=int)
    p.add_argument("--both", action="store_true")
    p.add_argument("--high", action="store_true")
    a = p.parse_args()
    assert not a.high or a.split == "cards" or (a.split == "points" and a.both)
    if a.split == "pictures":
        pictures(a.out)
    elif a.split == "check":
        print(Counter((x["shared"], x["goal"]) for x in training(a.count)))
    else:
        from ground import Natural, generate

        generate(a, Natural(), bank)
