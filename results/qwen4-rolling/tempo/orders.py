"""Generator and scoring key. No model or controller imports the solution procedure."""

import argparse
import json
import random
from collections import Counter
from itertools import pairwise, permutations
from pathlib import Path

from scene import STOCK

FAMILY = ("bowl", "wine bottle")
SITES = ("plate", "stove", "cabinet top", "wine rack", "cabinet top")
NAMES = (
    "Kira",
    "Noah",
    "Toby",
    "Tess",
    "Leah",
    "Jude",
    "Otto",
    "Vera",
    "Finn",
    "Elle",
    "Rose",
    "Mark",
    "Tara",
    "Milo",
    "Cleo",
    "Yuki",
    "Dale",
    "Iris",
)
PEOPLE = {"train": NAMES[:6], "dev": NAMES[6:12], "test": NAMES[12:]}


def certify(start, changes, q):
    values = list(start)
    for op in changes:
        old = values.copy()
        for i, j in zip(op, op[1:] + op[:1], strict=True):
            values[j] = old[i]
    k = q
    for op in reversed(changes):
        if k in op:
            k = op[op.index(k) - 1]
    assert start[k] == values[q]
    return values[q]


def brief(y, fam, rng):
    obj = FAMILY[fam]
    place = SITES[y]
    return rng.choice(
        [
            STOCK[y],
            f"Deliver the {obj} to the {place}.",
            f"Go to the {place} with the {obj}.",
            f"Set the {obj} down on the {place}.",
            f"Carry the {obj}. Destination is the {place}.",
        ]
    )


def question(names, fam, initial, ops, q, style):
    obj = FAMILY[fam]
    places = [SITES[i] if i >= 0 else "spare station" for i in initial]
    heads = ", ".join(
        f"{name}: {place}" for name, place in zip(names, places, strict=True)
    )
    if style == "transfer":
        lines = [f"Move the {obj}. Three people hold delivery tickets. {heads}."]
        for op in ops:
            if len(op) == 2:
                a, b = op
                lines.append(f"{names[a]} swaps tickets with {names[b]}.")
            else:
                a, b, c = op
                lines.append(
                    f"Pass tickets simultaneously: {names[a]} to {names[b]}, {names[b]} to {names[c]}, {names[c]} to {names[a]}."
                )
        lines.append(f"Use the destination on {names[q]}'s final ticket.")
    elif style == "roster":
        lines = [
            f"Deliver the {obj} to the station finally assigned to {names[q]}.",
            f"At the start, {heads}.",
            "Apply these changes in sequence.",
        ]
        for op in ops:
            a, b = op
            lines.append(
                f"Exchange the current assignments of {names[a]} and {names[b]}."
            )
    else:
        raise ValueError(style)
    return " ".join(lines)


def pair(fam, style, rng, answers):
    assert style in ("roster", "transfer")
    initial = [0, 1, 2] if fam == 0 else [3, 4, -1]
    swaps = [(0, 1), (0, 2), (1, 2)]
    choices = swaps + ([(0, 1, 2), (1, 0, 2)] if style == "transfer" else [])
    for _ in range(2000):
        rng.shuffle(initial)
        n = rng.choice((3, 4))
        ops = [rng.choice(choices) for _ in range(n)]
        if style == "transfer" and sum(len(c) == 3 for c in ops) != 1:
            continue
        pick = rng.randrange(3)
        possible = {x: [] for x in answers}
        for order in sorted(set(permutations(ops))):
            if any(u == v for u, v in pairwise(order)):
                continue
            target = certify(initial, order, pick)
            if target in possible:
                possible[target].append(order)
        if all(possible.values()):
            return initial.copy(), pick, [rng.choice(possible[x]) for x in answers]
    raise RuntimeError("could not balance paired answers")


def make(split, kind, count):
    assert split in PEOPLE and kind in ("roster", "transfer")
    seed = {"train": 692413, "dev": 875021, "test": 1429781}[split] + (
        431 if kind == "transfer" else 0
    )
    rng = random.Random(seed)
    schedule = []
    for _ in range((count + 4) // 5):
        block = [(0, (0, 1)), (0, (1, 2)), (0, (2, 0)), (1, (3, 4)), (1, (3, 4))]
        rng.shuffle(block)
        schedule += block
    rows = []
    for j, (fam, keys) in enumerate(schedule[:count]):
        keys = list(keys)
        rng.shuffle(keys)
        names = rng.sample(PEOPLE[split], 3)
        init, q, ops = pair(fam, kind, rng, keys)
        prompts = []
        for arm, seq in enumerate(ops):
            y = certify(init, seq, q)
            assert y == keys[arm] and 0 <= y < 5
            text = question(names, fam, init, seq, q, kind)
            prompts.append(text)
            row = {
                "split": split,
                "family": kind,
                "case": j,
                "pair": arm,
                "object": fam,
                "goal": y,
                "question": text,
            }
            rows.append(row)
        assert prompts[0] != prompts[1] and Counter(prompts[0].split()) == Counter(
            prompts[1].split()
        )
    assert len({x["question"] for x in rows}) == len(rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    for split, n in (("dev", 15), ("test", 20)):
        for family in ("roster", "transfer"):
            data = make(split, family, n)
            print(split, family, len(data), Counter(x["goal"] for x in data))
            (args.out / f"{split}-{family}.json").write_text(
                json.dumps(data, indent=2) + "\n"
            )
