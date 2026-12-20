"""Grocery requests. Training answers and action supervision share the same 18 directed pairs."""

import argparse
import json
import random
from collections import Counter
from itertools import permutations
from pathlib import Path

from bag_world import LABELS

ITEMS = "012456"
OMIT = ("02", "20", "25", "52", "15", "51", "16", "61", "46", "64", "04", "40")
TRAIN = tuple(x + y for x in ITEMS for y in ITEMS if x != y and x + y not in OMIT)

TITLES = list(LABELS)
TITLES[1] = "cream cheese box"
TRAINERS = (
    "Dana",
    "Laura",
    "Noah",
    "Kyle",
    "June",
    "Olivia",
    "Steve",
    "Kelly",
    "Annie",
    "Tom",
    "Pete",
    "Sam",
)
DEV_NAMES = (
    "Tia",
    "Alan",
    "Hannah",
    "Ed",
    "Luis",
    "Kara",
    "Ben",
    "Gavin",
    "Chris",
    "Joan",
)
TEST_NAMES = (
    "Finn",
    "Lea",
    "Ken",
    "Beth",
    "Kim",
    "Julia",
    "Rob",
    "Alice",
    "Roy",
    "Sofia",
    "Marco",
    "Nora",
)


def direct(edge):
    m, k = (TITLES[int(v)] for v in edge)
    return f"Put the {m} in the basket first, then the {k} in the same basket."


def describe(bit):
    return TITLES[int(bit)]


def train():
    rng = random.Random(581914)
    out = []
    for i in range(24):
        for k, code in enumerate(TRAIN):
            a, b = code
            head = describe(a)
            tail = describe(b)
            t = i % 6
            if t == 0:
                q = direct(code)
            elif t == 1:
                q = f"put both the {head} and the {tail} in the basket"
            elif t == 2:
                q = rng.choice(
                    [
                        f"Pack the {head} and then the {tail} in the basket.",
                        f"In order, put these in the basket: {head}, {tail}.",
                        f"Load two things in the basket. Start with the {head}. Finish with the {tail}.",
                    ]
                )
            else:
                others = [v[1] for v in TRAIN if v[0] == a]
                rng.shuffle(others)
                people = rng.sample(TRAINERS, 3)
                lines = " ".join(
                    f"{n} chose the {describe(y)}."
                    for n, y in zip(people, others, strict=True)
                )
                x = others.index(b)
                if t == 3:
                    q = f"Put the {head} in the basket first. Add what {people[x]} ordered. {lines}"
                elif t == 4:
                    q = f"The first pickup is the {head}. {lines} The second pickup is {people[x]}'s choice. Place both in the basket."
                else:
                    y = rng.choice([j for j in range(3) if j != x])
                    q = f"Start by packing the {head} into the basket. {lines} {people[x]} trades choices with {people[y]}. Pack {people[y]}'s new choice in the same basket."
            out.append(
                {
                    "question": q,
                    "code": code,
                    "layout": 21500 + i,
                    "case": i,
                    "pair": k,
                    "family": "language",
                    "split": "train",
                    "style": t,
                }
            )
    assert len(out) == 432 and not set(OMIT) & {r["code"] for r in out}
    return out


def speakers(split):
    assert split in ("dev", "test")
    return DEV_NAMES if split == "dev" else TEST_NAMES


def choices(split):
    return TRAIN if split == "dev" else OMIT


def build_order(rng, split, initial, pair):
    # The list of facts is shuffled. Two facts per pair can reverse which
    # customer is in the requested position without changing the word counts.
    names = rng.sample(speakers(split), 4)
    add = rng.choice(
        [v[1] for v in TRAIN if v.startswith(initial) and v[1] not in pair]
    )
    candidates = list(pair) + [add, None]
    rng.shuffle(candidates)
    lines = " ".join(
        f"{n} wants the {describe(y)}." if y else f"{n} made no request."
        for n, y in zip(names, candidates, strict=True)
    )
    # Put both candidate owners at interior positions and exchange them.
    # Endpoints stay fixed, so every name has the same multiplicity.
    fixed = [j for j, v in enumerate(candidates) if v not in pair]
    rng.shuffle(fixed)
    order = [fixed[0], candidates.index(pair[0]), candidates.index(pair[1]), fixed[1]]
    position = rng.choice((1, 2))
    if position == 2:
        order[1:3] = order[1:3][::-1]
    idx = rng.sample(range(3), 3)
    flip = rng.getrandbits(1)
    requests = []
    for v in pair:
        clues = [(order[j], order[j + 1]) for j in idx]
        facts = " ".join(
            f"{names[right]} came after {names[left]}."
            if flip
            else f"{names[left]} arrived before {names[right]}."
            for left, right in clues
        )
        valid = [
            p
            for p in permutations(range(4))
            if all(p.index(left) < p.index(right) for left, right in clues)
        ]
        assert len(valid) == 1 and candidates[valid[0][position]] == v
        ordinal = ["first", "second", "third"][position]
        first = describe(initial)
        q = f"Place the {first} into the basket first. Four customers arrived at different times. {lines} {facts} Now add the item requested by the person who arrived {ordinal}."
        requests.append(q)
        order[1:3] = order[1:3][::-1]
    assert Counter(requests[0].split()) == Counter(requests[1].split())
    return requests


def problems(split="dev", n=4):
    rng = random.Random(372087 if split == "dev" else 681904)
    out = []
    for j in range(n):
        for k, x in enumerate(ITEMS):
            rest = [e[1] for e in choices(split) if e.startswith(x)]
            pair = rng.sample(rest, 2)
            family = "order"
            q = build_order(rng, split, x, pair)
            case = 6 * j + k
            for arm, (y, body) in enumerate(zip(pair, q, strict=True)):
                code = x + y
                assert code in choices(split)
                out.append(
                    {
                        "question": body,
                        "direct": direct(code),
                        "code": code,
                        "layout": case + (22650 if split == "dev" else 24000),
                        "case": case,
                        "pair": arm,
                        "family": family,
                        "split": split,
                    }
                )
    assert len(out) == len({r["question"] for r in out}) == 12 * n
    if split == "test":
        assert set(Counter(r["code"] for r in out).values()) == {n}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "dev", "test"))
    p.add_argument("dest", type=Path)
    p.add_argument("--count", type=int, default=4)
    a = p.parse_args()
    req = train() if a.split == "train" else problems(a.split, a.count)
    print(len(req), Counter(r["code"] for r in req))
    a.dest.write_text(json.dumps(req, indent=2) + "\n")
