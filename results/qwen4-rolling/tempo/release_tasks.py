"""A matched 2 by 2 experiment: which product is implied, and must it be picked first?

Only these offline functions know whether the inferred product goes first.
The actor is shown a single English instruction and two RGB views.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from itertools import permutations
from pathlib import Path

from bag_rank import PEOPLE
from bag_tasks import (
    DEV_NAMES,
    ITEMS,
    OMIT,
    TEST_NAMES,
    TRAIN,
    TRAINERS,
    describe,
    direct,
)

BUYERS = (
    "Wendy",
    "Lucy",
    "Jill",
    "Mira",
    "Cody",
    "Shawn",
    "Nelson",
    "Theo",
    "Grace",
    "Russell",
    "Wilma",
    "Judy",
)
assert not set(BUYERS) & set(TRAINERS + TEST_NAMES + DEV_NAMES + PEOPLE)
assert set(OMIT) == {v[::-1] for v in OMIT}
assert set(TRAIN) == {v[::-1] for v in TRAIN}


def tokens(s):
    return Counter(re.findall(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]", s.lower()))


def row(message, code, layout, case, pair, family, split):
    assert len(code) == 2 and code in (OMIT if split == "test" else TRAIN)
    return {
        "question": message,
        "direct": direct(code),
        "code": code,
        "layout": layout,
        "case": case,
        "pair": pair,
        "family": family,
        "split": split,
    }


def order(rng, anchor, products, names, dev):
    if dev:
        extra = rng.choice(
            [s[1] for s in TRAIN if s[0] == anchor and s[1] not in products]
        )
        third = extra
    else:
        third = next(s[1] for s in TRAIN if s[0] == anchor and s[1] not in products)
    catalog = products + [third, None]
    rng.shuffle(catalog)
    desc = " ".join(
        f"{p} requests the {describe(v)}." if v else f"{p} is just watching."
        for p, v in zip(names, catalog, strict=True)
    )
    if dev:
        a, b = [catalog.index(v) for v in products]
        ends = [k for k in range(4) if k not in (a, b)]
        rng.shuffle(ends)
        idx = rng.sample(range(3), 3)
        which = rng.choice([1, 2])
        query = f"the product of the customer who entered {['first', 'second', 'third'][which]}"
        for side in range(2):
            mid = [a, b] if (which == 1) == (side == 0) else [b, a]
            lineup = [ends[0], *mid, ends[1]]
            constraints = [(lineup[k], lineup[k + 1]) for k in idx]
            text = " ".join(
                f"{names[y]} entered after {names[x]}." for x, y in constraints
            )
            options = [
                p
                for p in permutations(range(4))
                if all(p.index(u) < p.index(v) for u, v in constraints)
            ]
            assert len(options) == 1 and catalog[options[0][which]] == products[side]
            yield f"Everyone entered separately. {desc} {text}", query, products[side]
    else:
        raise ValueError("training uses different tasks")


def train():
    rng = random.Random(5301721)
    result = []
    # 12 rounds, each covering all 18 pairs and their reverse. The student
    # gets a demonstration's two product IDs, never a time to start moving.
    for clock in range(12):
        for k, edge in enumerate(TRAIN):
            x, y = edge
            options = [v[1] for v in TRAIN if v[0] == x]
            rng.shuffle(options)
            people = rng.sample(TRAINERS, 3)
            text = " ".join(
                f"{n} picked the {describe(o)}."
                for n, o in zip(people, options, strict=True)
            )
            previous = None
            for _ in range([1, 2, 3, 4][clock % 4]):
                i, j = rng.choice(
                    [(a, b) for a, b in ((0, 1), (0, 2), (1, 2)) if (a, b) != previous]
                )
                previous = (i, j)
                options[i], options[j] = options[j], options[i]
                text += f" {people[i]} and {people[j]} exchanged their selections."
            name = people[options.index(y)]
            fixed = f"the {describe(x)}"
            query = rng.choice(
                [
                    f"{name}'s final selection",
                    f"what {name} ends up with",
                    f"the product that {name} now wants",
                ]
            )
            for reverse, parts in enumerate(((fixed, query), (query, fixed))):
                u, v = parts
                pair = 2 * k + reverse
                msg = rng.choice(
                    [
                        f"Fill the basket. First pack {u}, then pack {v}.",
                        f"Put {u} in the basket before adding {v}.",
                        f"Start with {u} and finish with {v} in the basket.",
                    ]
                )
                body = f"{msg} {text}" if clock % 2 else f"{text} {msg}"
                result.append(
                    row(
                        body,
                        edge[::-1] if reverse else edge,
                        21500 + clock,
                        clock,
                        pair,
                        "trades",
                        "train",
                    )
                )
    assert len(result) == 432 and Counter(r["code"] for r in result) == {
        z: 24 for z in TRAIN
    }
    return result


def payments(rng, anchor, products, names):
    # Swap two quantities, keeping every name and verb in its original position.
    edges = [(i, j) for i in range(3) for j in range(3) if i != j]
    for _ in range(10000):
        cash = rng.sample(range(36, 87), 3)
        moves = rng.sample(edges, 4)
        amounts = rng.sample(range(4, 30), 4)
        a, b = rng.sample(range(4), 2)
        twin = amounts.copy()
        twin[a], twin[b] = twin[b], twin[a]

        def winner(pay, cash=cash, moves=moves):
            cur = cash.copy()
            for (i, j), v in zip(moves, pay, strict=True):
                cur[i] -= v
                cur[j] += v
                if cur[i] < 0:
                    return -1
            assert sum(cur) == sum(cash)
            check = [
                cash[k]
                + sum(
                    v * ((q == k) - (p == k))
                    for (p, q), v in zip(moves, pay, strict=True)
                )
                for k in range(3)
            ]
            assert check == cur
            if len(set(cur)) < 3:
                return -1
            return cur.index(max(cur))

        p, q = winner(amounts), winner(twin)
        if min(p, q) >= 0 and p != q:
            break
    else:
        raise RuntimeError("could not make an unambiguous exchange")
    alt = rng.choice([v[1] for v in TRAIN if v[0] == anchor])
    wishes = {p: products[0], q: products[1], 3 - p - q: alt}
    intro = " ".join(
        f"{names[i]} has {cash[i]} credits and orders the {describe(wishes[i])}."
        for i in rng.sample(range(3), 3)
    )
    query = "the order from the person with the most credits left"
    for side, seq in enumerate((amounts, twin)):
        exchange = " ".join(
            f"{names[i]} pays {names[j]} {v} credits."
            for (i, j), v in zip(moves, seq, strict=True)
        )
        assert wishes[winner(seq)] == products[side]
        yield intro + " " + exchange, query, products[side]


def tasks(split):
    if split == "train":
        return train()
    dev = split == "dev"
    assert dev or split == "test"
    rng = random.Random(993841 if dev else 418739)
    out = []
    for case in range(12 if dev else 24):
        start = (22650 if dev else 32400) + case
        x = ITEMS[case % 6]
        pair = rng.sample([k[1] for k in (TRAIN if dev else OMIT) if k[0] == x], 2)
        if dev:
            family = "entry"
            group = order(rng, x, pair, rng.sample(DEV_NAMES, 4), True)
        else:
            family = "balance"
            group = payments(rng, x, pair, rng.sample(BUYERS, 3))
        block = []
        for side, (info, query, y) in enumerate(group):
            for rev, (a, b) in enumerate(
                ((f"the {describe(x)}", query), (query, f"the {describe(x)}"))
            ):
                final = (
                    f"Pack {a} first and {b} second in the basket."
                    if dev
                    else f"Load exactly two items into the basket. Begin with {a} and follow with {b}."
                )
                question = (
                    f"{final} {info}" if (case // 6 + case) % 2 else f"{info} {final}"
                )
                block.append(
                    row(
                        question,
                        y + x if rev else x + y,
                        start,
                        case,
                        side + 2 * rev,
                        family,
                        split,
                    )
                )
        block.sort(key=lambda u: u["pair"])
        assert all(tokens(z["question"]) == tokens(block[0]["question"]) for z in block)
        assert len({z["code"] for z in block}) == 4
        for i in (0, 1):
            assert block[i]["code"][::-1] == block[i + 2]["code"]
            if not dev:
                assert (
                    sum(
                        a != b
                        for a, b in zip(
                            block[2 * i]["question"].split(),
                            block[2 * i + 1]["question"].split(),
                            strict=True,
                        )
                    )
                    == 2
                )
        out += block
    assert len(out) == len({z["question"] for z in out})
    if not dev:
        for side in (0, 1):
            assert Counter(z["code"] for z in out if z["pair"] // 2 == side) == {
                c: 4 for c in OMIT
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "dev", "test"))
    p.add_argument("file", type=Path)
    a = p.parse_args()
    rows = tasks(a.split)
    a.file.write_text(json.dumps(rows, indent=2) + "\n")
    print(
        a.split,
        len(rows),
        hashlib.sha256(a.file.read_bytes()).hexdigest()[:16],
        max(len(v["question"].split()) for v in rows),
    )
