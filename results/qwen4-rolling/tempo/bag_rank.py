"""A separate task generator: swap just two discounts to change the answer.

Every pair has the same words, punctuation and numbers. Price and quantity
distributions are generated before assigning a physical item to a customer.
The two correct continuations are equally frequent for every first item.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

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

PEOPLE = (
    "Ava",
    "Victor",
    "Will",
    "Owen",
    "Pam",
    "Mei",
    "Ethan",
    "Chloe",
    "Ian",
    "Rose",
    "Vincent",
    "Maya",
)
assert set(PEOPLE).isdisjoint((*TRAINERS, *TEST_NAMES, *DEV_NAMES))


def middle(items):
    a = [price * quantity - credit for quantity, price, credit in items]
    if len(set(a)) != 3 or min(a) <= 0:
        return -1
    j = sorted(range(3), key=lambda k: a[k])[1]
    assert sum(v < a[j] for v in a) == sum(v > a[j] for v in a) == 1
    return j


def bills(rng):
    for _ in range(10000):
        base = list(
            zip(
                [rng.randrange(2, 9) for _ in range(3)],
                rng.sample(range(11, 50), 3),
                rng.sample(range(2, 44), 3),
                strict=True,
            )
        )
        p, right = rng.sample(range(3), 2)
        twin = list(base)
        twin[p] = (*base[p][:2], base[right][2])
        twin[right] = (*base[right][:2], base[p][2])
        a, b = middle(base), middle(twin)
        if a >= 0 and b >= 0 and a != b:
            return [base, twin], [a, b]
    raise RuntimeError("Could not find unique totals")


def generate(n=8, start=25000, seed=270381):
    rng = random.Random(seed)
    out = []
    for j in range(n * len(ITEMS)):
        initial = ITEMS[j % len(ITEMS)]
        names = rng.sample(PEOPLE, 3)
        pair, answers = bills(rng)
        rest = [v[1] for v in OMIT if v[0] == initial]
        rng.shuffle(rest)
        products = {v: y for v, y in zip(answers, rest, strict=True)}
        z = next(k for k in range(3) if k not in answers)
        products[z] = rng.choice([v[1] for v in TRAIN if v[0] == initial])
        requests = " ".join(
            f"{names[i]} orders the {describe(products[i])}."
            for i in rng.sample(range(3), 3)
        )
        sequence = rng.sample(range(3), 3)
        for side, rows in enumerate(pair):
            numbers = " ".join(
                f"{names[k]} bought {rows[k][0]} tickets at {rows[k][1]} credits each with a single discount of {rows[k][2]} credits."
                for k in sequence
            )
            question = (
                f"Place the {describe(initial)} in the basket first. {requests} "
                f"Use their ticket purchases to decide what to add next. {numbers} "
                "Add only the item ordered by the person whose total payment is in the middle after subtracting each discount once."
            )
            code = initial + products[middle(rows)]
            assert code in OMIT
            out.append(
                {
                    "question": question,
                    "direct": direct(code),
                    "code": code,
                    "layout": start + j,
                    "case": j,
                    "pair": side,
                    "family": "discount",
                    "split": "rank",
                }
            )
        lft, rgt = out[-2:]
        assert Counter(lft["question"].split()) == Counter(rgt["question"].split())
        assert (
            sum(
                x != y
                for x, y in zip(
                    lft["question"].split(), rgt["question"].split(), strict=True
                )
            )
            == 2
        )
        assert lft["code"] != rgt["code"]
    assert Counter(q["code"] for q in out) == {k: n for k in OMIT}
    assert len({v["question"] for v in out}) == len(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    tasks = generate()
    print(len(tasks), Counter(q["code"] for q in tasks))
    a.dest.write_text(json.dumps(tasks, indent=2) + "\n")
