"""Change just one noun phrase while holding the task, scene and score calculation fixed."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import median

from orders import FAMILY
from scene import STOCK

NAMES = (
    "Mira",
    "Ida",
    "Rachel",
    "Aaron",
    "Harper",
    "Lucas",
    "Jane",
    "Kevin",
    "May",
    "Paul",
    "Alex",
    "Emil",
)
DEST = ("plate", "stove", "cabinet top", "wine rack", "cabinet top")
ALIAS = ("short", "long")


def generate():
    rng = random.Random(29074450)
    out = []
    deck = list(range(36))
    rng.shuffle(deck)
    for i, j in enumerate(deck):
        names = rng.sample(NAMES, 3)
        while True:
            data = list(
                zip(
                    rng.sample(range(3, 9), 3),
                    rng.sample(range(11, 29), 3),
                    rng.sample(range(4, 25), 3),
                    strict=True,
                )
            )
            costs = [n * p - d for n, p, d in data]
            if len(set(costs)) == 3:
                break
        ranking = sorted(range(3), key=costs.__getitem__)
        assert costs[ranking[1]] == median(costs)
        person = rng.randrange(3)
        answer = j // 6 % 2
        check = ranking[1] if answer else rng.choice([ranking[0], ranking[2]])
        old = j % 6 // 3
        bowl = j % 3
        before = 4 if old else 2
        no = 3 if old else (bowl + 1) % 2
        was = before if person == ranking[2] else no
        lines = " ".join(
            f"{name} bought {n} passes for {p} dollars each and used a single discount of {d} dollars."
            for name, (n, p, d) in zip(names, data, strict=True)
        )
        question = (
            f"Pick up the {FAMILY[old]}. {lines} Compare the total amounts paid. "
            f"If {names[person]} spent the most, use the {DEST[before]}. Otherwise use the {DEST[no]}."
        )
        order = [bowl, 3]
        rng.shuffle(order)
        for alias in ALIAS:
            for side, y in enumerate(order):
                left, right = (y, order[1 - side]) if answer else (order[1 - side], y)

                def place(k, variant=alias):
                    phrase = STOCK[k]
                    return (
                        phrase.replace("the rack", "the wine rack")
                        if variant == "long"
                        else phrase
                    )

                body = (
                    f"Replace the original move. Still use those three purchases. If {names[check]} paid the middle amount, "
                    f"{place(left)}. Otherwise {place(right)}."
                )
                assert (left if costs[check] == median(costs) else right) == y
                out.append(
                    {
                        "family": alias,
                        "pair": side,
                        "case": i,
                        "split": "test",
                        "layout": 26000 + i,
                        "when": 28,
                        "old": old,
                        "goal": y,
                        "change": old != int(y >= 3),
                        "was": was,
                        "question": question,
                        "revision": body,
                    }
                )
            assert Counter(out[-2]["revision"].split()) == Counter(
                out[-1]["revision"].split()
            )
        for s in (0, 1):
            a, b = out[-4 + s], out[-2 + s]
            assert (
                a["revision"] != b["revision"]
                and b["revision"].replace("the wine rack", "the rack") == a["revision"]
            )
            assert a["goal"] == b["goal"] and a["question"] == b["question"]
    assert Counter(x["goal"] for x in out) == {0: 24, 1: 24, 2: 24, 3: 72}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    args.dest.write_text(json.dumps(generate(), indent=2) + "\n")
