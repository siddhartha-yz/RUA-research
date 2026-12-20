"""Balanced text-only order changes on the three previous butter worlds.

The scoring key is calculated here. No order parser is part of the robot.
"""

import random
import json
import hashlib
from collections import Counter
from commands import WORDS

ITEMS = (9, 7, 3, 1, 5)
PEOPLE = ("Mina", "Alex", "Sam", "Ivy", "Ben")
SCENES = (24, 27, 30)


def solve(mapping, changes, who):
    x = dict(mapping)
    for pair in changes:
        if len(pair) == 2:
            a, b = pair
            x[a], x[b] = x[b], x[a]
        else:
            a, b, c = pair
            x[b], x[c], x[a] = x[a], x[b], x[c]
    return x[who]


def verify(mapping, changes, who):
    # Invert the permutation, tracing one recipient backwards only.
    for change in changes[::-1]:
        if who in change:
            who = change[(change.index(who) - 1) % len(change)]
    return mapping[who]


def document(mapping, changes, who):
    text = "Put the butter back now. Then pack one item. The original orders were: "
    text += ", ".join(f"{p} ordered {WORDS[k]}" for p, k in mapping.items()) + ". "
    text += "Apply the updates in order. "
    for event in changes:
        if len(event) == 2:
            text += f"{event[0]} and {event[1]} swapped their current orders. "
        else:
            a, b, c = event
            text += f"{a}, {b}, and {c} passed their current orders around: {a} to {b}, {b} to {c}, {c} to {a}, simultaneously. "
    return text + f"Put only {who}'s final item in the basket."


def orders():
    rng = random.Random(901732)
    out = []
    seen = set()
    for kind in ("exchange", "relay"):
        for scene in SCENES:
            for rep in range(4):
                idx = len(out) // 2
                for _ in range(5000):
                    people = rng.sample(PEOPLE, 5)
                    mapping = dict(zip(people, rng.sample(ITEMS, 5)))
                    who = rng.choice(people)
                    order = [rng.sample(people, 2) for _ in range(3)]
                    if kind == "relay":
                        order[1] = rng.sample(people, 3)
                    if len({tuple(sorted(u)) for u in order}) < 3:
                        continue
                    p = rng.choice((0, 1))
                    alt = order.copy()
                    alt[p], alt[p + 1] = order[p + 1], order[p]
                    if solve(mapping, order, who) == solve(mapping, alt, who):
                        continue
                    if sum(who in q for q in order) == 0:
                        continue
                    break
                else:
                    raise RuntimeError("no order")
                variants = [order, alt]
                rng.shuffle(variants)
                pair = []
                for branch, moves in enumerate(variants):
                    goal = solve(mapping, moves, who)
                    assert verify(mapping, moves, who) == goal
                    prompt = document(mapping, moves, who)
                    assert prompt not in seen
                    seen.add(prompt)
                    pair.append(
                        dict(
                            scene=scene,
                            num=idx,
                            branch=branch,
                            family=kind,
                            sample=rep == 0,
                            request=prompt,
                            y=goal,
                            direct=f"Put the butter back now. Then put the {WORDS[goal]} in the basket.",
                        )
                    )
                assert Counter(pair[0]["request"].split()) == Counter(
                    pair[1]["request"].split()
                )
                assert pair[0]["y"] != pair[1]["y"]
                out.extend(pair)
    assert len(out) == 48 and sum(v["sample"] for v in out) == 12
    return out


def brief():
    data = orders()
    return dict(
        count=len(data),
        items=dict(Counter(q["y"] for q in data)),
        first=[q["y"] for q in data if q["sample"]],
        sha256=hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
    )


if __name__ == "__main__":
    print(brief())
