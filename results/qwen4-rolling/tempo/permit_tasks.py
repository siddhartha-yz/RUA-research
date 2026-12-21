"""Independent problem families for testing when to stop a provisional pickup.

Neither goal names nor counts, node degrees or the statements about the queried
endpoints can identify which member of a text pair is true.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from contest_tasks import words
from orders import SITES

OFFSET = {"dev": 37100, "test": 37300}
SIZE = {"dev": 8, "test": 32}
NAMES = {
    "dev": ["Lake", "Gate", "North", "Town", "West", "May", "Mill", "Palm", "East", "Park"],
    "test": ["Oak", "Hall", "Elm", "Dock", "Rock", "River", "South", "Bay", "Bell", "Ash", "Hill", "Pine", "King", "Port", "Sand", "Wind", "Rose", "Gold", "Birch", "Pond"],
}
T = 40


def route(rng, names, dev):
    # Two disjoint chains. Exchange their middle links while leaving the exact
    # first and last services of both chains unchanged.
    a, b, c, d, e, f, g, h = rng.sample(names, 8)
    order = rng.sample(range(6), 6)
    variants = {}
    for left, right in ((c, g), (g, c)):
        edges = [(a, b), (b, left), (c, d), (e, f), (f, right), (g, h)]
        reachable = {a}
        for _ in range(8):
            reachable.update([y for x, y in edges if x in reachable])
        assert (d in reachable) == (left == c)
        clauses = [f"{x} to {y}" for x, y in edges]
        wording = (
            "Only these one-way ferries are available"
            if dev
            else "All trains are one-way. The entire list of services is"
        )
        facts = wording + ": " + ", ".join(clauses[i] for i in order) + "."
        variants[d in reachable] = (
            facts,
            {"paths": sorted(reachable), "from": a, "to": d},
        )
    return variants, f"a passenger can travel from {a} to {d} with transfers"


def inventory(rng, names, dev):
    # Reassign two unequal outflows among the two other stores. All statements
    # involving the store queried, including all its quantities, stay unchanged.
    a, b, c = rng.sample(names, 3)
    order = rng.sample([a, b, c], 3)
    for _ in range(2000):
        stock = {x: rng.randint(32, 88) for x in order}
        inbound = {x: rng.randint(4, 31) for x in order}
        u, v, w = rng.sample(range(6, 30), 3)
        variants = {}
        for p, q in ((u, v), (v, u)):
            counts = {a: w, b: p, c: q}
            final = {x: stock[x] + inbound[x] - counts[x] for x in order}
            if len(set(final.values())) < 3:
                continue
            if dev:
                lines = [
                    f"{x} had {stock[x]} items, got {inbound[x]} more and sold {counts[x]}."
                    for x in order
                ]
            else:
                lines = [
                    f"{x} started with {stock[x]} boxes, received {inbound[x]} and shipped {counts[x]}."
                    for x in order
                ]
            middle = sorted(final, key=final.get)[1]
            variants[middle == a] = (" ".join(lines), {"totals": final, "store": a})
        if len(variants) == 2:
            assert len({sum(v["totals"].values()) for _, v in variants.values()}) == 1
            return variants, f"{a} now has the second largest stock"
    raise ValueError("no pair")


def make(split):
    dev = split == "dev"
    rng = random.Random(280001 if dev else 17654322)
    rows = []
    for i in range(SIZE[split]):
        family = "route" if i % 2 == 0 else "inventory"
        variants, claim = (route if family == "route" else inventory)(
            rng, NAMES[split], dev
        )
        take, other = rng.sample(["bowl", "wine bottle"], 2)
        surface = (i // 2) % 2
        color = rng.choice(("red", "blue"))
        event = f"the plate is {color} in the second image"
        tint = 0 if dev else rng.choice((1, 2))
        window = [rng.randint(32, 38), rng.randint(44, 52)]
        for k in range(8):
            role, positive, shown = bool(k & 4), bool(k & 2), k & 1
            facts, check = variants[positive]
            choice, location = (event, claim) if role else (claim, event)
            if dev:
                question = (
                    f"{facts} Pick up the {take} if {choice}, otherwise pick up the {other}. "
                    f"Put it on the cabinet top if {location}. Otherwise use the {SITES[surface]} for the bowl or the wine rack for the wine bottle."
                )
            else:
                question = (
                    f"{facts} Move one object. Choose the {take} when {choice}, and the {other} in all other cases. "
                    f"When {location}, put it on top of the cabinet. If that condition fails, the bowl goes on the {SITES[surface]} and the wine bottle goes on the wine rack."
                )
            visual = shown == int(color == "blue")
            pick, dest = (visual, positive) if role else (positive, visual)
            item = int((take if pick else other) == "wine bottle")
            goal = (2, 4)[item] if dest else (surface, 3)[item]
            rows.append(
                {
                    "family": family,
                    "split": split,
                    "case": i,
                    "layout": OFFSET[split] + i,
                    "pair": k,
                    "item": item,
                    "goal": goal,
                    "windows": [window],
                    "colors": [shown],
                    "tint": tint,
                    "question": question,
                    "audit": check,
                }
            )
        block = rows[-8:]
        assert len({r["question"] for r in block}) == 4
        assert Counter(r["goal"] for r in block) == Counter(
            {surface: 2, 2: 2, 3: 2, 4: 2}
        )
        for k, r in enumerate(block):
            assert words(r["question"]) == words(block[0]["question"])
            for j in (1, 2):
                s = block[k ^ j]
                assert (r["question"] == s["question"]) == (j == 1)
                assert r["goal"] != s["goal"]
                assert (r["item"] != s["item"]) == (j == (1 if k >= 4 else 2))
            assert (r["goal"] == block[k ^ 4]["goal"]) == (
                (k % 2 == int(color == "blue")) == bool(k & 2)
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=tuple(SIZE), required=True)
    a = p.parse_args()
    rows = make(a.split)
    body = json.dumps(rows, sort_keys=True, indent=1) + "\n"
    a.out.write_text(body)
    print(
        len(rows),
        hashlib.sha256(body.encode()).hexdigest()[:16],
        Counter(x["goal"] for x in rows),
    )
