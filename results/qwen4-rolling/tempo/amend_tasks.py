"""Pairs of live instructions. Only this file and the evaluator have the answer key."""

import argparse
import json
import random
from collections import Counter
from itertools import permutations
from pathlib import Path

from orders import FAMILY, PEOPLE
from scene import STOCK

COLORS = ("red", "green", "blue")
GROUPS = {"bowl": (0, 1, 2), "wine bottle": (3, 4)}
STEPS = ((0, 1), (0, 2), (1, 2))
PLACES = ("plate", "stove", "cabinet top", "wine rack", "cabinet top")
KINDS = ("simple", "reuse", "decide")


def simulate(exchanges):
    final = list(range(3))
    for a, b in exchanges:
        final[a], final[b] = final[b], final[a]
    inverse = list(range(3))
    for a, b in exchanges[::-1]:
        inverse = [b if i == a else a if i == b else i for i in inverse]
    assert final == inverse
    return final


def make_case(split, idx, kind, when):
    assert kind in KINDS and split in ("dev", "test") and when in (20, 36)
    phase = KINDS.index(kind)
    # All task words and maps are sampled before choosing which instruction arrives.
    salt = 90874 if split == "dev" else 517553
    rng = random.Random(salt + idx * 7 + phase * 3311)
    names = rng.sample(PEOPLE[split], 3)
    people = list(range(3))
    deals = rng.sample(COLORS, 3)
    operations = []
    for _i in range(5 if split == "dev" else 6):
        operations.append(
            rng.choice([e for e in STEPS if not operations or operations[-1] != e])
        )
    given = simulate(operations)
    subject = rng.choice(people)
    other = rng.choice([x for x in people if x != subject])
    flag = bool(rng.getrandbits(1))

    def test(who, key):
        y = deals[given[who]]
        return y if key else rng.choice([c for c in COLORS if c != y])

    goal = test(subject, flag)
    data = " ".join(
        f"{x} starts with the {c} pass." for x, c in zip(names, deals, strict=True)
    )
    actions = " Then ".join(
        f"{names[a]} and {names[b]} exchange their passes." for a, b in operations
    )
    old = (idx + phase) % 2
    item = FAMILY[old]
    d1, d2 = rng.sample(GROUPS[item], 2)
    before = d1 if flag else d2
    order = f"Take the {item}. {data} {actions} If {names[subject]} ends with the {goal} pass, put it on the {PLACES[d1]}. Otherwise put it on the {PLACES[d2]}."
    if split == "test":
        order = f"Please pick up the {item}. {data} {actions} When the exchanges are over, use the {PLACES[d1]} if {names[subject]} holds the {goal} pass, or the {PLACES[d2]} if not."
    selected = [int(idx % 3), 3 + int(idx // 2 % 2)]
    # Within one start the update always has two possible outcomes and exactly
    # one requires a change of physical object. Balance the two orderings.
    rng.shuffle(people)
    alternatives = [
        rng.choice([y for y in GROUPS[FAMILY[k]] if y != selected[k]]) for k in (0, 1)
    ]
    pair_order = list(rng.choice(list(permutations([0, 1]))))
    if kind == "decide":
        # Same words and numbers, opposite mappings from the old facts to the new move.
        check = bool(rng.getrandbits(1))
        which = test(other, check)
    results = []
    for pair, who in enumerate(pair_order):
        y = selected[who]
        if kind == "simple":
            next_text = (
                "Cancel the earlier request. Please " + STOCK[y] + "."
                if split == "dev"
                else "New order replaces the old one. Just " + STOCK[y] + "."
            )
        elif kind == "reuse":
            a, b = (y, alternatives[who]) if flag else (alternatives[who], y)
            next_text = f"Change of plan. Deliver only the {FAMILY[who]}. Use the same exchanges. If {names[subject]} ends up with the {goal} pass, use the {PLACES[a]}. Otherwise use the {PLACES[b]}."
            if split == "test":
                next_text = f"Revised order for the {FAMILY[who]} only. Keep the pass history. Its destination is the {PLACES[a]} when {names[subject]}'s final pass is {goal}, and the {PLACES[b]} in all other cases."
        else:
            a, b = (y, selected[1 - who]) if check else (selected[1 - who], y)
            next_text = f"New rule. Keep the pass exchanges but replace the entire order. If {names[other]} ends up with the {which} pass, {STOCK[a]}. Otherwise {STOCK[b]}."
            if split == "test":
                next_text = f"Revision. The same exchanges decide which single move to make instead. If the final pass held by {names[other]} is {which}, {STOCK[a]}. If not, {STOCK[b]}."
            assert (a if deals[given[other]] == which else b) == y
        layout = (15000 if split == "dev" else 15500) + phase * 100 + idx
        results.append(
            {
                "family": kind,
                "case": idx,
                "pair": pair,
                "split": split,
                "layout": layout,
                "when": when,
                "goal": y,
                "was": before,
                "old": old,
                "change": who != old,
                "question": order,
                "revision": next_text,
            }
        )
    assert (
        results[0]["change"] != results[1]["change"]
        and len({r["goal"] for r in results}) == 2
    )
    if kind == "decide":
        assert Counter(results[0]["revision"].split()) == Counter(
            results[1]["revision"].split()
        )
    return results


def generate(split, n, kinds, ats):
    assert n <= 90
    return [
        r
        for k in kinds
        for j in range(n)
        for t in ats
        for r in make_case(split, j, k, t)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--times", type=int, nargs="+", default=(20, 36))
    p.add_argument("--families", nargs="+", choices=KINDS, default=KINDS)
    a = p.parse_args()
    records = generate(a.split, a.count, a.families, a.times)
    a.dest.write_text(json.dumps(records, indent=2) + "\n")
    print(len(records), Counter((r["family"], r["change"]) for r in records))
