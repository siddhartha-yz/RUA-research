"""Can the robot tell which part of its task is knowable before a new camera image?

Evaluator only. The same comparison and the same unseen color exchange roles.
No stage bit, item bit, answer, event time or recipe goes to the actor.
"""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

from orders import SITES

NAMES = {
    "dev": ["Fay", "Liam", "Hugo", "Sasha", "Quinn", "Ken", "Nora", "Oscar", "Ava", "Tomas", "Robin", "Meg"],
    "test": ["Inez", "Matt", "Raj", "Lucy", "Zack", "Pia", "Ezra", "Opal", "Shawn", "Jude", "Rita", "Devin", "Simon", "Uma", "Vin", "Leo"],
}
OFFSET = {"dev": 35400, "test": 35600}
N = {"dev": 8, "test": 24}
T = 40


def ledger(rng, names, dev):
    # Reverse the answer by exchanging the other two handling charges.
    # The person asked about keeps exactly the same three numbers.
    who, x, y = rng.sample(names, 3)
    people = [who, x, y]
    rng.shuffle(people)
    for _ in range(3000):
        bill = {
            k: (rng.randint(2, 8), rng.randint(4, 14), rng.randint(3, 25))
            for k in people
        }
        if len({w[-1] for w in bill.values()}) < 3:
            continue
        arm = {}
        for flip in (False, True):
            lines = []
            sums = {}
            for person in people:
                a, b, _ = bill[person]
                other = {x: y, y: x}.get(person, person) if flip else person
                fee = bill[other][2]
                sums[person] = a * b + fee
                assert sums[person] == sum([b] * a + [fee])
                lines.append(
                    f"{person} orders {a} meals at {b} each, plus {fee} for shipping."
                    if dev
                    else f"{person} buys {a} boxes at {b} dollars per box and pays a single delivery fee of {fee} dollars."
                )
            if len(set(sums.values())) < 3:
                continue
            m = sorted(sums.values())[1] == sums[who]
            assert (sum(v < sums[who] for v in sums.values()) == 1) == m
            arm[m] = (" ".join(lines), [sums[n] for n in people])
        if len(arm) == 2:
            cond = (
                f"{who} pays the middle total"
                if dev
                else f"{who}'s total payment ranks second among the three"
            )
            return arm, cond
    raise RuntimeError("could not balance fees")


def relay(rng, names, dev):
    # Identical endpoints and immediate neighbors of the queried guest.
    # The side on which an additional intermediate guest occurs must be inferred.
    a, b, c, d, e, f = rng.sample(names, 6)
    rank = rng.choice((3, 4))
    order = list(range(5))
    rng.shuffle(order)
    direction = [rng.getrandbits(1) for _ in order]
    table = {}
    for seq in ((a, b, c, d, e, f), (a, e, b, c, d, f)):
        edges = list(itertools.pairwise(seq))
        # Fix the two relations directly mentioning c at the same text positions.
        fixed = [(b, c), (c, d)]
        pairs = fixed + [edge for edge in edges if c not in edge]
        clauses = []
        for k in order:
            lft, rgt = pairs[k]
            if dev:
                phrase = (
                    f"{rgt} arrived after {lft}"
                    if direction[k]
                    else f"{lft} arrived before {rgt}"
                )
            else:
                phrase = (
                    f"{rgt} finished behind {lft}"
                    if direction[k]
                    else f"{lft} finished ahead of {rgt}"
                )
            clauses.append(phrase + ".")
        valid = [
            v
            for v in itertools.permutations(seq)
            if all(v.index(x) < v.index(y) for x, y in pairs)
        ]
        assert valid == [seq]
        statement = (
            "Six guests arrived at different times. "
            if dev
            else "Six people ran a race with no ties. "
        ) + " ".join(clauses)
        table[seq[rank - 1] == c] = (statement, list(seq))
    assert len(table) == 2
    cond = (
        c
        + (" arrived " if dev else " finished ")
        + ("third" if rank == 3 else "fourth")
    )
    return table, cond


def words(s):
    return Counter(re.findall(r"\w+|[^\w\s]", s.lower()))


def make(split):
    dev = split == "dev"
    rng = random.Random(618129 if dev else 381512)
    rows = []
    for i in range(N[split]):
        family = "fee" if i % 2 == 0 else "race"
        solve = ledger if family == "fee" else relay
        variants, hypothesis = solve(rng, NAMES[split], dev)
        take = "bowl" if rng.getrandbits(1) else "wine bottle"
        fallback = "wine bottle" if take == "bowl" else "bowl"
        if not i % 4:
            surface = 0
        elif i % 4 == 1 or i % 4 == 2:
            surface = 1
        else:
            surface = 0
        color = rng.choice(("red", "blue"))
        test = f"the plate looks {color} in the next view"
        remark = "The plate will flash red or blue. Ignore colors elsewhere."
        tint = 0 if dev else rng.choice((1, 2))
        window = [rng.randint(33, 38), rng.randint(44, 51)]
        exemplar = None
        for k in range(8):
            late = bool(k // 4)
            truth = bool(k // 2 % 2)
            shown = k % 2
            color_match = ("red", "blue")[shown] == color
            information, check = variants[truth]
            first, second = (test, hypothesis) if late else (hypothesis, test)
            if dev:
                order = (
                    f"{information} {remark} Take the {take} if {first}, otherwise take the {fallback}. "
                    f"Use the cabinet top if {second}. Otherwise put the bowl on the {SITES[surface]} or the wine bottle on the wine rack, whichever item was chosen."
                )
            else:
                order = (
                    f"{information} {remark} Move just one item. If {first}, pick the {take}, otherwise pick the {fallback}. "
                    f"If {second}, set it on the cabinet top. Otherwise its destination depends on the item: {SITES[surface]} for the bowl, wine rack for the wine bottle."
                )
            if exemplar is None:
                exemplar = words(order)
            assert words(order) == exemplar
            pick, cabinet = (color_match, truth) if late else (truth, color_match)
            item = int((take if pick else fallback) == "wine bottle")
            goal = (2, 4)[item] if cabinet else (surface, 3)[item]
            assert item == int(goal >= 3)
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
                    "question": order,
                    "audit": check,
                }
            )
        group = rows[-8:]
        assert len({x["question"] for x in group}) == 4
        for k, x in enumerate(group):
            for shift in (1, 2):
                y = group[k ^ shift]
                assert (x["question"] == y["question"]) == (shift == 1)
                assert (x["item"] != y["item"]) == (shift == (1 if k >= 4 else 2))
                assert x["goal"] != y["goal"]
            assert (group[k ^ 4]["goal"] == x["goal"]) == (
                (k % 2 == int(color == "blue")) == bool(k // 2 % 2)
            )
        assert Counter(t["goal"] for t in group) == Counter(
            {2: 2, 3: 2, 4: 2, surface: 2}
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    a = p.parse_args()
    rows = make(a.split)
    body = json.dumps(rows, sort_keys=True, indent=1) + "\n"
    a.out.write_text(body)
    print(
        len(rows),
        hashlib.sha256(body.encode()).hexdigest()[:16],
        Counter(t["goal"] for t in rows),
    )
