"""A late instruction can invert what any arithmetic result means for the arm.

Only the evaluation process sees these records. Before tick 40 no destination,
question about one particular name, or second-camera observation is sent to
the policy. Within each group of eight, every single change flips the goal.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from contest_tasks import ledger, relay, words
from orders import FAMILY, SITES

NAMES = {
    "dev": ["Grace", "Terry", "Bob", "Ron", "Nick", "Zoe", "Kay", "Frank", "Leah", "Rose", "Holly", "Nicki"],
    "test": ["Wes", "Arthur", "Emma", "Walt", "Erik", "Nell", "Owen", "Faye", "Gail", "Gary", "Jean", "Nina", "Iris", "Kent", "Lois", "Lynn", "Jess", "Ruth", "Ted", "Gale"],
}
SIZE = {"dev": 8, "test": 24}
OFFSET = {"dev": 36100, "test": 36300}
UPDATE = 40


def make(split):
    dev = split == "dev"
    rng = random.Random(490220 if dev else 695025)
    data = []
    for i in range(SIZE[split]):
        # Every four physical layouts cover the Cartesian product of skills and puzzles.
        item = i // 2 % 2
        obj = FAMILY[item]
        family = ("fee", "race")[i % 2]
        pair = ((0, 1), (0, 2), (1, 2))[(i // 4 + i % 2) % 3] if not item else (3, 4)
        pair = rng.sample(list(pair), 2)
        make_order = relay if i % 2 else ledger
        ledger_pair, ask = make_order(rng, NAMES[split], dev)
        keyword = "arrival order" if dev else "finishing order"
        what = keyword if i % 2 else "order of payments from highest to lowest"
        which = rng.randrange(2)
        color = ["red", "blue"][which]
        tint = 0 if dev else 1 + rng.randrange(2)
        interval = [rng.randint(32, 37), rng.randint(45, 51)]
        g = []
        for k in range(8):
            truth = bool((k >> 1) & 1)
            message = k >> 2
            view = k % 2
            facts, audit = ledger_pair[truth]
            top, other = (SITES[pair[message]], SITES[pair[1 - message]])
            if dev:
                early = f"Pick up the {obj}. {facts} Work out the {what}. A second message will tell you where to put it."
                late = (
                    f"If {ask}, put it on the {top}. Otherwise put it on the {other}. "
                    f"Switch those destinations if the plate in this new picture is {color}."
                )
            else:
                early = (
                    f"Start lifting the {obj}. {facts} Determine the {what}. "
                    "Keep it in mind for the next instruction."
                )
                late = (
                    f"The destination is the {top} if {ask}, and the {other} otherwise. "
                    f"Reverse that choice only if the plate in the new view looks {color}."
                )
            yes = truth != (view == which)
            goal = pair[message if yes else 1 - message]
            assert int(goal >= 3) == item and not any(
                t in early.lower() for t in ("plate", "stove", "cabinet", "rack")
            )
            g.append(
                {
                    "split": split,
                    "case": i,
                    "layout": OFFSET[split] + i,
                    "pair": k,
                    "item": item,
                    "goal": goal,
                    "early": early,
                    "late": late,
                    "family": family,
                    "question": early + " " + late,
                    "colors": [view],
                    "windows": [interval],
                    "tint": tint,
                    "condition": ask,
                    "audit": audit,
                }
            )
        assert len({x["early"] for x in g}) == len({x["late"] for x in g}) == 2
        for k, x in enumerate(g):
            assert words(x["early"]) == words(g[0]["early"]) and words(
                x["late"]
            ) == words(g[0]["late"])
            for b in (1, 2, 4):
                y = g[k ^ b]
                assert (x["early"] != y["early"]) == (b == 2)
                assert (x["late"] != y["late"]) == (b == 4)
                assert (x["colors"] != y["colors"]) == (b == 1)
                assert x["goal"] != y["goal"]
        assert Counter(x["goal"] for x in g) == {pair[0]: 4, pair[1]: 4}
        data.extend(g)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    a = p.parse_args()
    rows = make(a.split)
    body = json.dumps(rows, sort_keys=True, indent=1) + "\n"
    a.out.write_text(body)
    print(
        a.split,
        len(rows),
        hashlib.sha256(body.encode()).hexdigest()[:16],
        Counter(q["goal"] for q in rows),
    )
