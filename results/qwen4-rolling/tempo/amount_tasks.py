"""Cross two different comparisons with the same two one-digit interventions.

Only the evaluation process sees this metadata. The robot receives the early
message and first RGB pair, and two seconds later the late message and new RGB.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from contest_tasks import words
from orders import FAMILY, SITES

NAMES = {
    "dev": ["Blair", "Jo", "Lou", "Mick", "Beth", "Todd", "Mae", "Dan", "Ross", "Kara", "Chad", "Tina"],
    "test": ["Zane", "Fred", "Troy", "Keith", "Kate", "Ivy", "Will", "Anna", "Hank", "Pat", "Mary", "Ray", "Kyle", "Karl", "Cindy", "Asha", "Jean", "June", "Al", "Omar"],
}
OFFSET = {"dev": 39500, "test": 39700}
SIZE = {"dev": 8, "test": 32}
TREATMENTS = ("same", "flip", "placebo", "repeat")


def lines(rng, mid, side, delta, dev):
    # Separate invoice forms with opposite offsets. No final value or
    # intervention occurs on the RHS of an input fact or as a bare product.
    def tuples(want):
        return [
            (a, b, side * (want - a * b))
            for a in range(2, 10)
            for b in range(4, 19)
            if 5 <= side * (want - a * b) < 31 and abs(mid - a * b) > delta
        ]

    def phrase(n, t):
        p, b, c = t
        if dev:
            op = (
                f"plus a single {c} dollar fee"
                if side == 1
                else f"minus a single {c} dollar rebate"
            )
            return f"{n} buys {p} tickets at {b} dollars each, {op}."
        op = f"adds {c} dollars" if side == 1 else f"subtracts {c} dollars"
        return f"{n} orders {p} bags at {b} dollars per bag and then {op} once."

    for _ in range(1000):
        lo = mid - rng.randint(1, delta - 1)
        hi = mid + rng.randint(1, delta - 1)
        vals = [mid, lo, hi]
        options = list(map(tuples, vals))
        if not all(options):
            continue
        samples = [rng.choice(x) for x in options]
        if (
            len({x[0] * x[1] for x in samples}) != 3
            or len({x[2] for x in samples}) != 3
        ):
            continue
        assert all(
            a * b + side * c == v for (a, b, c), v in zip(samples, vals, strict=True)
        )
        return vals, samples, phrase
    raise ValueError(mid)


def make(split):
    rng = random.Random(95673 if split == "dev" else 522499)
    rows = []
    dev = split == "dev"
    for i in range(SIZE[split]):
        mid = 10 * rng.randint(4, 8) + rng.choice([4, 5])
        delta = rng.choice([3, 4])
        side = 1 if i % 2 == 0 else -1
        item = (i // 2) % 2
        order = rng.sample(range(3), 3)
        who, y, z = names = rng.sample(NAMES[split], 3)
        sites = rng.sample(
            (3, 4) if item else ((0, 1), (0, 2), (1, 2))[(i // 4 + i % 2) % 3], 2
        )
        vals, components, phrase = lines(rng, mid, side, delta, dev)
        color_bit = rng.randrange(2)
        color = ("red", "blue")[color_bit]
        direction = rng.choice([1, -1])
        comp = "more" if direction == 1 else "less"
        reverse = rng.randrange(2)
        interval = [rng.randint(32, 38), rng.randint(44, 51)]
        tint = 0 if dev else rng.choice([1, 2])
        for k in range(8):
            shown, swap, test = k % 2, k // 2 % 2, k // 4
            active = swap ^ reverse
            idx = [0, 1 + active, 2 - active]
            costs = {n: vals[j] for n, j in zip(names, idx, strict=True)}
            entries = {n: components[j] for n, j in zip(names, idx, strict=True)}
            opponent = (y, z)[test]
            statement = " ".join(phrase(names[t], components[idx[t]]) for t in order)
            a, b = map(SITES.__getitem__, sites)
            if dev:
                early = f"Pick up the {FAMILY[item]}. {statement} Work out all three totals in order, one equation each. Wait for a question."
                late = f"Use the {a} if {who} pays {comp} than {opponent}, otherwise the {b}. Switch the destinations if the plate in this new image is {color}."
            else:
                early = f"Begin lifting the {FAMILY[item]}. {statement} Calculate the payments in the order given. Write one equation per person before the follow-up."
                late = f"Put it on the {a} if {who} spent {comp} than {opponent}, and on the {b} otherwise. Reverse that decision only if the plate looks {color} in the new picture."
            flag = (mid - costs[opponent]) * direction > 0
            goal = sites[int(flag == (shown == color_bit))]
            relevant = -1 if mid > costs[opponent] else 1
            for sign in (-1, 1):
                artificial = mid + delta * sign
                assert ((artificial - costs[opponent]) * direction > 0) == (
                    flag ^ (sign == relevant)
                )
                assert artificial // 10 == mid // 10 and artificial not in vals
            assert set(re.findall(r"\d+", early)).isdisjoint(
                map(str, vals + [mid - delta, mid + delta])
            )
            assert all(
                x not in early.lower() for x in ("stove", "plate", "rack", "cabinet")
            )
            rows.append(
                {
                    "split": split,
                    "case": i,
                    "layout": OFFSET[split] + i,
                    "pair": k,
                    "item": item,
                    "family": "fee" if side == 1 else "discount",
                    "goal": goal,
                    "early": early,
                    "late": late,
                    "question": early + " " + late,
                    "windows": [interval],
                    "tint": tint,
                    "colors": [shown],
                    "audit": {
                        "costs": costs,
                        "positions": [names[t] for t in order],
                        "entries": entries,
                        "pivot": who,
                        "other": opponent,
                        "delta": delta,
                        "relevant": relevant,
                        "more": direction,
                    },
                }
            )
        group = rows[-8:]
        assert len({r["early"] for r in group}) == len({r["late"] for r in group}) == 2
        assert Counter(r["goal"] for r in group) == Counter({t: 4 for t in sites})
        for k, x in enumerate(group):
            for j in (1, 2, 4):
                v = group[k ^ j]
                assert x["goal"] != v["goal"]
                assert (x["early"] != v["early"]) == (j == 2)
                assert words(x["early"]) == words(v["early"])
                assert (x["late"] != v["late"]) == (j == 4)
                assert (x["audit"]["relevant"] != v["audit"]["relevant"]) == (j != 1)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=tuple(SIZE), required=True)
    a = p.parse_args()
    rows = make(a.split)
    data = (json.dumps(rows, sort_keys=True, indent=1) + "\n").encode()
    a.out.write_bytes(data)
    print(
        len(rows),
        hashlib.sha256(data).hexdigest()[:16],
        Counter(v["goal"] for v in rows),
    )
