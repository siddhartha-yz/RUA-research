"""Matched order problems. The evaluator owns solutions, never passes them to policies.

In a 'quote' the pickup is unequivocal. In a 'dispatch' both pickup and destination
can depend on the arithmetic. Each pair shares EVERY word, number and row order.
Only the association of surcharges or credits with rows changes.
"""

import argparse
import json
import random
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median

from orders import FAMILY, SITES


def schedule(style, rng):
    same = [(0, 1)] * 4 + [(1, 2)] * 5 + [(2, 0)] * 5 + [(3, 4)] * 6
    mixed = [(x, y) for x in range(3) for y in (3, 4) for _ in range(3)] + [
        (0, 3),
        (1, 4),
    ]
    pairs = same if style == "quote" else mixed
    rng.shuffle(pairs)
    return pairs


def label(y):
    return f"{FAMILY[int(y >= 3)]} to {SITES[y]}"


def problem(style, keys, rng, dev):
    pool = [0, 1, 2] if keys[0] < 3 else [3, 4, -1]
    if style == "dispatch":
        pool = list(keys) + [rng.choice([k for k in range(5) if k not in keys])]
    rng.shuffle(pool)
    titles = (
        [SITES[y] if y >= 0 else "side table" for y in pool]
        if style == "quote"
        else [label(y) for y in pool]
    )
    a = rng.randrange(2)
    b = rng.randrange(2)
    if dev:
        header = "Each row lists points earned, points spent and a bonus. Pick the middle final score."
    elif style == "quote":
        header = "Each shop quotes a price, discount and delivery fee in dollars. Choose the middle total after subtracting the discount and adding the fee."
    else:
        header = "Choose one delivery. Each line lists minutes of work, minutes saved and minutes of travel. Choose the middle duration after subtracting time saved and adding travel."
    if style == "quote":
        header = f"Carry the {FAMILY[int(keys[0] >= 3)]}. " + header
    else:
        header += " Move only its item to its destination."
    # The fixed third station for wine also participates in the calculation.
    for _ in range(3000):
        x = rng.sample(range(17, 57), 3)
        y = rng.sample(range(3, 16), 3)
        z = rng.sample(range(3, 17), 3)
        fixed = tuple(z if a == 0 else y)
        candidates = []
        for p in permutations(y if a == 0 else z):
            sub, plus = (p, fixed) if a == 0 else (fixed, p)
            cost = [m - n + k for m, n, k in zip(x, sub, plus, strict=True)]
            if len(set(cost)) != 3:
                continue
            j = cost.index(median(cost))
            assert sum(v < cost[j] for v in cost) == sum(v > cost[j] for v in cost) == 1
            lines = []
            for t, i, n, k in zip(titles, x, sub, plus, strict=True):
                if b:
                    lines.append(f"{t}: {i}, {n}, {k}.")
                else:
                    lines.append(f"{t} ({i}, {n}, {k}).")
            candidates.append((pool[j], header + " " + " ".join(lines), cost, p))
        options = [[r for r in candidates if r[0] == v] for v in keys]
        allowed = [
            (u, v)
            for u in options[0]
            for v in options[1]
            if sum(i != j for i, j in zip(u[3], v[3], strict=True)) == 2
        ]
        if not allowed:
            continue
        pair = rng.choice(allowed)
        assert Counter(pair[0][1].split()) == Counter(pair[1][1].split())
        return pair, pool
    raise RuntimeError("unsatisfiable pair")


def make(split):
    dev = split == "dev"
    assert dev or split == "test"
    rng = random.Random(21870633 if dev else 13665629)
    out = []
    for k, style in enumerate(("quote", "dispatch")):
        for j, pair in enumerate(schedule(style, rng)):
            keys = list(pair)
            rng.shuffle(keys)
            rows, order = problem(style, keys, rng, dev)
            for arm, (y, text, values, _) in enumerate(rows):
                assert y == keys[arm] and order[values.index(sorted(values)[1])] == y
                out.append(
                    {
                        "split": split,
                        "family": style,
                        "case": j,
                        "pair": arm,
                        "question": text,
                        "object": int(y >= 3),
                        "goal": y,
                        "layout": j + 20 * k + (10000 if dev else 10),
                        "world": "reset" if dev else "libero1",
                        "totals": values,
                        "rows": order,
                    }
                )
    assert len({r["question"] for r in out}) == len(out) == 80
    assert [sum(r["goal"] == i for r in out) for i in range(5)] == [16] * 5
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("test", "dev"))
    p.add_argument("dest", type=Path)
    p.add_argument("--count", type=int, default=20)
    a = p.parse_args()
    assert 1 <= a.count <= 20
    rows = [r for r in make(a.split) if r["case"] < a.count]
    print(len(rows), Counter(r["goal"] for r in rows))
    a.dest.write_text(json.dumps(rows, indent=2) + "\n")
