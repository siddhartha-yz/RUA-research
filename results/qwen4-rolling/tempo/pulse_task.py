"""Ephemeral visual evidence in an actual LIBERO rollout. Never imported by the model client."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from beacon import Signal
from orders import FAMILY, SITES
from scene import Table

# The first four conditions require seeing BOTH intermediate frames.
# The fifth has no changed pixels from the display at any point.
LIGHTS = ((0, 0), (0, 1), (1, 0), (1, 1), (None, None))
NAMES = {
    "dev": ("Liza", "Ellen", "Abel", "Tess", "Mac", "Hugo"),
    "test": (
        "Joe",
        "Sasha",
        "Penny",
        "Vince",
        "Karl",
        "Bruce",
        "Clara",
        "Alice",
        "Drew",
        "Tina",
        "Julian",
        "Eva",
    ),
}


def light(windows, colors, tick):
    live = [
        color
        for (lo, hi), color in zip(windows, colors, strict=True)
        if lo <= tick < hi
    ]
    assert len(live) <= 1
    return live[0] if live else None


class Display(Signal):
    def configure(self, windows, colors, tint):
        self.windows = windows
        self.colors = colors
        self.tint = tint
        self.set_light(None)

    def step(self, action):
        now = light(self.windows, self.colors, self.n + 1)
        self.set_light(None if now is None else (self.tint, now))
        return Table.step(self, action)


def swaps(bundle, names, who, high, question):
    # Keep the question and vocabulary counts intact. Exchange two people's
    # whole purchase records. The named person's most-expensive status reverses.
    paid = [a * b - c for a, b, c in bundle]
    richest = paid.index(max(paid))
    assert (richest == who) == bool(high)
    other = (who + 1) % 3 if high else richest
    revised = list(bundle)
    revised[other], revised[who] = revised[who], revised[other]
    values = [a * b - c for a, b, c in revised]
    assert (values[who] == max(values)) != bool(high)

    def tickets(rows):
        return " ".join(
            f"{person} buys {num} tickets at {cost} each and gets a one-time rebate of {disc}."
            for person, (num, cost, disc) in zip(names, rows, strict=True)
        )

    alternate = question.replace(tickets(bundle), tickets(revised))
    assert alternate != question
    assert Counter(re.findall(r"\w+|[^\w\s]", question)) == Counter(
        re.findall(r"\w+|[^\w\s]", alternate)
    )
    return alternate


def tasks(split):
    assert split in ("dev", "test")
    rng = random.Random(4001192 if split == "dev" else 9877215)
    start = 30500 if split == "dev" else 30800
    n = 12 if split == "dev" else 24
    ids = list(range(n))
    rng.shuffle(ids)
    pairs = ((0, 1), (0, 2), (1, 2))
    results = []
    for j, i in enumerate(ids):
        kind = i % 2
        item = FAMILY[kind]
        names = rng.sample(NAMES[split], 3)
        while True:
            bundle = list(
                zip(
                    rng.sample(range(3, 10), 3),
                    rng.sample(range(9, 24), 3),
                    rng.sample(range(3, 19), 3),
                    strict=True,
                )
            )
            paid = [a * b - c for a, b, c in bundle]
            if min(paid) > 0 and len(set(paid)) == 3:
                break
        # Comparison is a hidden binary fact, balanced separately per object.
        high = i // 2 % 2
        who = (
            paid.index(max(paid))
            if high
            else rng.choice([k for k, v in enumerate(paid) if v != max(paid)])
        )
        assert high == all(paid[who] > v for k, v in enumerate(paid) if k != who)
        left, right = pairs[(i // 2) % 3] if not kind else (3, 4)
        if rng.getrandbits(1):
            left, right = right, left
        lines = " ".join(
            f"{person} buys {num} tickets at {cost} each and gets a one-time rebate of {disc}."
            for person, (num, cost, disc) in zip(names, bundle, strict=True)
        )
        condition = f"{names[who]} pays the most"
        question = (
            f"Pick up the {item}. {lines} Watch the white plate for two seconds. "
            "It may flash red or blue. Ignore the other objects' colors. "
            f"If {condition}, use the {SITES[left]}; otherwise use the {SITES[right]}. "
            "Swap those destinations if the plate shows BOTH red and blue at any times."
        )
        if split == "test":
            question = (
                f"Take the {item}. {lines} Look at the plate over the first two seconds. "
                f"Choose the {SITES[left]} if {condition} and the {SITES[right]} otherwise. "
                "Reverse this choice only if the white plate flashes both blue and red in either order. "
                "Ignore colors elsewhere."
            )
        windows = [
            [rng.randint(4, 8), rng.randint(13, 18)],
            [rng.randint(23, 28), rng.randint(33, 38)],
        ]
        tint = 0 if split == "dev" else rng.choice([1, 2])
        goals = []
        for pair, col in enumerate(LIGHTS):
            history = [light(windows, col, k) for k in (0, 10, 20, 30, 40)]
            assert history == [None, col[0], None, col[1], None]
            reverse = set(history) >= {0, 1}
            y = left if bool(high) != reverse else right
            check = [right, left] if paid[who] == max(paid) else [left, right]
            assert check[int(not reverse)] == y
            goals.append(y)
            results.append(
                {
                    "question": question,
                    "goal": y,
                    "item": kind,
                    "layout": start + j,
                    "case": j,
                    "split": split,
                    "family": "till",
                    "pair": pair,
                    "windows": windows,
                    "colors": list(col),
                    "tint": tint,
                }
            )
        assert goals[0] == goals[3] == goals[4] and goals[1] == goals[2] != goals[0]
        if split == "test":
            alt = swaps(bundle, names, who, high, question)
            for base in results[-5:]:
                results.append(
                    {
                        **base,
                        "pair": base["pair"] + 5,
                        "question": alt,
                        "goal": left + right - base["goal"],
                    }
                )
    assert len({q["question"] for q in results}) == n * (2 if split == "test" else 1)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    a = p.parse_args()
    members = tasks(a.split)
    a.out.write_text(json.dumps(members, indent=2) + "\n")
    print(
        len(members),
        Counter(z["goal"] for z in members),
        hashlib.sha256(a.out.read_bytes()).hexdigest()[:16],
    )
