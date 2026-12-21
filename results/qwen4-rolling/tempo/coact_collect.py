"""Two-camera training records. Future visual alternatives share one identical past.

Collect both branches of a task. Never write reasoning tokens. An opened
trajectory saved here has no assigned token time for its physical actions.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from contest_client import START, addition, bundle
from ground import Natural, monitor
from orders import FAMILY, SITES, certify


def digest(data):
    return hashlib.sha256(data).hexdigest()[:16]


def relation(rng, dev):
    if dev:
        names = rng.sample(["Amir", "Lena", "Sean", "Jack", "Paula", "Kim"], 3)
        n = rng.choice(names)
        for _ in range(200):
            a, b, c = rng.sample(range(2, 11), 3)
            d, e, f = rng.sample(range(3, 18), 3)
            h = rng.randint(1, 14)
            j, k = sorted(rng.sample(range(1, 18), 2))
            choices = {}
            swap = rng.sample([z for z in names if z != n], 2)
            for m in (0, 1):
                s = {n: a * d + h, swap[m]: b * e + j, swap[1 - m]: c * f + k}
                if len(set(s.values())) < 3:
                    continue
                total = sorted(s.values())[1]
                text = (
                    f"{n} travels for {a} days at {d} miles a day plus {h} miles. "
                    f"{swap[m]} covers {b} days at {e} miles a day plus {j} miles. "
                    f"{swap[1 - m]} travels {c} days at {f} miles a day plus {k} miles."
                )
                choices[s[swap[0]] == total] = text
            if len(choices) == 2:
                return choices, f"{swap[0]} has the median total distance"
        raise AssertionError()
    names = rng.sample(["Ada", "Lin", "Pat", "Mark", "Finn", "Ivy"], 4)
    colors = rng.sample(["gold", "green", "silver", "black"], 4)
    inventory = rng.sample(range(4), 4)
    changes = [rng.sample(range(4), 2) for _ in range(rng.randint(2, 4))]
    swap = [rng.sample(range(4), 2) for _ in range(2)]
    shown = changes + swap
    who = rng.choice(range(4))
    order = certify(inventory, shown, who)
    alt = inventory.copy()
    x, y = alt.index(order), alt.index(rng.choice([i for i in range(4) if i != order]))
    alt[x], alt[y] = alt[y], alt[x]
    facts = {}
    for inv in (inventory, alt):
        lines = [f"{names[j]} has the {colors[v]} card." for j, v in enumerate(inv)]
        for a, b in shown:
            lines.append(f"{names[a]} and {names[b]} exchange cards.")
        facts[certify(inv, shown, who) == order] = " ".join(lines)
    assert len(facts) == 2
    return facts, f"{names[who]} ends up with the {colors[order]} card"


def material(i):
    dev = i >= 120
    rng = random.Random(294053 + 813 * i)
    facts, query = relation(rng, dev)
    late = bool((i // 2) % 2)
    version = rng.choice((0, 1))
    ordinary = rng.choice((0, 1))
    first = rng.choice((0, 1))
    opposite = 1 - first
    tint = rng.choice((0, 1))
    plate = f"the plate in the next picture is {['red', 'blue'][tint]}"
    pickup, delivery = (plate, query) if late else (query, plate)
    body = (
        f" Pick up the {FAMILY[first]} if {pickup}, and pick up the {FAMILY[opposite]} otherwise. "
        f"If {delivery}, choose the cabinet top. If not, use the {SITES[ordinary]} for the bowl or the wine rack for the wine bottle."
    )
    if version:
        body = (
            f" Your selection is the {FAMILY[opposite]} unless {pickup}, in which case it is the {FAMILY[first]}. "
            f"Delivery goes to the cabinet top if {delivery}. In every other case bring the bowl to the {SITES[ordinary]} or the wine bottle to the wine rack."
        )
    for good in range(2):
        q = facts[bool(good)] + body
        cap = rng.randrange(80, 256, 8)
        labels = []
        for j in range(2):
            p, d = (j == tint, good) if late else (good, j == tint)
            item = first if p else opposite
            goal = (4 if item else 2) if d else (3 if item else ordinary)
            labels.append(goal)
        assert labels[0] != labels[1] and late == ((labels[0] >= 3) != (labels[1] >= 3))
        yield q, cap, labels


def generate(c, ids, frame, cap):
    rows = []
    end = -1
    seq = []
    for _, seq, h in c.stream(ids, frame, cap, cache_salt=digest(np.random.bytes(32))):
        rows.append(h.astype("f2"))
        if seq[-1] == c.stop and end == -1:
            end = len(seq)
    assert len(seq) == len(rows) > 0
    return seq, np.stack(rows), end


def trial(model, i, views, out, limit):
    dev = i >= 120
    split = "extra_dev" if dev else "extra_train"
    with np.load(views / f"{i:04d}.npz") as z:
        rgb = z["images"]
        reset = str(z["reset"])
    for good, (text, cap, labels) in enumerate(material(i)):
        head = out / split
        head.mkdir(parents=True, exist_ok=True)
        stems = [head / f"{i:04d}-{good}-{color}" for color in range(2)]
        if all(path.with_suffix(".json").exists() for path in stems):
            continue
        ids = model.tokenize(text + START, "high")
        seq, prefix, cut = generate(model, ids, rgb[0], cap)
        # Match live fallback when the LM finished before the update.
        n0 = cut - 1 if cut > 0 else len(seq)
        p = prefix[:n0]
        continuation = (
            bundle(model, text, "high") if cut > 0 else ids + seq + addition(model)
        )
        for j, (path, goal) in enumerate(zip(stems, labels, strict=True)):
            more, h, end = generate(model, continuation, [rgb[0], rgb[j + 1]], limit)
            states = np.concatenate([p, h])
            question = digest(text.encode())
            pos = n0 + end if end >= 0 else -1
            row = {
                "family": "distance" if dev else "exchange",
                "case": i,
                "pair": 2 * good + j,
                "goal": goal,
                "object": int(goal >= 3),
                "site": goal if goal < 4 else 2,
                "split": split,
                "effort": "high",
                "style": "verify",
                "question": question,
                "reset": reset,
                "future": j,
                "img": digest(rgb[j + 1].tobytes()),
                "past": digest(p.tobytes()),
                "prefix": n0,
                "cap": cap,
                "n": len(states),
                "ready": end > 0 and end < len(more),
                "think_end": pos,
                "stop": pos,
                "late": bool(i // 2 % 2),
                "fallback": cut >= 0,
                "monitor": monitor(
                    " ".join(
                        model.encoder.tok.decode(
                            more[end:], skip_special_tokens=True
                        ).split()[:4]
                    )
                )
                if end >= 0
                else -1,
            }
            np.savez_compressed(path.with_suffix(".part.npz"), h=states)
            path.with_suffix(".part.npz").replace(path.with_suffix(".npz"))
            path.with_suffix(".part.json").write_text(
                json.dumps(row, sort_keys=True, allow_nan=False)
            )
            path.with_suffix(".part.json").replace(path.with_suffix(".json"))
            print(i, good, j, n0, end, row["monitor"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--views", type=Path, default=Path("coactViews"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=144)
    p.add_argument("--limit", type=int, default=704)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        for i in range(144):
            assert len(list(material(i))) == 2
    else:
        c = Natural("verify")
        for i in range(a.start, a.start + a.count):
            assert 0 <= i < 144
            trial(c, i, a.views, a.out, a.limit)
