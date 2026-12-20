"""Two worlds differ only in an optical property which changes after the first action.

The evaluator controls the scene surface. Neither policy receives a color,
object ID, clock of the upcoming flash, target, or task success information.
"""

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
from orders import FAMILY, SITES, certify
from scene import PLATE, Table

PALETTE = (
    ((0.96, 0.016, 0.022, 1), (0.012, 0.056, 0.95, 1)),
    ((0.78, 0.023, 0.060, 1), (0.048, 0.095, 0.81, 1)),
    ((1.0, 0.075, 0.012, 1), (0.008, 0.17, 1.0, 1)),
)
NAMES = {
    "dev": ["Maya", "Sean", "Ali", "Emma", "Hugo", "Lena"],
    "test": ["Ari", "Mona", "Luis", "Ruby", "Ian", "Mara"],
    "new": ["Tina", "Evan", "Lea", "Omar", "Paul", "Elin"],
}
SEED = {"dev": 637129, "test": 1968293, "new": 772239}
OFFSET = {"dev": 7330, "test": 7570, "new": 7930}


class Signal(Table):
    def __init__(self, render=True):
        super().__init__(render)
        m = self.sim.model
        selected = np.flatnonzero((self.geoms == PLATE + "_main") & (m.geom_group == 1))
        assert len(selected) == 1
        j = self.visual = int(selected[0])
        assert m.geom_contype[j] == 0 and m.geom_conaffinity[j] == 0
        self.original_color = m.geom_rgba[j].copy()
        self.original_mat = int(m.geom_matid[j])
        assert self.original_mat >= 0
        self.set_light(None)

    def set_light(self, light):
        m = self.sim.model
        if light is None:
            m.geom_matid[self.visual] = self.original_mat
            m.geom_rgba[self.visual] = self.original_color
        else:
            m.geom_matid[self.visual] = -1
            m.geom_rgba[self.visual] = PALETTE[light[0]][light[1]]

    def schedule(self, when, which, palette):
        self.when = int(when)
        self.spec = (int(palette), int(which))
        assert self.when >= 1 and which in (0, 1)
        self.set_light(None)

    def reset(self, initial):
        self.set_light(None)
        return super().reset(initial)

    def step(self, action):
        if self.n + 1 == self.when:
            self.set_light(self.spec)
        return super().step(action)


def swaps(rng, family, targets):
    colors = (0, 1, 2) if max(targets) < 3 else (3, 4, -1)
    for _ in range(1000):
        initial = rng.sample(colors, k=3)
        changes = [rng.sample((0, 1, 2), 2) for _ in range(rng.randint(3, 4))]
        if family == "pass":
            changes[rng.randrange(len(changes))] = rng.sample((0, 1, 2), 3)
        if any(set(a) == set(b) for a, b in itertools.pairwise(changes)):
            continue
        far = [certify(initial, changes, i) for i in range(3)]
        selectors = [far.index(c) for c in targets]
        if (
            initial == far
            or sum(initial[i] == y for i, y in zip(selectors, targets, strict=True)) > 0
        ):
            continue
        # Both colors require at least one real reassignment.
        return initial, changes, selectors
    raise ValueError("no order")


def request(names, object_id, start, updates, selectors, style):
    noun = FAMILY[object_id]
    out = [f"Move the {noun}.", "Three shipping tickets start with these owners."]
    out.extend(
        f"{who} has the {SITES[pos] if pos >= 0 else 'spare station'}."
        for who, pos in zip(names, start, strict=True)
    )
    out.append("Process in order.")
    for step in updates:
        v = [names[i] for i in step]
        if len(v) == 2:
            out.append(f"{v[0]} and {v[1]} trade tickets.")
        else:
            out.append(
                f"At once, {v[0]} hands a ticket to {v[1]}, {v[1]} to {v[2]}, {v[2]} to {v[0]}."
            )
    red, blue = [names[i] for i in selectors]
    out.append(f"Work out the final tickets for {red} and {blue}.")
    if style == "plain":
        out.append(
            f"The round dinner plate lights up red or blue. Red selects {red}. Blue selects {blue}. Ship to the selected person's final destination. Use the latest plate color."
        )
    elif style == "compact":
        out.append(
            f"Use {red}'s final destination if the dinner plate is red and {blue}'s if blue. Read the color in the latest view."
        )
    else:
        raise ValueError(style)
    return " ".join(out)


def orders(split, group, n, style="plain"):
    assert split in SEED and group in ("trade", "pass") and n % 5 == 0 and n <= 50
    rng = random.Random(SEED[split] + 7919 * int(group == "pass"))
    rows = []
    for b in range(n // 5):
        placements = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 3)]
        rng.shuffle(placements)
        rotate = (b % 2) == 1
        for targets in placements:
            i = len(rows) // 2
            targets = list(targets)[::-1] if rotate else list(targets)
            obj = int(max(targets) >= 3)
            init, ops, sel = swaps(rng, group, targets)
            who = rng.sample(NAMES[split], 3)
            prompt = request(who, obj, init, ops, sel, style)
            when = [15, 23, 31, 39][(i + int(group == "pass")) % 4]
            palette = 0 if split == "dev" else (1 + i % 2)
            layout = OFFSET[split] + (100 if group == "pass" else 0) + i
            for color in (0, 1):
                # Independent ticket tracking with a person-to-person update for each original ticket.
                owners = [0, 1, 2]
                for op in ops:
                    change = dict(zip(op, op[1:] + op[:1], strict=True))
                    owners = [change.get(j, j) for j in owners]
                goal = init[owners.index(sel[color])]
                assert goal == targets[color] and obj == int(goal >= 3)
                rows.append(
                    {
                        "family": group,
                        "split": split,
                        "case": i,
                        "object": obj,
                        "goal": goal,
                        "pair": color,
                        "question": prompt,
                        "when": when,
                        "palette": palette,
                        "layout": layout,
                    }
                )
    assert len({q["question"] for q in rows}) == n
    for color in (0, 1):
        assert (
            np.bincount(
                [q["goal"] for q in rows if q["pair"] == color], minlength=5
            ).tolist()
            == [n // 5] * 5
        )
    return rows


def sample(a):
    from demos import pixels
    from PIL import Image

    t = Signal()
    try:
        a.dest.mkdir(exist_ok=True)
        folder = a.dest
        rng = np.random.default_rng(971141)
        rows = orders("dev", "pass", 5)
        for task in range(5):
            spec = rows[2 * task]
            index = spec["layout"]
            initial = t.train_start(index)
            img = []
            states = []
            stream = []
            wrist = []
            steps = rng.normal(0, 0.005, (26, 7))
            steps[:, 6] = -1
            for arm in range(2):
                t.schedule(20, arm, task % 3)
                obs = t.reset(initial)
                poses = [t.snapshot()]
                views = [pixels(obs)]
                for action in steps:
                    obs, _ = t.step(action)
                    poses.append(t.snapshot())
                    views.append(pixels(obs))
                states.append(poses)
                stream.append(views)
                img.append(np.concatenate(views[20], axis=1))
                wrist.append(np.concatenate(views[19], axis=1))
            np.testing.assert_array_equal(*states)
            np.testing.assert_array_equal(*[x[:20] for x in stream])
            diff = (
                np.abs(np.int16(stream[0][20]) - np.int16(stream[1][20])).max(-1) > 15
            )
            assert diff[0].sum() > 45
            print(
                task,
                diff.sum((1, 2)),
                spec["question"] if task == 0 else "",
                flush=True,
            )
            strip = np.concatenate([wrist[0], *img], axis=1)
            Image.fromarray(strip).save(folder / f"switch-{task}.png")
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    a.dest.mkdir(exist_ok=True)
    for split in SEED:
        for family in ("trade", "pass"):
            tasks = orders(split, family, 20)
            print(split, family, len(tasks))
            (a.dest / f"{split}-{family}.json").write_text(
                json.dumps(tasks, indent=2) + "\n"
            )
    if a.render:
        sample(a)
