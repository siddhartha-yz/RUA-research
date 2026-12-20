"""Construct paired supervised decisions. The answer keys are never included in a query."""

import json
import numpy as np
from PIL import Image
from cases import get
from commands import object_id, WORDS

SLOTS = ("Phase", "Target", "X", "Y", "Action")
STAGE = (0, 10, 11, 12, 13)
HELD = (3, 7)


def query(agent):
    toks = agent.encode_labels(SLOTS)
    # Each fixed slot starts a new line immediately after the assistant prefix.
    suffix = [v for k in toks for v in (198, k)]
    assert (
        agent.enc.chars("".join("\n" + s for s in SLOTS), allow_special=False) == suffix
    )
    return dict(
        suffix=suffix,
        positions=(-9, -7, -5, -3, -1),
        extra=agent.encode_labels(list("01234567")),
    )


def locate_bins(px):
    if px is None:
        return -1, -1
    return int(np.clip(np.floor((px[0] - 26) / 12.5), 0, 7)), int(
        np.clip(np.floor((px[1] - 77) / 9.0), 0, 7)
    )


def labels(y, goal, px=None):
    stage = STAGE.index(y if y >= 10 else 0)
    return [stage, goal, *locate_bins(px), y]


def generator(folder, part, section="base"):
    rng = np.random.default_rng({"train": 87721, "dev": 19722, "test": 810434}[part])
    for i in range(10):
        if part != "test" and i in HELD:
            continue
        with np.load(folder / f"{part}{i:02d}.npz", allow_pickle=False) as z:
            sim, px, rgb = z["sim"], z["px"], z["rgb"]
        support = np.flatnonzero((sim[:, 8] - sim[:, 9]) > 0.073)
        rng.shuffle(support)
        # Allocate 128 scenes per training task, 12 for development, 24 for testing.
        n = {"train": 128, "dev": 12, "test": 24}[part]
        assert len(support) >= n
        for j, u in enumerate(support[:n]):
            possible = np.flatnonzero(np.isfinite(px[u, :, 0]))
            pairs = [
                (int(x), int(y))
                for x in possible
                for y in possible
                if x != y and abs(px[u, x, 0] - px[u, y, 0]) >= 20
            ]
            one, two = pairs[rng.integers(len(pairs))]
            before = int(rng.choice([k for k in possible if k not in (one, two)]))
            namea, nameb = WORDS[one], WORDS[two]
            line = f"Put the {WORDS[before]} into the basket."
            gap = (sim[u, 8] - sim[u, 9]) * 1000
            common = {
                "task": i,
                "scene": int(u),
                "held_task": i in HELD,
                "part": part,
                "first": before,
                "objects": [one, two],
                "id": f"{part}{i:02d}_{u:03d}",
            }
            if part == "train":
                families = [("spatial", "spatial", "direct", "omit")[j % 4]]
            elif part == "dev":
                families = ["spatial", "direct" if j % 2 == 0 else "omit"]
            else:
                families = ["spatial", "novel", "direct", "omit"]
            if section == "extra":
                families = [] if part != "train" else ["extra"]
            for fam in families:
                for k in (0, 1):
                    target = [one, two][k]
                    side = ("left", "right")[k]
                    word = WORDS[target]
                    if fam in ("spatial", "novel", "extra"):
                        ordered = sorted((one, two), key=lambda v: px[u, v, 0])
                        target = ordered[k]
                        if fam == "spatial":
                            text = f"Put it back. Of the {namea} and the {nameb}, put the one farther {side} in the external camera view in the basket."
                        elif fam == "novel":
                            text = f"Return it. Look at the {namea} and the {nameb} in the table view. Send whichever appears on the {side} of the other into the basket."
                        else:
                            text = f"Return it. Compare the {namea} and the {nameb} in the left picture. Pick the {side} member of that pair for the basket."
                    elif fam == "direct":
                        text = f"Return it. Get the {word} and put it in the basket."
                    elif fam == "omit":
                        other = WORDS[[two, one][k]]
                        text = f"Put it back. We need either the {namea} or the {nameb} for the basket. Leave the {other} on the table and take the other."
                    else:
                        raise ValueError(fam)
                    info = dict(
                        common,
                        family=fam,
                        j=k,
                        labels=labels(target, target, px[u, target]),
                    )
                    query_args = dict(
                        initial=line, latest=text, gap=gap, last="open", record=[]
                    )
                    yield info, query_args, rgb[u]


def original(root, train):
    families = [
        "spoken",
        "negative",
        "ordinal",
        "spatial",
        "switch",
        "stop",
        "beside",
        "keep",
        "progress",
    ]
    for u in get(root, train, families):
        px = None
        y = u["y"]
        if u["source"] == "reach":
            f = u["frame"].parent / "view.json"
            lab = [
                object_id(n)
                for n in next(
                    s
                    for s in json.loads((root / "cue_order.json").read_text())
                    if s["tag"] == u["tag"]
                )["names"]
            ]
            px = json.loads(f.read_text())[u["side"]]["xy"][lab.index(y)]
        info = {
            k: v
            for k, v in u.items()
            if k
            in (
                "source",
                "tag",
                "side",
                "idx",
                "branch",
                "family",
                "goal",
                "y",
                "separation",
            )
        }
        info["labels"] = labels(y, u["goal"], px)
        args = dict(
            initial=u["initial"],
            latest=u["request"],
            gap=u["grip"][0],
            last=u["grip"][1],
            record=[],
        )
        yield info, args, np.asarray(Image.open(u["frame"]).convert("RGB"))


def synthetic_finish(folder):
    # Reuse only the camera and proprioception from closed training runs after
    # a successful grasp. The user requests are constructed as training text.
    for f in sorted(folder.glob("*.npz")):
        with np.load(f, allow_pickle=False) as x:
            image = x["rgb"]
            gap = float(x["gap"])
            index = int(x["object"])
        for op, dest in [(11, "in the basket"), (13, "beside the basket")]:
            info = dict(
                family="finish", labels=labels(op, index), source="train_finish"
            )
            args = dict(
                initial="Put the original item into the basket.",
                latest=f"Put it back. Put the {WORDS[index]} {dest}.",
                gap=gap,
                last="close",
                record=[10, index],
            )
            yield info, args, image


def all_rows(a):
    if a.part == "prior":
        yield from original(a.root, False)
    elif a.part == "extra":
        yield from generator(a.data, "train", "extra")
    else:
        if a.part == "train":
            yield from original(a.root, True)
            if a.finish is not None:
                yield from synthetic_finish(a.finish)
        yield from generator(a.data, a.part)
