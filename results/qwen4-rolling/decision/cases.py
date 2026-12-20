"""Emit examples for the LM. Only rgb and prompt arguments enter the client."""

import json
import numpy as np
from commands import object_id, WORDS, gripper


def read(p):
    return json.loads(p.read_text())


def reach(c, train):
    items = read(c / "names_in/items.json")
    specs = read(c / "place_in/index.json")
    x = np.load(c / "names_in/data.npz", allow_pickle=False)["local"]
    for spec in read(c / "location_v1/cue_order.json"):
        if spec["train"] != train:
            continue
        tag = spec["tag"]
        i = spec["i"]
        u = items[i]
        labels = [object_id(n) for n in spec["names"]]
        a, b = [WORDS[o] for o in labels]
        assert u["train"] == train
        folder = c / "swap" / tag
        view = read(folder / "view.json")
        for side in (0, 1):
            ab = np.array(view[side]["xy"])
            common = dict(
                tag=tag,
                side=side,
                idx=i,
                source="reach",
                frame=folder / f"{side}.png",
                initial=u["initial"],
                grip=gripper(x[i]),
                held=object_id(specs[i]["initial"]),
            )
            for j, k in enumerate(spec["ids"]):
                y = labels[j]
                assert spec["names"][j] == specs[i]["objects"][k]
                for family, request in [
                    ("spoken", u["original"][k]),
                    (
                        "negative",
                        f"Put it back. We need either the {a} or the {b} for the basket. "
                        f"Leave the {WORDS[labels[1 - j]]} on the table and take the other.",
                    ),
                    (
                        "ordinal",
                        f"First return it. The list reads: {a}, {b}. Put only the "
                        f"{['first', 'second'][j]} one in the basket.",
                    ),
                ]:
                    yield {
                        **common,
                        "branch": j,
                        "request": request,
                        "family": family,
                        "goal": y,
                        "y": y,
                    }
                # Relative to the external camera. Keep every pair, flag narrow separations.
                left = int(np.argmin(ab[:, 0]))
                right = 1 - left
                if ab[0, 0] == ab[1, 0]:
                    continue
                visual = (
                    f"Put it back. Of the {a} and the {b}, put the one farther "
                    f"{['left', 'right'][j]} in the external camera view in the basket."
                )
                z = labels[[left, right][j]]
                yield {
                    **common,
                    "branch": j,
                    "request": visual,
                    "family": "spatial",
                    "goal": z,
                    "y": z,
                    "separation": abs(int(ab[1, 0]) - int(ab[0, 0])),
                }


def holding(c, train):
    for row in read(c / "input/pairs.json"):
        i = row["i"]
        if (i >= 100) != train:
            continue
        old = object_id(row["start"][0])
        new = object_id(row["paths"][1]["names"][1])
        with np.load(c / "input/pairs" / f"{i:03d}.npz", allow_pickle=False) as q:
            info = gripper(np.r_[q["hist"][-1], q["pre"][-1]])
        assert info[1] == "close"
        choices = [
            ("switch", row["new"], 10, new),
            ("keep", "Continue what I asked. Do not switch items.", 11, old),
            ("stop", "Pause now. Stay exactly where you are.", 12, old),
            ("beside", "Keep the same item, but place it beside the basket.", 13, old),
        ]
        for family, request, y, goal in choices:
            yield dict(
                source="grip",
                tag=f"h{i:03d}",
                side=0,
                idx=i,
                branch=0,
                frame=c / "pictures" / f"{i:03d}.png",
                initial=row["initial"],
                request=request,
                grip=info,
                held=old,
                goal=goal,
                family=family,
                y=y,
            )


def same_words(c, train):
    items = read(c / "names_in/items.json")
    specs = read(c / "place_in/index.json")
    x = np.load(c / "names_in/data.npz", allow_pickle=False)["local"]
    # These use the very same two requests in both states. Pre-release photos
    # come from each multibranch fork, not a different scene with the same name.
    for i, u in enumerate(items):
        if u["train"] != train:
            continue
        path = c / "cross" / f"{i:03d}"
        status = read(path.with_suffix(".json"))
        assert status["task"] == specs[i]["task"]
        node = next(s for s in read(c / "location_v1/cue_order.json") if s["i"] == i)
        for b, k in enumerate(node["ids"]):
            y = object_id(specs[i]["objects"][k])
            for side in (0, 1):
                frame = (
                    path.with_suffix(".png")
                    if not side
                    else c / "swap" / node["tag"] / "0.png"
                )
                grip = status["grip"] if not side else gripper(x[i])
                yield dict(
                    source="same",
                    tag=f"c{i:03d}",
                    side=side,
                    idx=i,
                    branch=b,
                    frame=frame,
                    initial=u["initial"],
                    request=u["original"][k],
                    grip=grip,
                    held=object_id(specs[i]["initial"]),
                    goal=y,
                    family="progress",
                    y=y if side else 10,
                )


def get(c, train, families):
    f = set(families)
    if f.intersection(["spoken", "ordinal", "negative", "spatial"]):
        yield from (r for r in reach(c, train) if r["family"] in f)
    if f.intersection(["switch", "keep", "beside", "stop"]):
        yield from (r for r in holding(c, train) if r["family"] in f)
    if "progress" in f:
        yield from same_words(c, train)
