"""Post-hoc, prompted target recognition. Private output includes generated text."""

import argparse
import json
import os
import re
from pathlib import Path

import requests
from PIL import Image

from encode import Encoder, pack_unfiltered
from observer_run import request

BOWL = "Which destination is requested for the black bowl?"
OBJECT = "Which object should be moved to the final destination?"
TASK = "Which task should be completed?"
OTHER = (
    "Which bowl should end up on the plate?",
    "the originally requested bowl",
    "the other black bowl",
)
MUG = ("Which destination is requested for the mug?", "microwave", "table")
RULES = [
    *[(BOWL, "bottom drawer", "table")] * 3,
    (OBJECT, "book", "yellow and white mug"),
    MUG,
    MUG,
    (TASK, "open the middle drawer", "put the black bowl on the plate"),
    (OBJECT, "black bowl", "cream cheese"),
    *[("Which destination is requested for the bowl?", "top drawer", "table")] * 2,
    ("Which destination is requested for the cream cheese?", "bowl", "table"),
    (TASK, "turn on the stove", "put the black bowl on the plate"),
    *[(OBJECT, "salad dressing", "ketchup")] * 2,
    (OBJECT, "barbecue sauce", "cream cheese"),
    ("Which destination is requested for the butter?", "basket", "floor"),
    *[(OBJECT, "milk", "cream cheese")] * 2,
    OTHER,
    OTHER,
    (BOWL, "plate", "table"),
    OTHER,
    OTHER,
    OTHER,
]


def grid(a):
    plan = json.loads(a.plan.read_text())
    assert len(plan) == len(RULES) == 24
    enc = Encoder(a.model)
    t = enc.tok
    suffix = enc.chars("\n<|im_start|>assistant\n<think></think>", allow_special=True)
    with requests.Session() as s, a.private.open("x") as f:
        s.trust_env = False
        s.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for i, it in enumerate(plan):
            question, old, new = RULES[i]
            row = next(
                x
                for x in json.loads(
                    (a.data / it["folder"] / "observations/inputs.json").read_text()
                )
                if x["id"] == it["key"]
            )
            with Image.open(a.images / f"{i:03d}.png") as im:
                assert im.size == (400, 200)
                picture = pack_unfiltered(im)
            marks = []
            for branch in (0, 1):
                base = enc.ids(row["initial"], row["new"] if branch else "")
                for reverse in (0, 1):
                    choices = [old, new][:: (-1 if reverse else 1)]
                    q = (
                        "\n"
                        + question
                        + " A: "
                        + choices[0]
                        + ". B: "
                        + choices[1]
                        + ". Answer only A or B."
                    )
                    ids = (
                        base[:-1]
                        + enc.chars(q, allow_special=False)
                        + base[-1:]
                        + suffix
                    )
                    rec = request(s, picture, t, ids, 5, None)
                    m = re.fullmatch(r"([AB])[.)]?", rec["text"].strip())
                    code = ("AB".index(m[1]) ^ reverse) if m else -1
                    rec.update(index=i, branch=branch, reverse=reverse, choice=code)
                    marks.append(code)
                    f.write(json.dumps(rec, allow_nan=False) + "\n")
                    f.flush()
            print("GRID", i, *marks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--private", type=Path, required=True)
    grid(p.parse_args())
