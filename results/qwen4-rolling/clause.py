"""One post-hoc slice of the grid. Never provide a question or answers to the controller."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

CASES = (8, 9, 20)
EDITS = ("instead", "full", "full_instead", "alone")
BOTH = ("keep", "now", *EDITS)
PLAN_SHA = "598ce79561cd77fc239ed11b9a7261fe06eba6da13bf321d02734923347a71aa"


def subset(plan, data):
    assert hashlib.sha256(plan.read_bytes()).hexdigest() == PLAN_SHA
    mp = json.loads(plan.read_text())
    rows = {}
    for i, it in enumerate(mp):
        row = next(
            x
            for x in json.loads(
                (data / it["folder"] / "observations/inputs.json").read_text()
            )
            if x["id"] == it["key"]
        )
        rows[i] = row
    assert tuple(i for i, r in rows.items() if r["new"] == rows[9]["new"]) == CASES
    assert rows[8]["initial"].lower()[:-1] == rows[9]["initial"].lower()[:-1]
    assert rows[8]["initial"][1:-1] == rows[9]["initial"][1:-1]
    assert "table" in rows[8]["new"] and rows[8]["new"].endswith(".")
    return {i: rows[i] for i in CASES}


def variants(row):
    first, frag = row["initial"], row["new"]
    fixed = "Put the bowl on a clear patch of the table."
    return {
        "keep": (first, ""),
        "now": (first, frag),
        "instead": (first, frag[:-1] + " instead."),
        "full": (first, fixed),
        "full_instead": (first, fixed[:-1] + " instead."),
        "alone": (fixed, ""),
    }


def run(a):
    import requests
    from PIL import Image

    from encode import Encoder, pack_unfiltered
    from observer_grid import RULES
    from observer_run import request

    rows = subset(a.plan, a.data)
    enc = Encoder(a.model)

    def text(x):
        return enc.chars(x, allow_special=False)

    suffix = enc.chars("\n<|im_start|>assistant\n<think></think>", allow_special=True)
    with requests.Session() as session, a.private.open("x") as log:
        session.trust_env = False
        session.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for i in CASES:
            with Image.open(a.images / f"{i:03d}.png") as im:
                assert im.size == (400, 200)
                picture = pack_unfiltered(im)
            q, old, new = RULES[i]
            assert new == "table" and old in ("top drawer", "plate")
            last = "According to the latest instruction, where should the bowl go?"
            cond = variants(rows[i])
            if i in (8, 9):
                cond["other_initial"] = variants(rows[17 - i])["now"]
            token = [text(" " + w) for w in ("table", old.split()[-1])]
            assert [len(x) for x in token] == [1, 1]
            for name, (first, second) in cond.items():
                base = enc.ids(first, second)
                rec = {"index": i, "name": name, "positions": len(base) + 71}
                for label, stem in (("grid", q), ("latest", last)):
                    choices = []
                    for rev in (0, 1):
                        opts = [old, new][:: 1 - 2 * rev]
                        question = (
                            f"\n{stem} A: {opts[0]}. B: {opts[1]}. Answer only A or B."
                        )
                        ids = base[:-1] + text(question) + base[-1:] + suffix
                        r = request(session, picture, enc.tok, ids, 5, None)
                        m = re.fullmatch(r"([AB])[.)]?", r["text"].strip())
                        choices.append(("AB".index(m[1]) ^ rev) if m else -1)
                    rec[label] = choices
                scored = request(
                    session,
                    picture,
                    enc.tok,
                    base + suffix + text("Destination:"),
                    1,
                    [x[0] for x in token],
                    score_key="delta",
                )
                rec["table_minus_old_noun"] = scored["delta"]
                log.write(json.dumps(rec, allow_nan=False) + "\n")
                log.flush()
                print(
                    "CLAUSE",
                    i,
                    name,
                    rec["grid"],
                    rec["latest"],
                    rec["table_minus_old_noun"],
                    flush=True,
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--images", type=Path, default=Path("observe_frames"))
    p.add_argument("--private", type=Path, required=True)
    run(p.parse_args())
