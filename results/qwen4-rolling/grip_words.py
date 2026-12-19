"""Cross first-goal phrasing with presence of the second instruction, no action override."""

import argparse
import json
import random
import re
from pathlib import Path

from grip_query import DIRECT

NAMES = ("back", "backthen", "floor", "floorthen")
UNIFORM = {
    "inside": DIRECT[0],
    "outside": DIRECT[1],
    "compact": "clear spot on the floor instead.",
}


def wording(row):
    if row["suite"] != "libero_object" or not re.search(
        r"\b(back|return)\b", row["new"], re.IGNORECASE
    ):
        return None
    names = re.findall(
        r"\b(?:butter|cream cheese|ketchup|soup can|tomato sauce)\b", row["new"].lower()
    )
    assert names
    tail = " Then put the " + names[-1] + " into the basket."
    back = "Put it back."
    return dict(
        zip(NAMES, [back, back + tail, DIRECT[1], DIRECT[1] + tail], strict=True)
    )


def variants(row):
    result = {
        "shortin": "clear spot in the basket instead.",
        "plainfloor": DIRECT[1].replace(" outside the basket.", "."),
    }
    w = wording(row)
    if w:
        suffix = w["floorthen"].removeprefix(w["floor"])
        assert suffix.startswith(" Then put")
        result["shortthen"] = UNIFORM["compact"] + suffix
    return result


def play(a):
    import torch

    from evaluate import checkpoint
    from grip_live import run
    from reaction_run import launch
    from replay_action import Captured

    rows = [
        v
        for v in json.loads((a.inp / "pairs.json").read_text())
        if v["suite"] == "libero_object" and (a.uniform or a.variants or wording(v))
    ]
    assert len(rows) == (23 if a.uniform or a.variants else 13)
    rng = random.Random(32846 if a.variants else 124671 if a.uniform else 57731)
    conn, proc = launch(a.simulator)
    root = a.dest
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        net = Captured(checkpoint(a.checkpoint))
        for row in sorted(rows, key=lambda v: (v["task"], v["i"])):
            i = row["i"]
            requested = (
                variants(row) if a.variants else UNIFORM if a.uniform else wording(row)
            )
            if a.extended:
                requested = {
                    "baseline": row["new"],
                    "shortthen": variants(row)["shortthen"],
                }
            a.names = list(requested)
            rng.shuffle(a.names)
            if not a.first <= i <= a.last:
                continue
            assert all(
                (a.grid / f"{i:03d}" / k / "complete.json").exists()
                for k in ("keep", "baseline", "read_10_old", "read_10")
            )
            a.dest = root / f"{i:03d}"
            a.dest.mkdir(parents=True, exist_ok=True)
            if all((a.dest / k / "complete.json").exists() for k in a.names):
                continue
            print("case", i, flush=True)
            run(a, conn, row, net, requested)
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for ky in (
        "inp",
        "past",
        "model",
        "capture",
        "checkpoint",
        "simulator",
        "dest",
        "grid",
    ):
        p.add_argument("--" + ky, type=Path, required=True)
    p.add_argument("--first", type=int, default=10)
    p.add_argument("--last", type=int, default=32)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--uniform", action="store_true")
    mode.add_argument("--variants", action="store_true")
    mode.add_argument("--extended", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    play(p.parse_args())
