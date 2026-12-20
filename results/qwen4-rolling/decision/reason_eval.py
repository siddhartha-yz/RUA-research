"""Matched non-interactive choices under fixed decoding budgets."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from PIL import Image
from reason import generate, plan_request
from orders import orders

BUDGET = {"off": 8, "low": 768, "high": 1024}


def run(a):
    from client import Agent

    agent = Agent()
    rows = json.loads((a.root / "input/pairs.json").read_text())
    initial = {r["i"]: r["initial"] for r in rows}
    cases = orders()
    experiments = [(p, style, e) for p in cases for style in a.words for e in a.effort]
    random.Random(4123).shuffle(experiments)
    have = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            d = json.loads(line)
            have.add((d["num"], d["branch"], d["words"], d["effort"]))
    with a.out.open("a") as f:
        for i, (p, k, e) in enumerate(experiments):
            if (p["num"], p["branch"], k, e) in have:
                continue
            scene = p["scene"]
            image = Image.open(a.images / f"{scene:03d}.png").convert("RGB")
            txt = plan_request(initial[scene], p[k])
            sha = hashlib.sha256(txt.encode() + image.tobytes()).hexdigest()
            scores = generate(agent, image, txt, e, BUDGET[e])
            r = {s: p[s] for s in ("num", "branch", "scene", "family", "y", "sample")}
            r.update(**scores, words=k, sha=sha)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(
                i + 1, k, e, r["code"] == r["y"], r["total"], round(r["ms"]), flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "images", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--words",
        choices=["request", "direct"],
        nargs="+",
        default=["request", "direct"],
    )
    p.add_argument("--effort", choices=list(BUDGET), nargs="+", default=list(BUDGET))
    run(p.parse_args())
