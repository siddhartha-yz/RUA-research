"""Run one real prefill per trial. Labels are copied for scoring only."""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from client import Agent
from cases import get
from commands import PROMPTS


def api(agent, image, q, opt):
    out = agent.call(image, q, **opt)
    return {
        k: v
        for k, v in out.items()
        if k in ("elapsed_ms", "api_ms", "code", "unconstrained", "conf")
    } | {
        "mass": float(np.exp(out["mass"])),
        "length": int(out["length"]),
        "probs": out["distribution"].tolist(),
    }, out


def predict(agent, u, template, blank, opt, run=api):
    q = PROMPTS[template](u["initial"], u["request"], *u["grip"])
    img = (
        Image.new("RGB", (400, 200), (128, 128, 128))
        if blank
        else Image.open(u["frame"]).convert("RGB")
    )
    assert img.size == (400, 200)
    signature = hashlib.sha256(q.encode() + img.tobytes()).hexdigest()
    info, raw = run(agent, img, q, opt)
    return {k: v for k, v in u.items() if k not in ("frame", "initial", "request")} | {
        "prompt": template,
        "gray": blank,
        "sha": signature,
        **info,
    }, raw


def report(rows):
    for prompt, family in sorted(set((u["prompt"], u["family"]) for u in rows)):
        t = [z for z in rows if z["prompt"] == prompt and z["family"] == family]
        print(
            prompt,
            family,
            sum(r["code"] == r["y"] for r in t),
            len(t),
            dict(Counter(r["code"] for r in t)),
            "median ms",
            round(np.median([r["elapsed_ms"] for r in t]), 1),
            "free",
            sum(r["unconstrained"] == r["code"] for r in t),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("family", nargs="+")
    p.add_argument("--templates", nargs="+", choices=PROMPTS, default=["progress"])
    p.add_argument("--train", action="store_true")
    p.add_argument("--gray", action="store_true")
    p.add_argument("--source-step", type=int, default=1)
    a = p.parse_args()
    data = [u for u in get(a.root, a.train, a.family) if u["idx"] % a.source_step == 0]
    agent = Agent()
    rows = []
    with a.out.open("x") as f:
        for template in a.templates:
            for u in data:
                r, _ = predict(agent, u, template, a.gray, {})
                f.write(json.dumps(r) + "\n")
                f.flush()
                rows.append(r)
                if not len(rows) % 100:
                    print(len(rows), flush=True)
    report(rows)


if __name__ == "__main__":
    main()
