"""Rerun every held-out spoken prompt in a fixed random order with the live LM."""

import argparse
from pathlib import Path
import json
import numpy as np
from cases import get
from evaluate import predict
from client import Agent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    examples = list(
        get(a.root, False, ["spoken", "progress", "switch", "keep", "stop", "beside"])
    )
    np.random.default_rng(417225).shuffle(examples)
    agent = Agent()
    with a.out.open("x") as f:
        for q in examples:
            r, _ = predict(agent, q, "progress", False, {})
            f.write(json.dumps(r) + "\n")
            f.flush()
    print(len(examples))


if __name__ == "__main__":
    main()
