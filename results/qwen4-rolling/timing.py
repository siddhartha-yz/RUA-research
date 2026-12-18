"""Batch-one camera-buffer-to-conditioning latency. No actions in this benchmark."""

import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np

from encode import Encoder, records, sample


def dist(x):
    return dict(
        zip(
            ["p50", "p95", "p99", "max"],
            np.round(np.quantile(x, [0.50, 0.95, 0.99, 1]), 3).tolist(),
            strict=True,
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--end", type=int, default=24)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    client = Encoder(args.model)
    items = list(records(args.data, 0, args.end))
    random.Random(20261219).shuffle(items)
    assert args.runs + args.warmup <= len(items)
    docs = []
    for i, (r, p) in enumerate(items[: args.runs + args.warmup]):
        opts = sample(r, p, "switch" if i % 2 else "keep")
        _, m = client.get(*opts)
        docs.append({k: round(v, 4) for k, v in m.items()})
    measured = docs[args.warmup :]
    summary = {k: dist([m[k] for m in measured]) for k in measured[0]}
    summary.update(
        n_runs=len(measured),
        n_at_most_100ms=sum(m["total"] <= 100 for m in measured),
        mean_ms=round(statistics.mean(m["total"] for m in measured), 3),
    )
    print(json.dumps(summary, ensure_ascii=False))
    result = {"summary": summary, "warmup": docs[: args.warmup], "measured": measured}
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
