"""Batch-one timings with host input and a CPU-readable action. No vision encoder here."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from corpus import examples
from evaluate import checkpoint
from experiment import noise_bank
from policy import K
from timing import dist


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--features", type=Path, default=Path("embeddings"))
    p.add_argument(
        "--weights", type=Path, default=Path("checkpoints/standard-20261219/best.pt")
    )
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=300)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    net = checkpoint(args.weights)
    cases = []
    for item in json.loads(args.plan.read_text()):
        name = item["key"] + ".npz"
        local = examples(args.data / item["folder"] / "targets" / name)
        with np.load(args.features / name) as f:
            h = f["features"][2:3].astype("float32")
        c = net.project(torch.as_tensor(h, device="cuda"))
        cases.append((h, c, local["local"][2], local["age"][2]))
    noise = noise_bank(1, "cuda", 101)
    depth = torch.full((1,), K - 1, dtype=torch.long, device="cuda")
    opts = ["step", "refresh_step", "refresh_full"]
    measures = {op: [] for op in opts}
    randomizer = random.Random(20261219)
    for i in range(args.runs + 30):
        h, c, obs, lag = cases[i % len(cases)]
        j = i % K
        buf = noise[:, j : j + K]
        tail = noise[:, j + K : j + K + 1]
        local = obs[j : j + 1].copy()
        age = lag[j : j + 1].copy()
        for op in randomizer.sample(opts, len(opts)):
            torch.cuda.synchronize()
            t = perf_counter_ns()
            proj = c if op == "step" else net.project(torch.as_tensor(h, device="cuda"))
            loc = torch.as_tensor(local, device="cuda")
            ag = torch.as_tensor(age, device="cuda")
            if op == "refresh_full":
                output = net.full(proj, loc, ag, buf)[0].cpu().tolist()
            else:
                output = net.step(proj, loc, ag, buf, depth, tail)[0][0].cpu().tolist()
            torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - t) * 1e-6
            assert np.isfinite(output).all()
            if i >= 30:
                measures[op].append(round(elapsed, 5))
    report = {
        "batch": 1,
        "warmups_each": 30,
        "runs_each": args.runs,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "tf32": True,
        "parameters": sum(p.numel() for p in net.parameters()),
        "ms": {k: dist(v) for k, v in measures.items()},
    }
    print(report)
    with args.out.open("x") as out:
        json.dump({**report, "timings_ms": measures}, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    run()
