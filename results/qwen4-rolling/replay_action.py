"""Capture only the fixed-shape FP32 expert step, leaving device transfers visible."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from corpus import examples
from evaluate import checkpoint
from experiment import noise_bank
from parity import devset
from policy import K
from timing import dist


class Captured:
    @torch.inference_mode()
    def __init__(self, net):
        self.net = net
        self.project = net.project
        self.args = [
            torch.zeros(1, 9, net.tags.shape[-1], device="cuda"),
            torch.zeros(1, 19, device="cuda"),
            torch.zeros(1, device="cuda"),
            torch.zeros(1, 10, 7, device="cuda"),
            torch.zeros(1, dtype=torch.long, device="cuda"),
            torch.zeros(1, 1, 7, device="cuda"),
        ]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(8):
                net.step(*self.args)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=s):
            self.out = net.step(*self.args)

    @torch.inference_mode()
    def step(self, *inputs):
        for src, dst in zip(inputs, self.args, strict=True):
            assert src.shape == dst.shape and src.dtype == dst.dtype
            dst.copy_(src)
        self.graph.replay()
        # In particular, a rejected last-minute revision must not overwrite the
        # primary action buffer, nor the checkpoint from before that prediction.
        return tuple(x.clone() for x in self.out)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--features", type=Path, default=Path("embeddings"))
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    result = {}
    for name in ["repair", "standard", "bit-repair"]:
        times = {"eager": [], "captured": []}
        net = checkpoint(a.checkpoints / f"{name}-20261219" / "best.pt")
        cap = Captured(net)
        same = checked = 0
        max_delta = 0.0
        for i, (row, obs) in enumerate(
            sorted(devset(a.data), key=lambda q: q[0]["id"])
        ):
            key = row["id"] + ".npz"
            local = examples(obs.parent / "targets" / key)
            with np.load(a.features / key) as f:
                h = f["features"][2:3].astype("float32")
            if name == "bit-repair":
                h.fill(1)
            noise = noise_bank(1, "cuda", 20261219 + i)
            buf = noise[:, :K]
            depth = torch.zeros(1, dtype=torch.long, device="cuda")
            for j in range(K):
                state = local["local"][2, j : j + 1].copy()
                lag = local["age"][2, j : j + 1].copy()
                order = (
                    ["eager", "captured"] if (i + j) % 2 == 0 else ["captured", "eager"]
                )
                got = {}
                for tag in order:
                    op = net if tag == "eager" else cap
                    torch.cuda.synchronize()
                    before = perf_counter_ns()
                    ctx = op.project(torch.as_tensor(h, device="cuda"))
                    x = torch.as_tensor(state, device="cuda")
                    age = torch.as_tensor(lag, device="cuda").reshape(1)
                    got[tag] = op.step(
                        ctx, x, age, buf, depth, noise[:, K + j : K + j + 1]
                    )
                    output = got[tag][0][0].cpu().tolist()
                    torch.cuda.synchronize()
                    us = (perf_counter_ns() - before) * 1e-6
                    if i >= 2:
                        times[tag].append(us)
                    assert np.isfinite(output).all()
                d = max(
                    float(torch.abs(x - y).max().item())
                    for x, y in zip(got["eager"], got["captured"], strict=True)
                )
                max_delta = max(max_delta, d)
                same += int(d == 0)
                checked += 1
                _, buf, depth = got["captured"]
        result[name] = {
            "steps": checked,
            "exact": same,
            "max_abs": max_delta,
            "ms": {k: dist(v) for k, v in times.items()},
            "timed_per_method": len(times["eager"]),
        }
        print(name, result[name], flush=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    assert all(v["exact"] == v["steps"] == 580 for v in result.values())


if __name__ == "__main__":
    main()
