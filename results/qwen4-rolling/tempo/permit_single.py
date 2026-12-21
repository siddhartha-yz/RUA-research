"""Refit the old, single pickup decision on the same views and sampling schedule."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from coact_fit import add_views
from hazard import inspect, summary
from hazard_fit import check, prepare, survival
from readiness import validate
from state_fit import read
from torch import nn


def run(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    train = read(a.source / "train") + read(a.source / "cards")
    validate(train)
    train += add_views(a.views, "extra_train", 0, 120)
    dev = (
        read(a.source / "dev")
        + read(a.source / "points")
        + add_views(a.views, "extra_dev", 120, 24)
    )
    assert (len(train), len(dev)) == (1200, 241)
    x, y, t, bias, scale = prepare(train, 16, 8)
    a.out.mkdir(exist_ok=False)
    report = {}
    for seed in [82723, 39125]:
        torch.manual_seed(seed)
        w = nn.Parameter(torch.zeros(2048, 2, device="cuda"))
        b = nn.Parameter(torch.full((2,), -5.0, device="cuda"))
        opt = torch.optim.Adam([w, b], lr=0.05, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 500, eta_min=0.001)
        history = []
        for step in range(1, 501):
            i = torch.randint(len(y), (64,), device="cuda")
            mask = (torch.rand(64, 1, 2048, device="cuda") > 0.32) / 0.68
            logits = ((x[i] - bias) / scale * mask) @ (w / math.sqrt(2048)) + b
            jitter = 0.85 + torch.rand(64, 1, device="cuda") * 1.05
            loss = (
                survival(logits, t[i] * jitter, y[i], 0.15) + 0.018 * w.square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w, b], 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            if step == 1 or not step % 100:
                history.append([step, float(loss.detach())])
        path = a.out / f"single-{seed}.npz"
        with torch.no_grad():
            v = w.T / scale / math.sqrt(2048)
            np.savez(
                path,
                w=v.contiguous().cpu().numpy(),
                b=(b - v @ bias).cpu().numpy(),
                window=16,
                stride=8,
                beta=0.15,
                seed=seed,
            )
        rows = inspect(path, dev)
        check(path, dev, rows)
        report[seed] = {
            "hash": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
            "history": history,
            "train": summary(inspect(path, train)),
            "dev": summary(rows),
        }
        print(seed, report[seed]["hash"], flush=True)
    (a.out / "report.json").write_text(
        json.dumps(report, sort_keys=True, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("depth/verify"))
    p.add_argument("--views", type=Path, default=Path("coData"))
    run(p.parse_args())
