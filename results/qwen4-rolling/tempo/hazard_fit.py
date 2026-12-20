"""Fit the first-commit likelihood to final pickup labels on 720 real Qwen4 rollouts.

At each training window, allow a single irreversible pickup or a deferral.
A correct early choice is worth exp(beta * seconds saved), a mistake zero.
Deferring all the way to the last readout is assigned value 1. No oracle
decision time enters the model. The return model is an explicit approximation:
real errors can be repaired and the final readout can itself be wrong.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from hazard import Hazard, inspect, rolling, summary
from readiness import validate
from state_fit import read
from torch import nn


def prepare(records, window, stride):
    samples = [rolling(r, window, stride) for r in records]
    n = max(len(x) for x, t in samples)
    X = np.zeros((len(records), n, 2048), "f")
    diff = np.full((len(records), n), -1, "f")
    for i, (r, (x, t)) in enumerate(zip(records, samples, strict=True)):
        X[i, : len(x)] = x
        end = r["think_end"] if r["think_end"] > 0 else len(r["h"]) + 1
        diff[i, : len(t)] = (end - t) / 160
    # Window standardization from training inputs only, weighting each
    # demonstration equally. Keep a floor for low-variance coordinates.
    bias = np.mean([x.mean(0) for x, _ in samples if len(x)], 0)
    moment = np.mean([(x * x).mean(0) for x, _ in samples if len(x)], 0)
    scale = np.sqrt(np.maximum(moment - bias**2, 0.025**2))
    return tuple(
        torch.as_tensor(v, device="cuda")
        for v in (X, np.asarray([r["object"] for r in records]), diff, bias, scale)
    )


def survival(logits, t, labels, beta):
    full = torch.cat((logits, torch.zeros_like(logits[:, :, :1])), 2)
    z = full.log_softmax(-1)
    hold = torch.where(t >= 0, z[:, :, 2], 0.0).cumsum(1)
    # Probability of no earlier pickup times probability of this decision.
    left = torch.cat((torch.zeros_like(hold[:, :1]), hold[:, :-1]), 1)
    correct = z.gather(2, labels[:, None, None].expand(-1, t.shape[1], 1))[:, :, 0]
    mass = left + correct + beta * t.clamp(0, 2.5)
    # All-survival path is scored as a single accurate late decision.
    score = torch.cat(
        (torch.where(t >= 0, mass, -torch.inf), hold[:, -1:]), 1
    ).logsumexp(1)
    return -score.mean()


def fit(a, data, beta, seed, path):
    X, y, t, bias, scale = data
    torch.manual_seed(seed)
    w = nn.Parameter(torch.zeros((2048, 2), device="cuda"))
    b = nn.Parameter(torch.full((2,), -5.0, device="cuda"))
    opt = torch.optim.Adam([w, b], lr=a.lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=0.001)
    losslog = []
    batch = a.batch
    since = time.monotonic()
    for step in range(1, a.steps + 1):
        i = torch.randint(len(y), (batch,), device="cuda")
        # A single random feature mask for the whole prefix sequence.
        mask = (torch.rand(batch, 1, 2048, device="cuda") > a.drop) / (1.0 - a.drop)
        z = (X[i] - bias) / scale * mask
        u = z @ (w / math.sqrt(2048)) + b
        obj = survival(u, t[i], y[i], beta)
        loss = obj + a.reg * (w * w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w, b], 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            losslog.append(
                [step, round(float(obj.detach()), 6), round(float(loss.detach()), 6)]
            )
    with torch.no_grad():
        v = (w.T / scale) / math.sqrt(2048)
        np.savez(
            path,
            w=v.contiguous().cpu().numpy(),
            b=(b - v @ bias).cpu().numpy(),
            window=a.window,
            stride=a.stride,
            beta=beta,
            seed=seed,
        )
    return {
        "hash": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        "history": losslog,
        "beta": beta,
        "seed": seed,
        "fit_s": round(time.monotonic() - since, 3),
    }


def check(path, seq, measured):
    gate = Hazard(path)
    for r, result in zip(seq, measured, strict=True):
        gate.reset()
        choice = at = None
        for j, h in enumerate(r["h"], 1):
            if j == r["think_end"]:
                break
            v = gate.observe(h)
            if v is not None:
                at = j
                choice = int(gate.proposal(v)[0].argmax())
                break
        assert (choice, at) == (result["predicted"], result["at"]), (choice, at, result)


def run(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    train = read(a.source / "train") + read(a.source / "cards")
    dev = read(a.source / "dev") + read(a.source / "points")
    assert len(train) == 720 and len(dev) == 145
    validate(train)
    data = prepare(train, a.window, a.stride)
    out = {}
    a.out.mkdir(exist_ok=True)
    for beta in a.beta:
        for seed in a.seeds:
            tag = f"{beta}-{seed}"
            path = a.out / (tag + ".npz")
            entry = fit(a, data, beta, seed, path)
            entry["train"] = summary(inspect(path, train))
            measured = inspect(path, dev)
            entry["dev"] = summary(measured)
            check(path, dev, measured)
            (a.out / (tag + ".json")).write_text(
                json.dumps(measured, sort_keys=True) + "\n"
            )
            out[tag] = entry
            print(tag, entry["dev"], flush=True)
    (a.out / "fits.json").write_text(
        json.dumps(out, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("depth/verify"))
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--beta", type=float, nargs="+", default=[0.15, 0.30, 0.6])
    p.add_argument("--seeds", type=int, nargs="+", default=[82723, 39125])
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--drop", type=float, default=0.32)
    p.add_argument("--reg", type=float, default=0.018)
    run(p.parse_args())
