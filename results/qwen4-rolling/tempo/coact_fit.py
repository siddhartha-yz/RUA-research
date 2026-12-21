"""Learn two possible release times without token-level labels.

An early correct decision only gets credit for the time it saves after
accounting for simultaneous execution. An incorrect early decision scores
zero in the surrogate. This is deliberately compared with independent
time bonuses and with having to wait for both coordinates jointly.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from coact import Release, assess, check, summary
from hazard_fit import prepare
from readiness import validate
from state_fit import read
from torch import nn


def paths(logits, valid, y):
    logp = torch.cat([logits, torch.zeros_like(logits[:, :, :1])], 2).log_softmax(-1)
    stay = torch.where(valid, logp[:, :, -1], 0.0).cumsum(1)
    previous = torch.cat([torch.zeros_like(stay[:, :1]), stay[:, :-1]], 1)
    right = logp.gather(2, y[:, None, None].expand(-1, logits.shape[1], 1)).squeeze(-1)
    return torch.cat(
        [torch.where(valid, previous + right, -torch.inf), stay[:, -1:]], 1
    )


def value(logits, t, y, beta, lead, variant):
    # t_i seconds from a potential release to the final answer. Invalid positions
    # have t_i < 0. Last appended position is the fallback at t=0.
    left = paths(logits[:, :, :2], t >= 0, y[:, 0])
    right = paths(logits[:, :, 2:], t >= 0, y[:, 1])
    horizon = torch.cat([t.clamp(min=0, max=8), torch.zeros_like(t[:, :1])], 1)
    if variant == "sum":
        return torch.logsumexp(left + beta * horizon, dim=1) + torch.logsumexp(
            right + beta * horizon, dim=1
        )
    # Score exp(beta*(T+L-max(P+L,D))) and sum over every pair of
    # correct release events, including either/both at the natural end.
    delta = lead if variant == "overlap" else 0.0
    reward = beta * torch.minimum(horizon[:, :, None], horizon[:, None, :] + delta)
    return torch.logsumexp(reward + left[:, :, None] + right[:, None, :], dim=(1, 2))


def small():
    """Check objective and gradients against a brute-force prefix enumeration."""
    rng = np.random.default_rng(827)
    for mode in ["overlap", "sum", "joint"]:
        x = torch.tensor(
            rng.normal(size=(4, 4, 6)), dtype=torch.float64, requires_grad=True
        )
        t = torch.tensor(
            [[3, 2, 1, 0.5], [1, 0.5, -1, -1], [-1, -1, -1, -1], [1, -1, -1, -1]],
            dtype=torch.float64,
        )
        y = torch.tensor([[0, 0], [1, 2], [0, 3], [1, 1]])
        beta = 0.3
        lead = 2.55
        v = value(x, t, y, beta, lead, mode)
        results = []
        for k in range(len(x)):
            horizon = [float(d) for d in t[k] if d > 0] + [0.0]
            probs = []
            for j, sl in enumerate((slice(0, 2), slice(2, 6))):
                ps = []
                wait = x[k].sum() * 0 + 1.0
                for i in range(len(horizon) - 1):
                    u = torch.exp(x[k, i, sl])
                    denom = 1 + u.sum()
                    ps.append(wait * u[int(y[k, j])] / denom)
                    wait = wait / denom
                probs.append([*ps, wait])
            z = 0.0
            for i, a in enumerate(horizon):
                for j, b in enumerate(horizon):
                    gain = (
                        a + b
                        if mode == "sum"
                        else min(a, b + (lead if mode == "overlap" else 0.0))
                    )
                    z = z + probs[0][i] * probs[1][j] * math.exp(beta * gain)
            results.append(z.log())
        compare = torch.stack(results)
        torch.testing.assert_close(v, compare, atol=1.0e-12, rtol=1.0e-12)
        torch.testing.assert_close(
            torch.autograd.grad(v.sum(), x)[0],
            torch.autograd.grad(compare.sum(), x)[0],
            atol=1.0e-12,
            rtol=1.0e-12,
        )


def fit(data, a, mode, seed, beta, path):
    x, y, t, bias, scale = data
    torch.manual_seed(seed)
    w = nn.Parameter(torch.zeros(2048, 6, device="cuda"))
    cold = torch.tensor([-5.0, -5.0, -5.65, -5.65, -5.65, -5.65], device="cuda")
    b = nn.Parameter(cold)
    opt = torch.optim.Adam([w, b], lr=a.lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=0.001)
    start = time.monotonic()
    log = []
    for k in range(1, a.steps + 1):
        idx = torch.randint(len(y), (a.batch,), device="cuda")
        keep = (torch.rand(a.batch, 1, 2048, device="cuda") > a.drop) / (1.0 - a.drop)
        u = ((x[idx] - bias) / scale * keep) @ (w / math.sqrt(2048)) + b
        if a.jitter:
            # The same words may arrive faster or slower at deployment.
            r = 0.85 + torch.rand(a.batch, 1, device="cuda") * 1.05
        else:
            r = 1.0
        v = value(u, t[idx] * r * 160 / a.speed, y[idx], beta, a.lead, mode)
        loss = -v.mean() + a.reg * (w * w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w, b], 1.0)
        opt.step()
        sched.step()
        if k == 1 or k % 100 == 0:
            log.append(
                [k, round(float(v.detach().mean()), 6), round(float(loss.detach()), 6)]
            )
    with torch.no_grad():
        v = w.T / scale / math.sqrt(2048)
        np.savez(
            path,
            w=v.contiguous().cpu().numpy(),
            b=(b - v @ bias).cpu().numpy(),
            window=a.window,
            stride=a.stride,
            seed=seed,
            lead=a.lead,
            speed=a.speed,
            mode=mode,
            beta=beta,
            jitter=a.jitter,
        )
    return {
        "hash": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        "elapsed": round(time.monotonic() - start, 3),
        "loss": log,
    }


def add_views(root, name, first, count):
    batch = read(root / name)
    assert len(batch) == count * 4
    targets = {(r["case"], r["pair"]): r for r in batch}
    for i in range(first, first + count):
        for k in [0, 2]:
            x, z = [targets[i, k + j] for j in [0, 1]]
            assert x["goal"] != z["goal"] and x["late"] == (x["object"] != z["object"])
            assert all(
                x[key] == z[key]
                for key in ("late", "question", "prefix", "reset", "past", "family")
            )
            assert x["img"] != z["img"]
            n = x["prefix"]
            np.testing.assert_array_equal(x["h"][:n], z["h"][:n])
    return batch


def run(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    small()
    train = read(a.source / "train") + read(a.source / "cards")
    validate(train)
    dev = read(a.source / "dev") + read(a.source / "points")
    assert len(train) == 720 and len(dev) == 145
    if a.views:
        train += add_views(a.views, "extra_train", 0, 120)
        dev += add_views(a.views, "extra_dev", 120, 24)
    x, y, t, bias, scale = prepare(train, a.window, a.stride)
    site = torch.as_tensor([r["site"] for r in train], device="cuda")
    data = (x, torch.stack([y, site], dim=-1), t, bias, scale)
    a.out.mkdir(parents=True, exist_ok=False)
    report = {}
    for seed in a.seeds:
        for beta in a.beta:
            for mode in a.modes:
                name = f"{mode}-{seed}-{beta}"
                path = a.out / (name + ".npz")
                result = fit(data, a, mode, seed, beta, path)
                gate = Release(path)
                result.update(train=summary(assess(gate, train), a.speed, a.lead))
                rows = assess(gate, dev)
                check(gate, dev, rows)
                if a.views:
                    for y, r in zip(rows[-96:], dev[-96:], strict=True):
                        y.update(
                            prefix=r["prefix"], late=r["late"], fallback=r["fallback"]
                        )
                    result.update(distance=summary(rows[-96:], a.speed, a.lead))
                result.update(
                    dev=summary(rows, a.speed, a.lead),
                    points=summary(
                        [r for r in rows if r["family"] in ("quote", "dispatch")],
                        a.speed,
                        a.lead,
                    ),
                )
                (a.out / (name + ".json")).write_text(
                    json.dumps(rows, sort_keys=True, allow_nan=False) + "\n"
                )
                report[name] = result
                print(name, result["points"], flush=True)
    (a.out / "report.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("depth/verify"))
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--speed", type=float, default=160.0)
    p.add_argument("--lead", type=float, default=2.55)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["overlap", "sum", "joint"],
        default=["overlap", "joint", "sum"],
    )
    p.add_argument("--beta", type=float, nargs="+", default=[0.15, 0.3])
    p.add_argument("--seeds", type=int, nargs="+", default=[82723, 39125])
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--drop", type=float, default=0.32)
    p.add_argument("--reg", type=float, default=0.018)
    p.add_argument("--jitter", action="store_true")
    p.add_argument("--views", type=Path)
    run(p.parse_args())
