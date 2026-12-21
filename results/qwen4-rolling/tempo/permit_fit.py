"""Fit when to reach, when to close and where to place, from end labels alone.

Integrate over all three time indices without a cubic tensor. A wrong
approach can be recovered by later information; a wrong firm grasp or
placement gets zero in this deliberately simplified scheduling model.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from coact_fit import add_views, paths
from hazard_fit import prepare
from permit import Permit, summarize
from readiness import validate
from state_fit import read
from torch import nn


def marginal(site, h, threshold, beta):
    """For every approach/grasp pair with gain threshold, integrate
    placement gain exp(beta*min(threshold, h)). h decreases with time.
    Search indices are functions of known training times, not of logits.
    """
    x = (-h).contiguous()
    j = torch.searchsorted(x, -threshold.flatten(1))
    above = nn.functional.pad(site.cumsum(1), (1, 0))
    weighted = site * (beta * h).exp()
    below = nn.functional.pad(weighted.flip(1).cumsum(1).flip(1), (0, 1))
    return above.gather(1, j).view_as(threshold) * (
        beta * threshold
    ).exp() + below.gather(1, j).view_as(threshold)


def expected(
    logits, t, y, beta=0.3, close=1.5, lift=2.55, penalty=0.20, variant="permit"
):
    # Paths includes the all-defer atom exactly once. An early approach
    # can choose either item. The full answer is treated as the reference
    # fallback even on traces where the LM hit its generation limit.
    a, b, c = logits.split([2, 2, 4], 2)
    valid = t >= 0
    h = torch.cat([t.clamp(0, 10), torch.zeros_like(t[:, :1])], dim=1)
    start = paths(a, valid, y[:, 0]).exp()
    wrong = nn.functional.pad(paths(a, valid, 1 - y[:, 0])[:, :-1].exp(), (0, 1))
    grip = paths(b, valid, y[:, 0]).exp()
    site = paths(c, valid, y[:, 1]).exp()
    if variant == "defer_place":
        site = torch.zeros_like(site)
        site[:, -1] = 1.0
    if variant == "locked":
        # Only a firm pickup followed by the placement is possible.
        gain = torch.minimum(h[:, :, None], h[:, None, :] + lift)
        return (grip[:, :, None] * site[:, None, :] * (gain * beta).exp()).sum((1, 2))
    if variant == "strict":
        # Remove all credit for a wrong earlier approach. If it was
        # superseded before it could start, retain its probability.
        wrong = wrong[:, :, None] * (h[:, :, None] <= h[:, None, :]).to(wrong.dtype)
    else:
        wrong = wrong[:, :, None]
    progress = (h[:, :, None] - h[:, None, :]).clamp(0, close)
    right_gain = h[:, None, :] + progress
    wrong_gain = h[:, None, :] - penalty * progress
    good = marginal(site, h + lift, right_gain, beta) * start[:, :, None]
    repair = marginal(site, h + lift, wrong_gain, beta) * wrong
    return ((good + repair) * grip[:, None, :]).sum((1, 2))


def exhaustive(z, t, y, beta, close, lift, penalty):
    # Independent enumeration includes the all-defer path and ties.
    result = []
    for j, row in enumerate(z):
        m = int((t[j] >= 0).sum())
        a, c, d = row[:m].split([2, 2, 4], 1)

        def choices(u, goal, j=j):
            alive = 1.0
            p = torch.cat([u, torch.zeros_like(u[:, :1])], 1).softmax(-1)
            for i, q in enumerate(p):
                for b, v in enumerate(q[:-1]):
                    yield alive * v, bool(b == goal), float(t[j, i])
                alive = alive * q[-1]
            yield alive, True, 0.0

        total = row.sum() * 0.0
        for p, correct, x in choices(a, y[j, 0]):
            for q, accepted, u in choices(c, y[j, 0]):
                if not accepted:
                    continue
                for r, located, v in choices(d, y[j, 1]):
                    if not located:
                        continue
                    move = min(close, max(0.0, x - u))
                    gain = u + move * (1 if correct else -penalty)
                    total = total + p * q * r * math.exp(beta * min(gain, v + lift))
        result.append(total)
    return torch.stack(result)


def verify():
    g = torch.Generator().manual_seed(35543)
    z = torch.randn(5, 4, 8, generator=g, dtype=torch.float64, requires_grad=True)
    t = torch.tensor(
        [
            [6.4, 4.0, 2.0, 0.5],
            [4.0, 2.0, 0.1, -1],
            [3.0, 1.0, -1, -1],
            [0.1, -1, -1, -1],
            [-1] * 4,
        ],
        dtype=z.dtype,
    )
    y = torch.tensor([[0, 1], [1, 2], [1, 0], [0, 3], [1, 2]])
    for params in [(0.3, 1.5, 2.55, 0.2), (0.1, 1.0, 1.0, 0.0), (0.5, 0.9, 2.0, 1.0)]:
        a = expected(z, t, y, *params)
        b = exhaustive(z, t, y, *params)
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(
            torch.autograd.grad(a.sum(), z)[0],
            torch.autograd.grad(b.sum(), z)[0],
            atol=1e-12,
            rtol=1e-12,
        )
        # With no useful approach progress, the old two-way optimum
        # is recovered, for every set of approach logits.
        torch.testing.assert_close(
            expected(z, t, y, close=0.0),
            expected(z, t, y, variant="locked"),
            atol=1e-12,
            rtol=1e-12,
        )


def fit(a, data, tag, seed, beta):
    x, y, t, bias, scale = data
    torch.manual_seed(seed)
    w = nn.Parameter(torch.zeros(2048, 8, device="cuda"))
    b = nn.Parameter(torch.tensor([-5.0] * 4 + [-5.65] * 4, device="cuda"))
    opt = torch.optim.Adam([w, b], lr=a.lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=0.001)
    begin = time.monotonic()
    history = []
    for k in range(1, a.steps + 1):
        ix = torch.randint(len(y), (a.batch,), device="cuda")
        mask = (torch.rand(a.batch, 1, 2048, device="cuda") > a.drop) / (1.0 - a.drop)
        logits = ((x[ix] - bias) / scale * mask) @ (w / math.sqrt(2048)) + b
        jitter = 0.85 + torch.rand(a.batch, 1, device="cuda") * 1.05
        v = expected(
            logits,
            t[ix] * jitter * 160 / a.speed,
            y[ix],
            beta,
            a.close,
            a.lift,
            a.penalty,
            tag,
        )
        loss = -v.clamp_min(1.0e-18).log().mean() + a.reg * w.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w, b], 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if k == 1 or k % 100 == 0:
            history.append([k, round(float(loss.detach()), 6)])
    name = f"{tag}-{seed}-{beta}"
    path = a.out / (name + ".npz")
    with torch.no_grad():
        v = w.T / scale / math.sqrt(2048)
        out_bias = (b - v @ bias).cpu().numpy()
        if tag == "locked":
            out_bias[:2] = -1000.0
        if tag == "defer_place":
            out_bias[4:] = -1000.0
        np.savez(
            path,
            w=v.contiguous().cpu().numpy(),
            b=out_bias,
            window=16,
            stride=8,
            seed=seed,
            variant=tag,
            beta=beta,
            close=a.close,
            lift=a.lift,
            penalty=a.penalty,
            speed=a.speed,
        )
    return (
        name,
        path,
        {
            "hash": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
            "steps": history,
            "seconds": round(time.monotonic() - begin, 4),
        },
    )


def run(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    verify()
    if a.verify:
        print(
            "exhaustive expected values, gradients, empty paths, forced waits and zero lead all match"
        )
        return
    train = read(a.source / "train") + read(a.source / "cards")
    validate(train)
    dev = read(a.source / "dev") + read(a.source / "points")
    assert len(train) == 720 and len(dev) == 145
    train += add_views(a.views, "extra_train", 0, 120)
    dev += add_views(a.views, "extra_dev", 120, 24)
    x, y, t, bias, scale = prepare(train, 16, 8)
    assert torch.all(t[:, 1:] <= t[:, :-1])
    site = torch.as_tensor([r["site"] for r in train], device="cuda")
    data = x, torch.stack([y, site], dim=1), t, bias, scale
    a.out.mkdir(exist_ok=False)
    report = {}
    for seed in a.seeds:
        for beta in a.beta:
            for tag in a.variants:
                name, path, s = fit(a, data, tag, seed, beta)
                controller = Permit(path)
                rows = [controller.inspect(r) for r in dev]
                for r, u in zip(dev, rows, strict=True):
                    controller.reset()
                    for k, h in enumerate(r["h"], 1):
                        if k == r["think_end"]:
                            break
                        controller.observe(h)
                    assert controller.sent == u["sent"], (
                        name,
                        controller.sent,
                        u["sent"],
                    )

                def score(group):
                    return summarize(group, a.speed, a.close, a.lift, a.penalty)

                s["train"] = score([controller.inspect(r) for r in train])
                s["all"] = score(rows)
                s["distance"] = score(rows[-96:])
                s["points"] = score(
                    [r for r in rows if r["family"] in ("quote", "dispatch")]
                )
                report[name] = s
                (a.out / (name + ".json")).write_text(
                    json.dumps(rows, sort_keys=True, allow_nan=False) + "\n"
                )
                print(name, s["distance"], flush=True)
    (a.out / "report.json").write_text(
        json.dumps(report, sort_keys=True, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--source", type=Path, default=Path("depth/verify"))
    p.add_argument("--views", type=Path, default=Path("coData"))
    p.add_argument("--seeds", nargs="+", type=int, default=[82723, 39125])
    p.add_argument("--beta", nargs="+", type=float, default=[0.15, 0.30])
    modes = ["permit", "strict", "locked", "defer_place"]
    p.add_argument("--variants", nargs="+", choices=modes, default=modes)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--close", type=float, default=1.5)
    p.add_argument("--lift", type=float, default=2.55)
    p.add_argument("--penalty", type=float, default=0.2)
    p.add_argument("--drop", type=float, default=0.32)
    p.add_argument("--speed", type=float, default=160.0)
    p.add_argument("--reg", type=float, default=0.018)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=500)
    run(p.parse_args())
