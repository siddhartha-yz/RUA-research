"""Supervised training on complete, re-executed physical trajectories.

The first movement has many compatible successors. Resample the second
input independently on every first-leg training example. No demonstrations
or paired training conditions use the withheld combinations.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from bag_data import prepare
from bag_model import BasketPolicy, M
from torch.nn import functional as F


def objective(net, z, a):
    b = a.batch
    m = b // 2

    def draw(pool, n):
        return pool[torch.randint(len(pool), (n,), device="cuda")]

    ix = torch.cat([draw(z["one"], m), draw(z["two"], b - m)])
    if "focus" in z:
        ix[: a.extra_per_batch] = draw(z["focus"], a.extra_per_batch)
    cond = z["goal"][ix]
    # Unknown second input on some first-leg samples.
    side = z["others"][z["first"][ix[:m]], torch.randint(3, (m,), device="cuda")]
    active = torch.rand(m, 1, device="cuda") >= 0.4
    cond[:m, M:] = z["identity"][side] * active
    x = z["x"][ix].reshape(b, -1, 25)
    x[:, :, :9] += torch.randn_like(x[:, :, :9]) * 0.004
    x[:, :, 9:18].masked_fill_(torch.rand(b, 1, 1, device="cuda") < 0.17, 0.0)
    x[:, :, 18:].masked_fill_(torch.rand(b, 1, 1, device="cuda") < 0.25, 0.0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, pos, done, grip, alpha = net(z["im"][ix], x.flatten(1), cond)
    label = z["action"][ix]
    weight = z["mask"][ix] * z["coeff"]
    score = F.smooth_l1_loss(
        y[..., :6].float(), label[..., :6], beta=0.2, reduction="none"
    )
    dpos = score[..., :3].mean(-1) + 0.35 * score[..., 3:].mean(-1)
    stop = F.binary_cross_entropy_with_logits(
        y[..., 6].float(), label[..., 6], reduction="none"
    )
    xyz = (
        F.smooth_l1_loss(pos.float(), z["xyz"][ix], beta=0.065, reduction="none")
        * z["valid"][ix]
    )
    axes = F.binary_cross_entropy_with_logits(done, z["done"][ix], reduction="none")
    status = (axes * (1.0 + cond[:, :M] * 3)).mean()
    aux = F.binary_cross_entropy_with_logits(grip.float(), z["touch"][ix])
    errors = torch.stack(
        ((dpos * weight).mean(), (stop * weight).mean(), xyz.mean(), status, aux)
    )
    logs = torch.cat(
        [
            errors.detach(),
            alpha[:m].mean().detach()[None],
            alpha[m:].mean().detach()[None],
        ]
    )
    return errors @ z["weights"], logs


def train(a, extra=(), extra_metadata=None):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    a.dest.mkdir(parents=True, exist_ok=False)
    b = time.monotonic()
    z, m = prepare(a, extra)
    if extra:
        assert 0 < a.extra_per_batch < a.batch // 2
        m.update(extra_metadata)
        m.update(extra_per_batch=a.extra_per_batch, extra_frames=len(z["focus"]))
    print("loaded", time.monotonic() - b, m, flush=True)
    z["coeff"] = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.8, 0.7, 0.55, 0.4], device="cuda")
    z["weights"] = torch.tensor([1.0, 0.35, a.xyz, 0.075, 0.05], device="cuda")
    for mode in a.modes.split(","):
        target = a.dest / mode
        target.mkdir()
        torch.manual_seed(a.seed)
        net = (
            BasketPolicy(a.width, a.blocks, mode)
            .to(device="cuda", memory_format=torch.channels_last)
            .train()
        )
        if a.initial:
            net.load_state_dict(
                torch.load(
                    a.initial / mode / (str(a.init_step) + ".pt"),
                    weights_only=True,
                    map_location="cpu",
                )
            )
        ema = copy.deepcopy(net).eval().requires_grad_(False)
        opt = torch.optim.AdamW(
            net.parameters(), lr=a.lr, betas=(0.9, 0.96), weight_decay=0.001, fused=True
        )
        hp = {
            **m,
            "params": sum(p.numel() for p in net.parameters()),
            "width": a.width,
            "blocks": a.blocks,
            "language_width": 2 * M,
            "decoder": "basket",
            "mode": mode,
            "lr": a.lr,
            "xyz_weight": a.xyz,
            "initial_step": a.init_step if a.initial else None,
            "batch": a.batch,
            "steps": a.steps,
            "seed": a.seed,
        }
        start = time.monotonic()
        batch = []
        logs = []
        for j in range(1, a.steps + 1):
            opt.param_groups[0]["lr"] = (
                a.lr
                * min(1.0, j / 200)
                * (0.05 + 0.95 * (1 + math.cos(math.pi * (j - 1) / a.steps)) / 2)
            )
            opt.zero_grad(set_to_none=True)
            loss, vals = objective(net, z, a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if j % 5 == 0:
                with torch.no_grad():
                    w = max(0.05, 5.0 / j)
                    torch._foreach_lerp_(
                        list(ema.parameters()),
                        [v.detach() for v in net.parameters()],
                        w,
                    )
                    for v, y in zip(ema.buffers(), net.buffers(), strict=True):
                        if v.is_floating_point():
                            v.lerp_(y, w)
                        else:
                            v.copy_(y)
            batch.append(vals)
            if j % 200 == 0 or j == a.steps:
                metrics = torch.stack(batch).mean(0).tolist()
                batch = []
                assert all(map(math.isfinite, metrics))
                names = (
                    "move",
                    "gripper",
                    "position",
                    "completion",
                    "contact",
                    "before",
                    "after",
                )
                row = {
                    "step": j,
                    "mode": mode,
                    "wall_s": round(time.monotonic() - start, 3),
                    "mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    **dict(zip(names, metrics, strict=True)),
                }
                print(json.dumps(row), flush=True)
                logs.append(row)
            if j in (1000, a.steps // 2, a.steps):
                tmp = target / f"{j}.pending"
                torch.save(ema.state_dict(), tmp)
                tmp.replace(target / f"{j}.pt")
                (target / "fit.json").write_text(
                    json.dumps({**hp, "history": logs}, allow_nan=False)
                )
        del net, ema, opt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--earlier", type=Path)
    p.add_argument("--initial", type=Path)
    p.add_argument("--init-step", type=int)
    p.add_argument("--modes", default="read,joint")
    p.add_argument("--start", type=int, default=21500)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--max-frames", type=int, default=382000)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=0.0004)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--xyz", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=48120941)
    train(p.parse_args())
