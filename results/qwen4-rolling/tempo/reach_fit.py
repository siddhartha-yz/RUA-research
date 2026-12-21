"""Pick from the same 2,632 demonstration episodes. Train policies from measured displacements.

A virtual horizontal translation of the object is absorbed gradually along
the approach, never instantaneously moving the starting wrist. Synthetic
action corrections are regression targets, not claimed successful rollouts.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from student import GAIN, LENGTH, ORIGIN, SPAN, Dense, proprio
from torch import nn

VARIANTS = ("world", "local", "moved", "world_moved")


class Reach(nn.Module):
    def __init__(self, variant, width=192):
        super().__init__()
        assert variant in VARIANTS
        self.local = variant in ("local", "moved")
        self.register_buffer("zero", torch.tensor(ORIGIN[:3]))
        self.register_buffer("scale", torch.tensor(SPAN[:3]))
        self.net = nn.Sequential(
            nn.Linear(29, width),
            Dense(width),
            Dense(width),
            Dense(width),
            nn.LayerNorm(width),
            nn.Linear(width, 57),
        )

    def forward(self, state, xy, obj):
        # Coordinate choice is the only difference at inference.
        p = (xy - self.zero[:2]) / self.scale[:2]
        if self.local:
            h = state[:, :2] - p
            p = torch.zeros_like(p)
        else:
            h = state[:, :2]
        x = torch.cat((h, state[:, 2:], p, obj), dim=-1)
        y = self.net(x)
        return y[:, 0], y[:, 1:].reshape(-1, LENGTH, 7)


def bank(raw):
    with np.load(raw) as z:
        goal = z["goal"]
        step = z["index"]
        lift = z["lift"]
        hand = z["hand"]
        prev = z["prior"].astype("f")
        cmd = z["actions"].astype("f")
        delta = z["motion"]
        ids = z["episode"]
        start = np.flatnonzero(step == 0)
        assert len(start) == 2632 and np.all(start[ids] + step == np.arange(len(hand)))
        before = start + lift[start]
        # Delta/command measured from the same demos used for all policies.
        select = (step > 4) & (step < lift - 12)
        u = prev[select, :2].astype("d")
        coef = np.sum(u * delta[select, :2], axis=0) / np.sum(u * u, axis=0)
        assert np.all((coef > 0.005) & (coef < 0.025))
        # Extra examples of the state at the boundary. Avoid teaching
        # a goal-dependent motion to a policy with no destination.
        keep = np.r_[np.flatnonzero(step <= lift), np.repeat(before, 5)]
        zeros = np.arange(len(keep)) >= np.sum(step <= lift)
        assert (step[keep[zeros]] == lift[keep[zeros]]).all()
        past = hand[np.maximum(start[ids[keep]], keep - 1)]
        state = proprio(hand[keep], past, prev[keep])
        state[zeros, 9:24] = 0.0
        state[zeros, 24] = 1.0
        picked = step[keep] >= lift[keep]
        init = z["carried"][start[ids[keep]], :2]
        obj = np.eye(2, dtype="f")[(goal[keep] >= 3).astype(int)]
        future = keep[:, None] + np.arange(8)
        use = future < before[ids[keep], None]
        a = cmd[np.minimum(future, before[ids[keep], None] - 1)]
        a[~use] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        assert a.shape == (len(keep), 8, 7)
        a[:, :, :6] /= GAIN
        a[:, :, 6] = a[:, :, 6] > 0
        t = step[keep, None]
        # Move from zero displacement to the full translation before
        # finger closure. Use the same translation throughout the chunk.
        ramp = np.maximum(lift[keep, None] - 19, 12)
        scale = np.clip((t + np.arange(-1, LENGTH + 1)) / ramp, 0.0, 1.0)
        phase = scale**2 * (3.0 - 2.0 * scale)
        values = (state, init, obj, picked, a, phase)
    cfg = {
        "n": len(keep),
        "observations": int((~zeros).sum()),
        "demonstrations": len(start),
        "coefficient": coef.tolist(),
        "source": hashlib.sha256(raw.read_bytes()).hexdigest()[:16],
    }
    return [torch.as_tensor(v, dtype=torch.float32, device="cuda") for v in values], cfg


def synthesize(data, index, beta, sigma, mode):
    h, p, o, lift, a, phase = [t[index] for t in data]
    n = len(index)
    shift = (torch.rand(n, 2, device="cuda") * 2 - 1) * sigma
    scale = torch.where(torch.rand(n, 1, device="cuda") < 0.25, 0.0, 1.0)
    shift = shift * scale * (1.0 if mode in ("moved", "world_moved") else 0.0)
    # Align the transformed actions, hand position, recorded velocity
    # and previous command in precisely the same proprioceptive units.
    scale_x, scale_u, b = beta
    increments = torch.diff(phase, dim=-1)[:, :, None] * shift[:, None, :]
    h[:, :2] += phase[:, 1:2] * shift / scale_x
    h[:, 9:11] += increments[:, 0] * 7.0 / scale_x
    h[:, 18:20] += increments[:, 0] / (b * scale_u)
    a[:, :, :2] += increments[:, 1:] / (b * scale_u)
    a[:, :, :2] = (a[:, :, :2] * scale_u).clamp(-1.0, 1.0) / scale_u
    p = p + shift + torch.randn_like(p) * 0.002
    h[:, 9:15].masked_fill_(torch.rand(n, 1, device="cuda") < 0.15, 0)
    h[:, 18:24].masked_fill_(torch.rand(n, 1, device="cuda") < 0.25, 0)
    return h, p, o, lift, a


def train(data, cfg, a, seed, mode):
    torch.manual_seed(seed)
    net = Reach(mode).cuda()
    b = tuple(
        torch.as_tensor(k, dtype=torch.float32, device="cuda")
        for k in (SPAN[:2], GAIN[:2], cfg["coefficient"])
    )
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0012, betas=(0.9, 0.97), weight_decay=0.002, fused=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, a.steps, eta_min=0.00006
    )
    trace = []
    begin = time.perf_counter()
    total = torch.zeros(4, device="cuda")
    weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.8, 0.7, 0.55, 0.4], device="cuda")
    for i in range(a.steps):
        idx = torch.randint(cfg["n"], (a.batch,), device="cuda")
        h, p, o, lift, y = synthesize(data, idx, b, a.radius, mode)
        logit, pred = net(h, p, o)
        gap = F.smooth_l1_loss(pred[:, :, :6], y[:, :, :6], beta=0.2, reduction="none")
        grip = F.binary_cross_entropy_with_logits(
            pred[:, :, 6], y[:, :, 6], reduction="none"
        )
        acquired = F.binary_cross_entropy_with_logits(logit, lift)
        losses = torch.stack(
            [
                (gap[:, :, :3].mean(-1) * weights).mean(),
                (gap[:, :, 3:6].mean(-1) * weights).mean(),
                (grip * weights).mean(),
                acquired,
            ]
        )
        total += losses.detach()
        loss = losses[0] + 0.35 * losses[1] + 0.35 * losses[2] + 0.12 * losses[3]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if (i + 1) % 400 == 0:
            vals = (total / 400).cpu().numpy()
            assert np.isfinite(vals).all()
            trace.append(
                {
                    "step": i + 1,
                    "xyz": float(vals[0]),
                    "rot": float(vals[1]),
                    "grip": float(vals[2]),
                    "lift": float(vals[3]),
                }
            )
            total.zero_()
    assert trace[-1]["step"] == a.steps
    folder = a.out / (mode + "-" + str(seed))
    folder.mkdir(parents=True, exist_ok=False)
    torch.save(net.state_dict(), folder / "final.pt")
    result = dict(
        **cfg,
        variant=mode,
        seed=seed,
        steps=a.steps,
        batch=a.batch,
        radius=a.radius,
        params=sum(p.numel() for p in net.parameters()),
        trace=trace,
        digest=hashlib.sha256((folder / "final.pt").read_bytes()).hexdigest()[:16],
    )
    (folder / "fit.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
    print(
        mode,
        seed,
        result["digest"],
        trace[-1],
        round(time.perf_counter() - begin, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("transports.npz"))
    p.add_argument(
        "--variant",
        nargs="+",
        choices=VARIANTS,
        default=["moved", "local", "world_moved", "world"],
    )
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--radius", type=float, default=0.135)
    p.add_argument("--seed", type=int, nargs="+", default=[1935])
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    data, cfg = bank(a.data)
    print(cfg, flush=True)
    for k in a.seed:
        for v in a.variant:
            train(data, cfg, a, k, v)
