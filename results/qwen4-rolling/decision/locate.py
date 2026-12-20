"""Instruction-independent visual translator; predict all ten object centers.

Training sees only new randomized images with simulated center labels. At
inference the interface is rgb -> (10 table locations in mm, 10 scores).
The projective transforms are estimated only from training labels.
"""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CORNER = (12, 48)
SIZE = 128
GRID = 32
STEP = SIZE // GRID


def camera(px, xyz):
    out = []
    for i in range(10):
        good = np.isfinite(xyz[:, i, 0])
        u, v = ((px[good, i] - 100) / 50).T
        a, b = xyz[good, i, :2].T
        o = np.ones_like(u)
        z = o * 0
        x = np.vstack(
            [
                np.stack([u, v, o, z, z, z, -u * a, -v * a], -1),
                np.stack([z, z, z, u, v, o, -u * b, -v * b], -1),
            ]
        )
        h = np.linalg.lstsq(x, np.r_[a, b], rcond=None)[0]
        out.append(np.r_[h, 1.0].reshape(3, 3))
    return np.float32(out)


def images(x):
    i, j = CORNER
    return x[:, j : j + SIZE, i : i + SIZE, :3]


def conv(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Block(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.layer = nn.Sequential(
            conv(k, k), nn.Conv2d(k, k, 3, 1, 1, bias=False), nn.BatchNorm2d(k)
        )

    def forward(self, x):
        return F.silu(self.layer(x) + x)


class Finder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv(3, 32, 2),
            conv(32, 32),
            conv(32, 64, 2),
            Block(64),
            Block(64),
            Block(64),
            Block(64),
            Block(64),
            conv(64, 48),
        )
        self.out = nn.Conv2d(48, 30, 1)
        self.out.bias.detach()[:10].fill_(-3.0)
        self.register_buffer("matrix", torch.zeros(10, 3, 3, dtype=torch.float))
        self.register_buffer("corner", torch.tensor(CORNER, dtype=torch.float))
        g = torch.arange(GRID, dtype=torch.float)
        self.register_buffer(
            "grid", torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
        )

    def raw(self, x):
        y = x.permute(0, 3, 1, 2).float() / 127.5 - 1
        t = self.out(self.stem(y)).float().flatten(2)
        return t[:, :10], t[:, 10:].view(len(t), 10, 2, -1)

    def forward(self, x):
        scores, duv = self.raw(x)
        s, k = scores.max(-1)
        uv = self.grid[k] + duv.gather(
            -1, k[:, :, None, None].expand(-1, -1, 2, 1)
        ).squeeze(-1)
        pixel = uv * STEP + self.corner
        pc = F.pad((pixel - 100) / 50, (0, 1), value=1.0)
        point = (pc.unsqueeze(-2) * self.matrix.unsqueeze(0)).sum(-1)
        xy = point[:, :, :2] / point[:, :, 2:3] * 1000
        return xy, s.sigmoid(), pixel

    def loss(self, rgb, coord):
        s, d = self.raw(rgb)
        present = torch.isfinite(coord[..., 0])
        uv = coord.nan_to_num()
        target = uv.round().clamp(min=0, max=GRID - 1)
        idx = (target[..., 1] * GRID + target[..., 0]).long()
        off = d.gather(-1, idx[..., None, None].expand(-1, -1, 2, 1)).squeeze(-1)
        residual = F.smooth_l1_loss(off, uv - target, beta=0.15, reduction="none").sum(
            -1
        )
        delta2 = ((self.grid - target.unsqueeze(-2)) ** 2).sum(-1)
        weight = (1 - torch.exp(-delta2 * 0.5) * present[..., None]) ** 4
        pos = s.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
        p_loss = F.softplus(-pos) * torch.sigmoid(-pos).square()
        n_loss = F.softplus(s) * torch.sigmoid(s).square() * weight
        return (
            (present * (p_loss + 1.5 * residual)).sum() + n_loss.sum()
        ) / present.sum()


def load(root, part):
    xs = []
    p = []
    z = []
    for j in range(10):
        with np.load(root / f"{part}{j:02d}.npz", allow_pickle=False) as f:
            xs.append(images(f["rgb"]).copy())
            p.append(f["px"])
            z.append(f["xyz"])
    return np.concatenate(xs), np.concatenate(p), np.concatenate(z)


def assess(xy, truth, conf, cutoff=0.1):
    ok = np.isfinite(truth[..., 0])
    det = conf >= cutoff
    d = np.linalg.norm(xy - truth[..., :2] * 1000, axis=-1)
    return dict(
        present=int(ok.sum()),
        missing=int((~ok).sum()),
        p50=float(np.median(d[ok])),
        p95=float(np.percentile(d[ok], 95)),
        n30=int((ok & (d <= 30)).sum()),
        recall=int((ok & det & (d <= 30)).sum()),
        wrong=int((det & (~ok | (d > 30))).sum()),
        detected=int(det.sum()),
        threshold=cutoff,
    )


@torch.inference_mode()
def score(model, x, y):
    model.eval()
    parts = [model(k) for k in x.split(96)]
    out = [torch.cat(k).cpu().numpy() for k in zip(*parts)]
    xy, s, px = out
    return assess(xy, y, s), out


def restore(file, device="cuda"):
    m = Finder().to(device, memory_format=torch.channels_last)
    m.load_state_dict(torch.load(file, weights_only=True, map_location=device))
    return m.eval()


def train(a):
    torch.manual_seed(a.seed)
    t0 = time.perf_counter()
    x, p, z = load(a.data, "train")
    dx, _, dz = load(a.data, "dev")
    net = Finder().to("cuda", memory_format=torch.channels_last)
    net.matrix.copy_(torch.tensor(camera(p, z)))
    count = sum(t.numel() for t in net.parameters())
    report = {
        "train": len(x),
        "dev": len(dx),
        "parameters": count,
        "seed": a.seed,
        "metrics": [],
    }
    print(len(x), len(dx), count, flush=True)
    dx = torch.as_tensor(dx, device="cuda")
    x = torch.as_tensor(x, device="cuda")
    uv = (torch.tensor(p, dtype=torch.float32, device="cuda") - net.corner) / STEP
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, fused=True, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.002, total_steps=a.steps, pct_start=0.08
    )
    loss = []
    best = (-1, -1)
    for step in range(1, a.steps + 1):
        net.train()
        idx = torch.randint(len(x), (a.batch,), device="cuda")
        subset = x[idx].float()
        # Small photometric changes only. Coordinates stay in frame.
        subset = (
            subset * (1 + 0.03 * torch.randn((a.batch, 1, 1, 3), device="cuda"))
            + 2 * torch.randn((a.batch, 1, 1, 3), device="cuda")
        ).clamp_(0, 255)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            err = net.loss(subset, uv[idx])
        err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        schedule.step()
        loss.append(err.detach())
        if step % 250 == 0 or step == a.steps:
            perf, _ = score(net, dx, dz)
            perf.update(
                step=step,
                loss=float(torch.stack(loss).mean()),
                s=time.perf_counter() - t0,
            )
            assert np.isfinite(perf["loss"])
            loss.clear()
            print(perf, flush=True)
            report["metrics"].append(perf)
            ranks = (perf["recall"] - perf["wrong"], -perf["p50"])
            if ranks > best:
                best = ranks
                torch.save(net.state_dict(), a.out / "locator.pt")
                report["step"] = step
    (a.out / "locator.json").write_text(json.dumps(report))
    print("best", report["step"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=65012)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    train(a)
