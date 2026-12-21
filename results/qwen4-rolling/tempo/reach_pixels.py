"""Regress three XY pairs from the fixed camera. Training-only auxiliary localization.

The feature map is on the 32x32 camera lattice. Each site predicts weights over
cells and offsets inside the cell's neighborhood. The fixed table coordinate
frame is coarse and the same for all objects. No runtime camera intrinsics,
depth, masks, or real coordinates are used.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def conv(a, b, k=3, step=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, step, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Center(nn.Module):
    def __init__(self, count=3):
        super().__init__()
        self.count = count
        self.local = nn.Sequential(
            conv(3, 24, 5, 2),
            conv(24, 32),
            conv(32, 48, 3, 2),
            conv(48, 64),
            conv(64, 64),
            conv(64, 64),
        )
        self.head = nn.Sequential(conv(66, 48, 1), nn.Conv2d(48, self.count * 3, 1))
        row, col = torch.meshgrid(
            torch.arange(32) * 4.0, torch.arange(32) * 4.0, indexing="ij"
        )
        # Approximate world axes oriented as in the original training images.
        grid = torch.stack(((row - 82.0) / 100.0, (64.0 - col) / 160.0))
        self.register_buffer("grid", grid[None])

    def forward(self, rgb):
        x = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1
        z = self.local(x)
        n = len(x)
        h = self.head(torch.cat((z, self.grid.expand(n, -1, -1, -1) * 3.0), dim=1))
        score = h[:, : self.count].flatten(2)
        offset = h[:, self.count :].reshape(n, self.count, 2, -1)
        maps = score.float().softmax(-1)
        values = self.grid.unsqueeze(1).flatten(3) + offset * 0.025
        result = (maps.unsqueeze(2) * values).sum(-1)
        return result, score


def batches(folder):
    rng = hashlib.sha256()
    images, xyz, keys, errors = [], [], [], []
    for i in range(72):
        with np.load(folder / f"{i:04d}.npz") as z:
            x, y = z["rgb"], z["xyz"]
            assert x.shape == (128, 128, 128, 3) and y.shape == (128, 3, 3)
            rng.update(x.tobytes())
            rng.update(y.tobytes())
            images.append(x)
            xyz.append(y)
            keys.append(str(z["reset"]))
            errors.append(float(z["error"]))
    assert len(set(keys)) == len(images)
    xy = np.concatenate(xyz)
    a, b = [
        torch.as_tensor(np.concatenate(images), device="cuda"),
        torch.as_tensor(xy[:, :, :2].copy(), device="cuda"),
    ]
    return (
        a,
        b,
        {
            "sha": rng.hexdigest()[:16],
            "train": 8192,
            "reserve": 1024,
            "height": np.median(xy[:8192, :, 2], axis=0).tolist(),
            "worst": float(max(errors)),
        },
    )


def metric(guess, truth):
    values = {}
    xy = (guess - truth) * 1000.0
    e = np.linalg.norm(xy, axis=-1)
    for i, key in enumerate(
        ["bowl", "bottle", "plate", "stove", "cabinet", "rack"][: e.shape[1]]
    ):
        values[key] = {
            "p": np.percentile(e[:, i], [25, 50, 90, 95, 99, 100]).round(4).tolist(),
            "within5": int((e[:, i] < 5).sum()),
            "bias": np.mean(xy[:, i], axis=0).round(4).tolist(),
        }
    return values


def fit(a, prepare=batches):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    x, y, stats = prepare(a.folder)
    model = Center(y.shape[1]).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0015, weight_decay=0.002, betas=(0.9, 0.98), fused=True
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=3e-5)
    cols = model.grid.flatten(2).transpose(-1, -2).unsqueeze(1)
    dev = torch.tensor([0.035, 0.022], device="cuda")
    n = stats["train"]
    a.out.mkdir(parents=True, exist_ok=False)
    trace = []
    begin = time.perf_counter()
    for step in range(1, a.steps + 1):
        idx = torch.randint(n, (a.batch,), device="cuda")
        truth = y[idx]
        target = (-0.5 * ((truth[:, :, None] - cols) / dev).square().sum(-1)).softmax(
            -1
        )
        frame = x[idx].float()
        frame = frame * (1 + 0.018 * torch.randn(a.batch, 1, 1, 3, device="cuda"))
        pred, score = model(frame)
        heat = -(target * score.log_softmax(-1)).sum(-1).mean()
        mm = (pred - truth) * 1000
        loc = F.smooth_l1_loss(mm, torch.zeros_like(mm), beta=2)
        loss = 0.1 * loc + heat
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 400 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                xy = (
                    torch.cat([model(chunk)[0] for chunk in x[n:].split(128)])
                    .cpu()
                    .numpy()
                )
                truth = y[n:].cpu().numpy()
            v = metric(xy, truth)
            model.train()
            assert np.isfinite(xy).all()
            trace.append({"step": step, "validation": v, "loss": float(loss.detach())})
            print(
                step,
                [t["p"][1] for t in v.values()],
                round(time.perf_counter() - begin, 2),
                flush=True,
            )
    torch.save(model.state_dict(), a.out / "model.pt")
    stats.update(
        params=sum(p.numel() for p in model.parameters()),
        seed=a.seed,
        steps=a.steps,
        batch=a.batch,
        trace=trace,
        digest=hashlib.sha256((a.out / "model.pt").read_bytes()).hexdigest()[:16],
    )
    (a.out / "fit.json").write_text(json.dumps(stats, indent=1, allow_nan=False) + "\n")
    np.savez(a.out / "error.npz", target=truth, values=xy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=Path("reachData"))
    p.add_argument("--steps", type=int, default=3200)
    p.add_argument("--batch", type=int, default=112)
    p.add_argument("--seed", type=int, default=17796)
    fit(p.parse_args())
