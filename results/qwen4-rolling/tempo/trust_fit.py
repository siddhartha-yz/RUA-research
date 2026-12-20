"""Fit an interruption value from terminal, single-change Monte Carlo returns.

No event flags or privileged coordinates are used as neural network inputs.
The small network has two auxiliary targets: next-command discrepancy and
whether the extra query changes the completion outcome in either direction.
No actor gradients, simulator queries or trajectory ranking at deployment.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from trust_gate import PIXELS, STATE, Gate, motion


class Utility(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.visual = nn.Linear(PIXELS, d)
        self.arm = nn.Linear(STATE, d)
        self.combine = nn.Linear(2 * d, d)
        self.deep = nn.Linear(d, d)
        self.out = nn.Linear(d, 3)
        self.noise = nn.Dropout(0.12)
        self.d = d

    def forward(self, im, state):
        left = self.visual(im).relu()
        right = self.arm(state).relu()
        x = self.combine(self.noise(torch.cat((left, right), -1))).relu()
        return self.out(self.deep(self.noise(x)).relu())

    def export(self):
        def value(t):
            return np.ascontiguousarray(t.detach().cpu().numpy())

        a, b = self.combine.weight.chunk(2, dim=1)
        return {
            "vision": value(self.visual.weight),
            "vbias": value(self.visual.bias),
            "motor": value(self.arm.weight),
            "mbias": value(self.arm.bias),
            "a": value(a),
            "b": value(b),
            "mixbias": value(self.combine.bias),
            "deep": value(self.deep.weight),
            "dbias": value(self.deep.bias),
            "output": value(self.out.weight),
            "obias": value(self.out.bias),
            "hidden": self.d,
        }


def inputs(cache):
    with np.load(cache) as z:
        images = z["images"]
        vectors = z["vectors"]
        delta = z["delta"]
        y = z["reward"]
        tune = z["tune"]
        clean = z["clean"]
    assert (
        np.isfinite(vectors).all() and np.isfinite(delta).all() and np.isfinite(y).all()
    )
    discrepancy = np.linalg.norm(delta, axis=-1).clip(max=1)
    assert len(y) == 8064 and tune.sum() == 896
    targets = np.stack([y, discrepancy, (np.abs(y) > 0.5).astype("f")], 1)
    return images, vectors, targets, tune, clean


def stats(pred, labels, threshold):
    d = pred >= threshold
    return {
        "n": len(d),
        "selected": int(d.sum()),
        "threshold": round(float(threshold), 6),
        "wins": int((labels[d] > 0.5).sum()),
        "losses": int((labels[d] < -0.5).sum()),
        "mean_return": round(float(labels[d].mean()), 6) if d.any() else None,
        "total_return": round(float(labels[d].sum()), 6),
    }


def train(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert a.fraction > 0 and a.fraction < 0.5
    device = "cuda"
    images, vectors, targets, tune, clean = inputs(a.data)
    train = np.flatnonzero(clean & ~tune)
    val = np.flatnonzero(clean & tune)
    assert len(val) > 100 and len(train) > 3000
    # Restrict calibration to clean, held-out candidate points. The
    # denominator here is candidate points, not ticks of future episodes.
    visual = np.empty((len(tune), PIXELS), "f")
    for i in range(0, len(tune), 192):
        visual[i : i + 192] = motion(images[i : i + 192])
    im, motor, labels, idx = (
        torch.as_tensor(t, device=device) for t in (visual, vectors, targets, train)
    )
    model = Utility(a.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02, fused=True)
    steps = a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=a.lr,
        total_steps=steps,
        pct_start=0.12,
        div_factor=8,
        final_div_factor=10,
    )
    scale = torch.tensor([1.0, 0.35, 0.18], device=device)
    history = []
    for j in range(1, steps + 1):
        sub = idx[torch.randint(len(idx), (a.batch,), device=device)]
        pred = model(im[sub], motor[sub])
        loss = (((pred - labels[sub]) ** 2).mean(0) * scale).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if j in (1, steps) or j % 100 == 0:
            with torch.no_grad():
                model.eval()
                est = model(im, motor).cpu().numpy()

                def mse(ids, est=est):
                    return np.round(
                        ((est[ids] - targets[ids]) ** 2).mean(0).astype("d"), 6
                    ).tolist()

                rec = {
                    "step": j,
                    "train": mse(train),
                    "tune": mse(val),
                    "elapsed_s": round(time.monotonic() - start, 4),
                }
                print(rec, flush=True)
                history.append(rec)
                model.train()
    model.eval()
    params = model.export()
    blind = model(torch.zeros_like(im), motor).detach().cpu().numpy()
    detail = {}
    result = {
        "history": history,
        "n_train": len(train),
        "n_val": len(val),
        "steps": steps,
        "params": sum(p.numel() for p in model.parameters()),
        "batch": a.batch,
        "lr": a.lr,
        "fraction": a.fraction,
        "seed": a.seed,
        "width": a.width,
    }
    for mode, logits in (
        ("value", est[:, 0]),
        ("gap", est[:, 1]),
        ("blind", blind[:, 0]),
    ):
        threshold = float(np.quantile(logits[val], 1 - a.fraction))
        params["cut_" + mode] = threshold
        detail[mode] = stats(logits[val], targets[val, 0], threshold)
    result["held_out"] = detail
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / "probe.npz"
    np.savez(path, **params)
    for mode in ("value", "gap", "blind"):
        gate = Gate(path, mode)
        idx = val[:128]
        values = gate.score(images[idx], vectors[idx])
        np.testing.assert_allclose(
            values, (blind if mode == "blind" else est)[idx], atol=1e-5, rtol=1e-5
        )
        for i in idx:
            _, value = gate(images[i], vectors[i])
            assert (
                abs(
                    value
                    - float(
                        (blind if mode == "blind" else est)[
                            i, 1 if mode == "gap" else 0
                        ]
                    )
                )
                < 2e-5
            )
    result["digest"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    (a.out / "fit.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(result["digest"], detail, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=70381)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--fraction", type=float, default=0.1)
    train(p.parse_args())
