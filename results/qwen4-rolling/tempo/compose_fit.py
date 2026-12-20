"""Imitation only. Identical training samples, batches and loss in every coordinate system."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from compose_map import (
    MODES,
    OBJECTS,
    SITES,
    VARIANTS,
    Motion,
    calibration,
    features,
    invert,
    normalize,
)
from student import LENGTH


def training(d, stats, variant, mode):
    frame = d["index"]
    anchor = frame - d["lift"]
    onset = np.flatnonzero(frame == d["lift"])
    ids = np.flatnonzero(anchor >= 0)
    n = len(ids)
    episode = d["episode"][ids]
    beg = onset[episode]
    assert np.array_equal(beg, ids - anchor[ids])
    goal = d["goal"][ids]
    obj, dest = OBJECTS[goal], SITES[goal]
    future = ids[:, None] + np.arange(LENGTH)
    end = ids - frame[ids] + d["total"][ids]
    yes = future < end[:, None]
    actions = d["actions"][np.minimum(future, end[:, None] - 1)]
    assert (
        d["episode"][future[yes]] == np.broadcast_to(episode[:, None], yes.shape)[yes]
    ).all()
    origin = d["hand"][beg]
    tray = d["plate"][beg]
    # Matched per-grasp jitter independent of each label. Keep orientation
    # tied to its originally inferred pickup frame as in the runtime decoder.
    jitter = np.random.default_rng(73100).normal(0.0, 0.004, (len(onset), 2))
    tray[:, :2] += jitter[episode]
    x, rot = features(
        obj,
        dest,
        origin,
        tray,
        d["hand"][ids],
        d["motion"][ids],
        d["prior"][ids],
        stats,
        variant,
        mode,
    )
    y = normalize(actions, rot)
    np.testing.assert_allclose(
        invert(y, rot),
        np.concatenate([actions[:, :, :6].clip(-1, 1), np.sign(actions[:, :, 6:])], -1),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    z = [torch.as_tensor(v, device="cuda", dtype=torch.float32) for v in [x, y, yes]]
    assert len(z[0]) == n
    return z


def train(z, a, seed, variant, stats):
    torch.manual_seed(seed)
    x, y, mask = z
    model = Motion().to("cuda")
    optim = torch.optim.AdamW(
        model.parameters(), lr=0.0012, weight_decay=0.002, betas=(0.9, 0.97), fused=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, a.steps, eta_min=0.00006
    )
    time_weight = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.8, 0.7, 0.55, 0.4], device="cuda")
    trace = []
    start = time.perf_counter()
    total = torch.zeros(3, device="cuda")
    for i in range(a.steps):
        idx = torch.randint(len(x), (a.batch,), device="cuda")
        w = mask[idx] * time_weight
        u = x[idx]
        u[:, :3] += torch.randn_like(u[:, :3]) * 0.015
        u[:, 3:6] += torch.randn_like(u[:, 3:6]) * 0.008
        # At hand-off the incoming trajectory can have decelerated or
        # stopped. Do not assume teacher velocities at the first action.
        u[:, 6:12].masked_fill_(torch.rand(a.batch, 1, device="cuda") < 0.20, 0.0)
        u[:, 16:19].masked_fill_(torch.rand(a.batch, 1, device="cuda") < 0.35, 0.0)
        expected = y[idx]
        pred = model(u)
        move = F.smooth_l1_loss(
            pred[:, :, :6], expected[:, :, :6], beta=0.2, reduction="none"
        )
        grip = F.binary_cross_entropy_with_logits(
            pred[:, :, 6], expected[:, :, 6], reduction="none"
        )
        e = torch.stack(
            [
                (move[:, :, :3].mean(2) * w).mean(),
                (move[:, :, 3:].mean(2) * w).mean(),
                (grip * w).mean(),
            ]
        )
        total += e.detach()
        loss = e[0] + 0.35 * e[1] + 0.35 * e[2]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        scheduler.step()
        if not (i + 1) % 400:
            row = list(map(float, (total / 400).cpu().numpy()))
            assert np.isfinite(row).all()
            trace.append(
                {"step": i + 1, "motion": row[0], "rotation": row[1], "grip": row[2]}
            )
            total.zero_()
    assert trace[-1]["step"] == a.steps
    target = a.out / (variant + "-" + str(seed))
    target.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), target / "final.pt")
    cfg = {
        "params": sum(p.numel() for p in model.parameters()),
        "seed": seed,
        "n": len(x),
        "episodes": 2632,
        "geometry": stats if variant != "factored" else None,
        "variant": variant,
        "mode": a.mode,
        "batch": a.batch,
        "steps": a.steps,
        "digest": hashlib.sha256((target / "final.pt").read_bytes()).hexdigest()[:16],
        "trace": trace,
    }
    (target / "fit.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(
        variant,
        seed,
        len(x),
        cfg["digest"],
        trace[-1],
        round(time.perf_counter() - start, 2),
        flush=True,
    )


def main(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    with np.load(a.data) as z:
        d = dict(z)
    assert len(d["actions"]) == 287812 and d["episode"][-1] == 2631
    stats = calibration(d)
    print(json.dumps(stats))
    for v in a.variant:
        z = training(d, stats, v, a.mode)
        for seed in a.seeds:
            train(z, a, seed, v, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seeds", type=int, nargs="+", default=[3107, 4276])
    p.add_argument("--variant", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--mode", choices=MODES, default="calibrated")
    main(p.parse_args())
