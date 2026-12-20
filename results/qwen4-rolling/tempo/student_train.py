"""Supervise executed teacher commands. Before a destination is known, use only the shared pickup and short holds."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scene import NEUTRAL
from student import GAIN, LENGTH, OBJECT, SIZE, Policy, known, proprio


def read(f):
    return json.loads(f.read_bytes())


def sources(a):
    records = []
    ids = []
    alternate = 0
    for name, start, n in (("teach", 50, a.nominal), ("jitter", 200, a.jitter)):
        for i in range(start, start + n):
            hashes = []
            path = None
            if a.rack != "teacher":
                for route in sorted(
                    (a.root / a.routes / f"{i:05d}").glob("[0-9].json")
                ):
                    r = read(route)
                    assert r["i"] == i and r["upright"] and r["render"]
                    if r["success"] and r["index"] < a.route_limit:
                        assert path is None
                        path = route.with_suffix(".npz")
                        branch = r
            cabinet_demo = read(a.root / name / f"{i:05d}/4.json")["success"]
            if (
                a.intersection
                and not read(a.root / name / f"{i:05d}/3.json")["success"]
            ):
                path = None
            if cabinet_demo and a.rack != "teacher":
                assert (a.root / a.routes / f"{i:05d}/0.json").exists()
            for y in range(5):
                f = a.root / name / f"{i:05d}/{y}.json"
                r = read(f)
                assert r["idx"] == i and r["label"] == y and r["chunk"] == 5
                hashes.append((r["initial"], r["start"], r["image"]))
                if y == 3 and a.rack == "route":
                    if path is not None:
                        assert cabinet_demo
                        with (
                            np.load(path) as b,
                            np.load(f.parent / "4.npz") as original,
                        ):
                            k = branch["fork"]
                            assert np.array_equal(b["init"], original["init"])
                            for key in ("states", "hand", "actions", "rgb"):
                                j = k + int(key != "actions")
                                assert np.array_equal(b[key][:j], original[key][:j]), (
                                    key,
                                    i,
                                )
                        records.append((path, y, branch["steps"]))
                        alternate += 1
                    continue
                if y == 3 and a.rack == "matched" and path is None:
                    continue
                if y == 4 and a.rack != "teacher" and path is None and a.only_pairs:
                    continue
                if r["success"]:
                    assert r["stable"][y] == r["steps"]
                    records.append((f.with_suffix(".npz"), y, r["steps"]))
            assert len(set(hashes)) == 1
            ids.append(hashes[0][0])
    assert len(set(ids)) == len(ids)
    return records, alternate


def data(a):
    rows, alternate = sources(a)
    total = sum(n for _, _, n in rows)
    pixels = torch.empty((total, 2, 128, 128, 3), dtype=torch.uint8, device="cuda")
    all_ = []
    left = 0
    for f, y, n in rows:
        with np.load(f) as z:
            if "plans" in z:
                assert np.array_equal(z["actions"], z["plans"].reshape(-1, 7)[:n])
            else:
                assert y == 3 and a.rack == "route"
            image = z["rgb"]
            pixels[left : left + n].copy_(torch.from_numpy(image))
            hand = z["hand"]
            act = z["actions"].astype("f")
            traj = z["states"][:-1]
            flags = z["checks"]
            assert np.isfinite(traj).all() and np.isfinite(act).all()
        obj = int(y >= 3)
        assert flags[-1, 9 + y]
        xyz = np.concatenate((traj[:, 10:13], traj[:, 24:27], traj[:, 31:34]), axis=-1)
        xyz = (xyz - OBJECT) / SIZE
        x = proprio(
            hand, np.vstack((hand[0], hand[:-1])), np.vstack((NEUTRAL, act[:-1]))
        )
        frame = np.arange(n)
        ind = frame[:, None] + np.arange(LENGTH)
        grip = act[:, 6] > 0
        norm = np.c_[act[:, :6] / GAIN, grip]
        lookup = ind.clip(0, n - 1)
        # Pickup is defined on physical progress, not a language length.
        lifted = flags[:, 2 + obj]
        hold = int(np.flatnonzero(lifted)[0]) + 1
        assert grip[hold - 1] and hold < n
        c = np.tile(known(y), (n, 1))
        phase = np.stack((flags[:, obj], lifted, grip), axis=1)
        item = {
            "x": x,
            "c": c,
            "action": norm[lookup],
            "mask": ind < n,
            "xyz": xyz,
            "phase": phase,
            "until": hold - frame,
            "early": (frame < hold + 4),
        }
        all_.append(item)
        left += n
    meta = {
        "samples": total,
        "episodes": len(rows),
        "alternate": alternate,
        "rack": a.rack,
        "intersection": a.intersection,
        "only_pairs": a.only_pairs,
        "route_limit": a.route_limit,
        "labels": np.bincount([y for _, y, _ in rows], minlength=5).tolist(),
    }
    out = {
        k: torch.as_tensor(
            np.concatenate([z[k] for z in all_]), dtype=torch.float32, device="cuda"
        )
        for k in all_[0]
    }
    out["pixels"] = pixels
    out["early_index"] = torch.where(out["early"] > 0)[0]
    return out, meta


def loss(net, z, b, masked):
    u = torch.randint(len(z["x"]), (b,), device="cuda")
    n = round(b * masked)
    early = z["early_index"]
    u[:n] = early[torch.randint(len(early), (n,), device="cuda")]
    mask = z["mask"][u]
    label = z["action"][u]
    x = z["x"][u]
    cond = z["c"][u]
    xyz = z["xyz"][u].clamp(-6, 6)
    phase = z["phase"][u]
    im = z["pixels"][u]
    cond[:n, 2:] = 0.0
    # When destination evidence is absent, stop imitating after pickup.
    # The unresolved examples do not see future destination-specific motion.
    # Maintain the grasp if the demonstration already reached lift height.
    stop = torch.arange(LENGTH, device="cuda")[None, :] >= z["until"][u[:n], None]
    label[:n, :, :6].masked_fill_(stop[:, :, None], 0.0)
    label[:n, :, 6].masked_fill_(stop, 1.0)
    dx = torch.rand(b, 1, device="cuda") < 0.22
    x[:, 9:18].masked_fill_(dx, 0.0)
    x[:, 18:].masked_fill_(torch.rand(b, 1, device="cuda") < 0.35, 0.0)
    x[:, :9] += torch.randn_like(x[:, :9]) * 0.005
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, coords, flag = net(im, x, cond)
    pred = pred.float()
    time_weight = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.8, 0.7, 0.55, 0.4], device="cuda")
    w = mask * time_weight
    move = F.smooth_l1_loss(pred[:, :, :6], label[:, :, :6], beta=0.2, reduction="none")
    move = move[:, :, :3].mean(2) + 0.35 * move[:, :, 3:].mean(2)
    grip = F.binary_cross_entropy_with_logits(
        pred[:, :, 6], label[:, :, 6], reduction="none"
    )
    geom = F.smooth_l1_loss(coords.float(), xyz, beta=0.1)
    aux = F.binary_cross_entropy_with_logits(flag.float(), phase)
    e = torch.stack(((move * w).mean(), (grip * w).mean(), geom, aux))
    return e @ torch.tensor([1.0, 0.35, 0.8, 0.05], device="cuda"), e.detach()


def train(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    a.dest.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    z, meta = data(a)
    model = (
        Policy(a.width, a.blocks)
        .to(device="cuda", memory_format=torch.channels_last)
        .train()
    )
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=a.lr, betas=(0.9, 0.96), weight_decay=0.001, fused=True
    )
    params = sum(w.numel() for w in model.parameters())
    meta.update(
        params=params,
        width=a.width,
        blocks=a.blocks,
        lr=a.lr,
        bs=a.bs,
        seed=a.seed,
        steps=a.steps,
        masked=a.masked,
        nominal=a.nominal,
        jitter=a.jitter,
    )
    print(meta, "load", time.monotonic() - start, flush=True)
    names = ["move", "grip", "position", "contact"]
    ticks = []
    updates = []
    start = time.monotonic()
    for j in range(1, a.steps + 1):
        scale = min(1.0, j / 200) * (
            0.05 + 0.95 * (1 + math.cos(math.pi * (j - 1) / a.steps)) * 0.5
        )
        optimizer.param_groups[0]["lr"] = scale * a.lr
        optimizer.zero_grad(set_to_none=True)
        objective, detail = loss(model, z, a.bs, a.masked)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if j % 5 == 0:
            with torch.no_grad():
                tau = max(0.05, 5.0 / j)
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    [p.detach() for p in model.parameters()],
                    tau,
                )
                for k, v in zip(ema.buffers(), model.buffers(), strict=True):
                    if k.is_floating_point():
                        k.lerp_(v, tau)
                    else:
                        k.copy_(v)
        ticks.append(detail)
        if j % 100 == 0 or j == a.steps:
            metrics = torch.stack(ticks).mean(0).tolist()
            assert all(math.isfinite(v) for v in metrics)
            row = dict(
                step=j,
                **dict(zip(names, metrics, strict=True)),
                secs=round(time.monotonic() - start, 3),
                mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            )
            print(json.dumps(row), flush=True)
            ticks = []
            updates.append(row)
        if j in {500, 1000, a.steps // 2, a.steps}:
            file = a.dest / f"{j}.pt"
            temp = file.with_suffix(".tmp")
            torch.save(ema.state_dict(), temp)
            temp.replace(file)
            (a.dest / "fit.json").write_text(
                json.dumps(dict(**meta, history=updates), allow_nan=False)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--nominal", type=int, default=32)
    p.add_argument("--jitter", type=int, default=56)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--seed", type=int, default=63195)
    p.add_argument("--steps", type=int, default=6500)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--masked", type=float, default=0.32)
    p.add_argument("--rack", choices=["teacher", "route", "matched"], default="teacher")
    p.add_argument("--routes", default="routes")
    p.add_argument("--route-limit", type=int, default=3)
    p.add_argument("--only-pairs", action="store_true")
    p.add_argument("--intersection", action="store_true")
    train(p.parse_args())
