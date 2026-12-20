"""Matched supervised updates of a single existing flow expert. Train split only."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from coverage_run import get_model

K = 10
BATCH = 64
STEPS = 600
RATES = [0, 0, 0, 0, 1, 1, 2, 3, 4, 5]


def read(p):
    return json.loads(p.read_bytes())


def assemble(a):
    train = {
        r["i"] for r in read(a.base / "input/pairs.json") if r["division"] == "train"
    }
    assert train == set(range(100, 119))
    manifest = sorted(a.packets.glob("*.json"))
    refs = [read(p) for p in manifest]
    assert len(manifest) == 239 and all(x["i"] in train for x in refs)
    xlist = []
    markers = []
    checks = []
    valid_names = set()
    for p in manifest:
        item = read(p)
        assert p.stem == f"{item['i']:03d}-{item['group']}-{item['k']:03d}"
        if not item["accepted"]:
            continue
        assert all(item["result"][k] for k in ["first", "second", "lift"])
        is_norm = item["group"] == "nominal"
        if not is_norm:
            assert read(a.audit / p.name) == item
        f = a.coded / (p.stem + ".npz")
        with np.load(f, allow_pickle=False) as z:
            y = z["label"].astype(np.float32)
            x = z["local"].astype(np.float32)
            h = z["h"].astype(np.float32)
            slots = z["slots"].copy()
            if is_norm:
                assert slots[0] == 0
            else:
                assert 0 < slots[0] < 10
            assert np.all(np.diff(slots) > 0) and not np.any(np.isnan(y))
            assert (
                h.shape == (6, 9, 2048) and x.shape == (6, 19) and y.shape == (6, 10, 7)
            )
            assert (
                np.isfinite(x).all()
                and np.isfinite(h).all()
                and np.max(np.abs(y)) <= 1.0
            )
            for j, key in enumerate(z["images"]):
                checks.append((str(key), int(item["i"]), h[j]))
        markers.append(is_norm)
        xlist.append((h, x, y))
        valid_names.add(f.name)
    assert valid_names == {f.name for f in a.coded.glob("*.npz")}
    unique = {}
    for key, i, h in checks:
        if (key, i) in unique:
            np.testing.assert_array_equal(unique[key, i], h)
        unique[key, i] = h
    flag = np.asarray(markers)
    bank = [
        torch.as_tensor(np.stack(v), device="cuda") for v in zip(*xlist, strict=True)
    ]
    subsets = [
        torch.as_tensor(np.flatnonzero(flag == f), device="cuda") for f in (True, False)
    ]
    assert all(len(group) > 0 for group in subsets)
    report = {
        "nominal": int(flag.sum()),
        "synthetic": int((~flag).sum()),
        "visits": len(checks),
        "images_in_context": len(unique),
    }
    return bank, subsets, report


def evalon(net, bank, subsets):
    h, x, y = bank
    rng = torch.Generator(device="cuda").manual_seed(9112)
    with torch.inference_mode():
        allpred = []
        for start in range(0, len(h), 32):
            block = h[start : start + 32, 0]
            noise = torch.randn(len(block), 10, 7, device="cuda", generator=rng)
            allpred.append(
                net.full(
                    net.project(block),
                    x[start : start + 32, 0],
                    torch.zeros(len(block), device="cuda"),
                    noise,
                )
            )
        pred = torch.cat(allpred)
        err = (pred - y[:, 0]).square().mean((-1, -2))
        return [round(float(err[idx].mean()), 6) for idx in subsets]


def fit(a, bank, groups, mode, info):
    seed = a.seed
    torch.manual_seed(seed)
    net = get_model(a.base / "fit", "w8")
    net.train()
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert params == 9490951
    result = {
        "mode": mode,
        "seed": seed,
        "steps": STEPS,
        "batch": BATCH,
        "params": params,
        **info,
        "history": [],
    }
    result["before"] = evalon(net, bank, groups)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=8e-5, betas=(0.9, 0.95), weight_decay=0.03, fused=True
    )
    rng = torch.Generator(device="cuda").manual_seed(seed + 8274)
    slot_tab = torch.tensor(RATES, device="cuda")
    mask = torch.ones(BATCH, K, device="cuda")
    age = torch.zeros(BATCH, device="cuda")
    losses = []
    torch.cuda.synchronize()
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, STEPS + 1):
        scale = min(1.0, step / 30.0) * (
            0.15 + 0.85 * (1 + math.cos(math.pi * step / STEPS)) / 2.0
        )
        optimizer.param_groups[0]["lr"] = 8e-5 * scale
        # Keep the same minibatch random stream and noise in both treatments.
        draws = torch.rand(2, BATCH, device="cuda", generator=rng)
        normal, recovery = [idx[(draws[0] * idx.numel()).long()] for idx in groups]
        traj = normal.clone()
        if mode == "mixed":
            traj[16:] = recovery[16:]
        slots = slot_tab[(draws[1] * 10).long()]
        h, x, y = [item[traj, slots] for item in bank]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = net.loss(h, x, age, y, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.detach())
        if step % 100 == 0:
            meanval = float(torch.stack(losses).mean())
            assert math.isfinite(meanval)
            result["history"].append(round(meanval, 6))
            print(mode, step, meanval, flush=True)
            losses.clear()
    torch.cuda.synchronize()
    result["seconds"] = round(time.perf_counter() - begin, 4)
    result["mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    net.eval()
    result["after"] = evalon(net, bank, groups)
    file = a.dest / (mode + ".pt")
    tmp = file.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(file)
    file.with_suffix(".json").write_text(json.dumps(result, allow_nan=False))
    print(result, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    for k in ("base", "packets", "coded", "audit", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=20261220)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    a.dest.mkdir(parents=True, exist_ok=False)
    bank, groups, info = assemble(a)
    print(info, flush=True)
    for m in ["clean", "mixed"]:
        fit(a, bank, groups, m, info)
