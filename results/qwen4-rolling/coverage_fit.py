"""Only widen the existing action head or continue its optimizer for 6k more steps."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from corpus import load
from experiment import validation
from policy import LOCAL, Expert, K
from tail_data import SEEDS, Sample, timelines
from tail_train import check_sample

BATCH = 128
ENDS = (2000, 8000)
WIDTHS = (160, 512)


def lr_at(step):
    # Preserve the entire original 2,000-step run, including its learning rates.
    return (
        0.0006
        * min(1, step / 70)
        * (0.1 + 0.9 * (1 + math.cos(math.pi * min(2000, step) / 2000)) / 2)
    )


def dump(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def audit(bank, seed, states, folder, sampler=None):
    """Replay CUDA draws off the optimizer clock. Check both RNG states every 250 steps."""
    device = bank.lengths.device
    main = torch.Generator(device=device).manual_seed(seed)
    offsets = torch.Generator(device=device).manual_seed(93200 + seed)
    size = len(bank.early)
    used = []
    for chunk in range(len(states) - 1):
        assert torch.equal(main.get_state(), states[chunk][0])
        assert torch.equal(offsets.get_state(), states[chunk][1])
        for _ in range(250):
            index = torch.randint(
                0, size * 3 * K, (BATCH,), device=device, generator=main
            )
            u, v = torch.rand(2, BATCH, generator=offsets, device=device)
            # Same shapes, order and dtypes as policy.Expert.loss.
            torch.randn((BATCH, K, 7), device=device, generator=main)
            torch.rand(BATCH, 1, device=device, generator=main)
            torch.randint(0, K, (BATCH, 1), device=device, generator=main)
            roll = torch.rand(BATCH, 1, 1, device=device, generator=main)
            used.append((index, u, v, roll[:, 0, 0]))
    assert torch.equal(main.get_state(), states[-1][0])
    assert torch.equal(offsets.get_state(), states[-1][1])
    idx, u, v, roll = [torch.stack(t) for t in zip(*used, strict=True)]
    f, slot, early = idx // (3 * K), idx // K % 3, idx % K
    b = (slot - 1).clamp_min(0)
    relative = torch.where(
        (slot > 0) & (v < 1), (u * (bank.lengths[f, b] - K + 1)).long(), early
    )
    repaired = (slot == 2) & (relative < 3) & (roll < 0.25)
    if sampler is not None:
        relative, repaired = sampler.verify(f, slot, relative, repaired, v, roll)
    for step in ENDS:
        if step > len(f):
            continue
        values = [
            t[:step].flatten().cpu().numpy() for t in (f, slot, relative, repaired)
        ]
        family, kind, when, modified = values
        counts = np.zeros((size, 4, 171), dtype=np.int32)
        np.add.at(counts, (family, kind, when), 1)
        np.add.at(counts, (family[modified], 3, when[modified]), 1)
        assert counts[:, :3].sum() == step * BATCH
        np.savez_compressed(
            folder / f"sample_{step}.npz", counts=counts, keys=np.array(bank.early.keys)
        )


def train(bank, dev, width, seed, out, archive, sampler=None, shared_norm=None):
    train = Sample(bank, "full", seed) if sampler is None else sampler
    tag = f"w{width}" if sampler is None else sampler.tag
    if shared_norm is not None:
        assert width == 160 and sampler is archive is None
        assert len(shared_norm) == 453 and len(train) == 19
        tag = "focus"
    folder = out / f"{tag}_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    model = Expert(dim=width).cuda()
    norm = train if shared_norm is None else shared_norm
    model.initialize(
        norm.c.flatten(0, 1), norm.local.reshape(-1, LOCAL), norm.y, norm.valid
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0006, weight_decay=0.03, betas=(0.9, 0.95), fused=True
    )
    model.train()
    states = [(torch.cuda.get_rng_state(), train.rng.get_state())]
    report = {
        "variant": tag,
        "width": width,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "pairs": len(train),
        "batch": BATCH,
        "checks": [],
    }
    assert report["parameters"] == {160: 1163687, 512: 9490951}[width] and len(
        train
    ) == (453 if shared_norm is None else 19)
    print("start", width, seed, flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = []
    for step in range(1, (ENDS[-1] if sampler is None else ENDS[0]) + 1):
        opt.param_groups[0]["lr"] = lr_at(step)
        x = train.sample(BATCH, correct=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = model.loss(*x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
        if step % 250 == 0:
            dev_score = validation(model, dev)
            assert math.isfinite(dev_score)
            avg = float(torch.stack(losses).mean())
            losses.clear()
            states.append((torch.cuda.get_rng_state(), train.rng.get_state()))
            log = {
                "step": step,
                "dev": dev_score,
                "last_loss": round(float(loss.detach()), 6),
                "avg_loss": avg,
                "seconds": round(time.perf_counter() - start, 4),
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
            }
            report["checks"].append(log)
            print(
                width,
                seed,
                step,
                round(dev_score, 6),
                round(avg, 6),
                log["seconds"],
                flush=True,
            )
        if step in ENDS:
            if (
                step == 2000
                and width == 160
                and sampler is None
                and shared_norm is None
            ):
                original = archive / f"repair-{seed}"
                ref = torch.load(
                    original / "last.pt", map_location="cpu", weights_only=True
                )
                delta = max(
                    float(torch.abs(t.cpu() - ref[k]).max())
                    for k, t in model.state_dict().items()
                )
                history = json.loads((original / "training.json").read_text())[
                    "history"
                ]
                exact = all(
                    x["dev"] == y["dev"] and x["last_loss"] == y["batch_loss"]
                    for x, y in zip(report["checks"], history, strict=True)
                )
                report["reproduction"] = {
                    "weights_max_abs": delta,
                    "losses_equal": exact,
                }
                print("replica", seed, delta, exact, flush=True)
            torch.save(model.state_dict(), folder / f"{step}.pt")
            dump(folder / f"through_{step}.json", report)
    audit(bank, seed, states, folder, sampler)
    dump(folder / "done.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("data", "features", "pack", "tail", "archive", "out"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--widths", type=int, nargs="+", choices=WIDTHS, default=WIDTHS)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = load(a.data, a.features, "dev", "cuda")
    bank = timelines(a, "train")
    check_sample(bank)
    assert set(bank.early.group).isdisjoint(dev.group)
    for seed in a.seeds:
        for width in a.widths:
            train(bank, dev, width, seed, a.out, a.archive)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
