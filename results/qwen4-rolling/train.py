"""Train only a small continuous flow head using cached, frozen Qwen4 features."""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from corpus import load
from experiment import status_only, validation
from policy import LOCAL, Expert


def fit(args, train, dev, seed, variant):
    torch.manual_seed(seed)
    model = Expert().cuda()
    model.initialize(
        train.c.flatten(0, 1), train.local.reshape(-1, LOCAL), train.y, train.valid
    )
    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.03, betas=(0.9, 0.95), fused=True
    )
    model.train()
    book = {
        "variant": variant,
        "seed": seed,
        "steps": args.steps,
        "batch": args.batch,
        "peak_lr": args.lr,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train": len(train),
        "dev": len(dev),
        "history": [],
    }
    if hasattr(train, "supplement"):
        book["extra_batch"] = args.batch
        book["extra_type"] = train.arm
    directory = args.out / f"{variant}-{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    best = math.inf
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        lr = (
            args.lr
            * min(1, step / 70)
            * (0.1 + 0.9 * (1 + math.cos(math.pi * step / args.steps)) / 2)
        )
        optim.param_groups[0]["lr"] = lr
        x = train.sample(args.batch, correct=variant.endswith("repair"))
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = model.loss(*x)
            if hasattr(train, "supplement"):
                loss = 0.5 * (loss + train.supplement(model, args.batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        if step % args.check == 0 or step == args.steps:
            score = validation(model, dev)
            if not math.isfinite(score):
                raise ValueError("Non-finite loss")
            if score < best:
                torch.save(model.state_dict(), directory / "best.pt")
                best = score
                book["best_step"] = step
                book["best_dev"] = score
            book["history"].append(
                {
                    "step": step,
                    "batch_loss": round(float(loss.detach()), 6),
                    "dev": score,
                }
            )
            print(
                variant,
                seed,
                step,
                score,
                "best",
                best,
                "elapsed",
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    if getattr(args, "save_last", False):
        torch.save(model.state_dict(), directory / "last.pt")
    torch.cuda.synchronize()
    book["elapsed_s"] = round(time.perf_counter() - start, 3)
    book["torch_peak_allocated_mib"] = round(
        torch.cuda.max_memory_allocated() / (1024**2), 2
    )
    (directory / "training.json").write_text(json.dumps(book, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--features", type=Path, default=Path("embeddings"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--check", type=int, default=250)
    ap.add_argument("--lr", type=float, default=0.0006)
    ap.add_argument(
        "--variants",
        nargs="+",
        choices=["standard", "bit", "repair", "bit-repair"],
        default=["standard", "repair", "bit"],
    )
    ap.add_argument(
        "--seeds", type=int, nargs="+", default=[20261219, 20261220, 20261221]
    )
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("Use assertions")
    torch.backends.cuda.matmul.allow_tf32 = True
    train, dev = (load(args.data, args.features, s, "cuda") for s in ["train", "dev"])
    assert set(train.group).isdisjoint(dev.group)
    for variant in sorted(args.variants, key=lambda x: x.startswith("bit")):
        if variant.startswith("bit"):
            status_only(train)
            status_only(dev)
        for seed in args.seeds:
            torch.cuda.reset_peak_memory_stats()
            fit(args, train, dev, seed, variant)


if __name__ == "__main__":
    main()
