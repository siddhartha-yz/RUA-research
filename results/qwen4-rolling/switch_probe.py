"""Frozen-state crossover for the rolling expert. Features and checkpoints stay private."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from corpus import load
from evaluate import checkpoint
from experiment import noise_bank
from policy import K
from tail_data import DRAWS, SEEDS
from targets import inputs

ARMS = ("early", "full")
M = list(range(1, K + 1))


def examples(root):
    data = root / "prepared"
    _, meta, z = inputs(
        argparse.Namespace(
            data=data, source=root / "changed", features=root / "alternatives"
        )
    )
    ix = [
        i for i, row in enumerate(meta) if row["source_group"] not in ("train", "dev")
    ]
    g = [meta[i]["source"] for i in ix]
    assert len(ix) == 306 and len(set(g)) == 99
    # For each pair the camera, state, previous command and age match exactly.
    yield (
        "two_requests",
        g,
        [torch.as_tensor(z[k][ix], device="cuda") for k in ("h", "local", "age", "y")],
    )
    for group in ("test", "novel"):
        b = load(data, root / "embeddings", group, "cuda")
        assert torch.equal(b.local[:, 1, 0], b.local[:, 2, 0])
        assert torch.equal(b.age[:, 1, 0], b.age[:, 2, 0])
        yield (
            group,
            b.group,
            [b.c[:, 1:].float(), b.local[:, 1, 0], b.age[:, 1, 0], b.y[:, 1:, 0]],
        )


def run_path(net, h, local, age, noise, m, prior=None):
    """Make both orders with common noise. Even uncrossed runs use 19 calls."""
    n = len(local)
    h0 = h.transpose(0, 1).reshape(2 * n, 9, -1)
    h1 = h.flip(1).transpose(0, 1).reshape(2 * n, 9, -1)
    if prior is not None:
        # Identical prefix A in both branches. Final targets still C then B.
        h0 = prior.repeat(2, 1, 1)
    local = local.repeat(2, 1)
    age = age.repeat(2)
    noise = noise.repeat(2, 1, 1)
    buf = noise[:, :K]
    depth = torch.zeros(2 * n, device=h.device, dtype=torch.long)
    for j in range(2 * K - 1):
        current = h1 if j >= 2 * K - 1 - m else h0
        act, buf, depth = net.step(
            current, local, age, buf, depth, noise[:, K + j : K + j + 1]
        )
    # Return in order B then C by final condition, not by starting condition.
    b, c = act.chunk(2)
    return (c, b) if m else (b, c)


def products(ds, dx, dy):
    """Keep sufficient statistics only. Axis order is m, case, statistic."""

    def dot(x, y):
        return (x * y).sum(-1)

    return torch.stack(
        [
            torch.broadcast_to(z, ds.shape[:-1])
            for z in (
                dot(ds, dx),
                dot(dx, dx),
                dot(ds, dy),
                dot(dy, dy),
                dot(ds, ds),
                dot(ds - dy, ds - dy),
            )
        ],
        -1,
    )


def verify_call(net, h, local, age, noise, bc):
    """An independent single-order simulation using forward() and explicit shifts."""
    n = len(local)
    idx = torch.arange(n, device=h.device)
    buf = noise[:, :K]
    for i in range(2 * K - 1):
        progress = torch.arange(K - 1, -1, -1, device=h.device).clamp(max=i) / K
        v = net(
            h[idx, (i >= 2 * K - 1 - idx % K - 1).long()],
            local,
            age,
            buf,
            progress.expand(n, -1),
        )
        if i == 2 * K - 2:
            pred = net.control(buf[:, :1] + (1 - progress[0]) * v[:, :1])[:, 0]
            torch.testing.assert_close(pred, bc[idx % K, idx], rtol=2e-4, atol=2e-5)
        buf = torch.cat((buf[:, 1:] + v[:, 1:] / K, noise[:, K + i : K + i + 1]), dim=1)


def run_draw(net, z, draw, check, prior=None):
    c, local, age, y = z
    n = len(c)
    assert c.shape == (n, 2, 9, 2048) and y.shape == (n, 2, K, 7)
    h = net.project(c.flatten(0, 1)).reshape(n, 2, 9, -1)
    noise = noise_bank(n, "cuda", draw)
    yy = y.double()
    d = yy[:, 1, 0] - yy[:, 0, 0]
    bb, cc = run_path(net, h, local, age, noise, 0)
    ref = cc.double() - bb.double()
    paths = [run_path(net, h, local, age, noise, m, prior) for m in M]
    cb, bc = [torch.stack(items) for items in zip(*paths)]
    if check:
        verify_call(
            net,
            h if prior is None else torch.stack([prior, h[:, 1]], 1),
            local,
            age,
            noise,
            bc,
        )
        verify_call(
            net,
            h.flip(1) if prior is None else torch.stack([prior, h[:, 0]], 1),
            local,
            age,
            noise,
            cb,
        )
        matched = run_path(net, h, local, age, noise, 2 * K - 1)
        for left, right in zip((bb, cc), matched):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        # Identical contexts must never yield a condition difference.
        same = run_path(net, h[:, :1].expand_as(h), local, age, noise, 1)
        assert torch.equal(*same)
    ds = torch.cat((bc.double() - cb.double(), ref[None]), 0)
    return torch.stack(
        [products(ds[..., :k], ref[..., :k], d[..., :k]) for k in [7, 3]]
    )


def cluster_stats(s, groups):
    # s: arm x seed x channels x m x pair x statistic. Aggregate before publication.
    ids = sorted(set(groups))
    ix = np.array([ids.index(i) for i in groups])
    wins = (s[..., 2] > 0) + 0.5 * (s[..., 2] == 0)
    means = s.mean(1)[..., 2]
    meanwins = (means > 0) + 0.5 * (means == 0)
    return {
        "pairs": np.bincount(ix),
        "sums": np.stack(
            [s[..., ix == i, :].sum(-2) for i in range(len(ids))], axis=-2
        ),
        "byseed": np.stack([wins[..., ix == i].sum(-1) for i in range(len(ids))], -1),
        "pooled": np.stack(
            [meanwins[..., ix == i].sum(-1) for i in range(len(ids))], -1
        ),
    }


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=Path("."))
    ap.add_argument("--train", type=Path, default=Path("train_tail"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("Use CUDA with assertions enabled")
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    out = {}
    for group, ids, z in examples(a.features):
        arms = []
        for arm in ARMS:
            seeds = []
            for seed in SEEDS:
                path = a.train / arm / f"repair-{seed}" / "last.pt"
                net = checkpoint(path)
                s = torch.stack(
                    [run_draw(net, z, draw, draw == DRAWS[0]) for draw in DRAWS]
                ).mean(0)
                seeds.append(s.cpu().numpy())
                print(
                    group,
                    arm,
                    seed,
                    hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                    flush=True,
                )
            arms.append(np.stack(seeds))
        stats = cluster_stats(np.stack(arms), ids)
        out.update({f"{group}_{k}": v for k, v in stats.items()})
    np.savez_compressed(a.out, **out)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "numpy": np.__version__,
                "gpu": torch.cuda.get_device_name(),
                "peak_bytes": torch.cuda.max_memory_allocated(),
                "seconds": round(time.perf_counter() - start, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
