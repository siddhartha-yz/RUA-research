"""Split the feedback of a translation command into its length and direction."""

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate import checkpoint
from experiment import noise_bank
from grip_actions import SEEDS
from grip_cross import collect
from grip_noise import EXTRA, B, milk, rollout


def components(base, alternative):
    a, b = base[..., 9:12], alternative[..., 9:12]
    assert torch.equal(base[..., :9], alternative[..., :9]) and torch.equal(
        base[..., 12:], alternative[..., 12:]
    )
    mask = (a != b).any(-1, keepdim=True)
    len_a = a.norm(dim=-1, keepdim=True)
    len_b = b.norm(dim=-1, keepdim=True)
    assert bool((len_a[mask] > 0).all() and (len_b[mask] > 0).all())
    direction = base.clone()
    direction[..., 9:12] = torch.where(mask, b * len_a / len_b.clamp_min(1e-9), a)
    size = base.clone()
    size[..., 9:12] = torch.where(mask, a * len_b / len_a.clamp_min(1e-9), a)
    assert torch.allclose(size[..., 9:12].norm(dim=-1, keepdim=True), len_b, atol=1e-6)
    assert torch.allclose(
        direction[..., 9:12].norm(dim=-1, keepdim=True), len_a, atol=1e-6
    )
    last = base.clone()
    last[:, -1] = alternative[:, -1]
    early = alternative.clone()
    early[:, -1] = base[:, -1]
    return torch.stack(
        [base, direction, size, alternative, last, early], dim=1
    ).flatten(0, 1)


def groups(a):
    ids, h, x = collect(a)
    cids = ids[0::4, :3]
    assert np.array_equal(cids, ids[1::4, :3])
    assert torch.equal(h[0::4], h[1::4])
    context = h[0::4].repeat_interleave(6, dim=0)
    data = components(x[0::4], x[1::4])
    mids, mh, mx = milk(a)
    assert torch.equal(mh[0::4], mh[2::4])
    return [
        (cids, context, data),
        (
            mids[::4, 0],
            mh[0::4].repeat_interleave(6, dim=0),
            components(mx[::4], mx[2::4]),
        ),
    ]


@torch.inference_mode()
def main(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = torch.cat([noise_bank(1, "cuda", seed) for seed in EXTRA])
    results = {"seeds": SEEDS, "noise": EXTRA}
    with np.load(a.check, allow_pickle=False) as za:
        for name, (ids, h, x) in zip(("cross", "milk"), groups(a), strict=True):
            buf = []
            for seed in SEEDS:
                net = checkpoint(a.models / f"repair-{seed}/last.pt")
                proj = net.project(h.flatten(0, 1)).reshape(len(x), x.shape[1], 9, -1)
                vals = [
                    rollout(net, proj, x, draws).cpu().numpy()
                    for draws in bank.split(B)
                ]
                buf.append(np.concatenate(vals, axis=1))
            p = np.stack(buf).reshape(3, len(ids), 6, len(EXTRA))
            pure = za[name].reshape(3, len(ids), 4, len(EXTRA))
            diff = np.abs(
                p[:, :, [0, 3]] - pure[:, :, [0, 1 if name == "cross" else 2]]
            )
            assert np.isfinite(p).all()
            print(
                name,
                "max discrepancy",
                diff.max(),
                "open",
                np.round((p < 0).mean((0, 1, 3)), 4),
                flush=True,
            )
            if name == "milk":
                print(np.round((p < 0).mean((0, 3)), 4))
            results[name] = p
            results[name + "_ids"] = ids
            results[name + "_max_error"] = float(diff.max())
    with a.out.open("xb") as f:
        np.savez_compressed(f, **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for ky in (
        "inp",
        "frames",
        "match",
        "capture",
        "past",
        "live",
        "models",
        "out",
        "check",
    ):
        p.add_argument("--" + ky, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
