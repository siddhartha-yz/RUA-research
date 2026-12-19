"""Change the delimiter and the eight vision-region rows separately.
No substituted row is a zero vector or comes from a different camera input.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import checkpoint
from experiment import noise_bank
from grip_actions import SEEDS, batch
from grip_noise import EXTRA, B, rollout

MASKS = (0, 1, 510, 511, *(1 << i for i in range(1, 9)))


@torch.inference_mode()
def main(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    ids, h, x = batch(a.inp, a.frames, a.capture, True)
    rows = [
        r
        for r in json.loads((a.inp / "pairs.json").read_text())
        if r["suite"] == "libero_object"
    ]
    assert len(rows) == 23
    which = np.flatnonzero(np.isin(ids[:, 0], [r["i"] for r in rows]))
    first, alt = which[::2], which[1::2]
    keys = np.array([[r["i"], s, t] for r in rows for s in range(2) for t in (0, 2)])
    assert np.array_equal(ids[first], keys) and np.array_equal(
        ids[alt], keys + [0, 0, 1]
    )
    assert torch.equal(x[first], x[alt])
    gap = torch.ne(h[first], h[alt]).any(-1)
    ticks = {r["i"]: r["ticks"] for r in rows}
    for j, (i, side, t) in enumerate(keys):
        tick = ticks[i][side]
        changed = torch.arange(11, device=h.device) >= 10 - tick
        assert torch.equal(gap[j], changed[:, None].expand(-1, 9)), (i, side, t)
    mask = torch.tensor(
        [[bool(m & (1 << k)) for k in range(9)] for m in MASKS], device=h.device
    )
    patched = torch.where(
        mask[None, :, None, :, None], h[alt, None], h[first, None]
    ).flatten(0, 1)
    local = x[first].repeat_interleave(len(MASKS), dim=0)
    assert torch.equal(patched[:: len(MASKS)], h[first])
    assert torch.equal(patched[3 :: len(MASKS)], h[alt])
    bank = torch.cat([noise_bank(1, "cuda", seed) for seed in EXTRA])
    vals = []
    for seed in SEEDS:
        net = checkpoint(a.models / f"repair-{seed}/last.pt")
        proj = net.project(patched.flatten(0, 1)).reshape(len(patched), 11, 9, -1)
        parts = [
            rollout(net, proj, local, draws).cpu().numpy() for draws in bank.split(B)
        ]
        vals.append(np.concatenate(parts, axis=-1))
        print(seed, round(time.monotonic() - start, 2), flush=True)
    result = np.stack(vals).reshape(3, len(keys), len(MASKS), len(EXTRA))
    assert np.isfinite(result).all()
    with np.load(a.check, allow_pickle=False) as z:
        assert (
            np.array_equal(z["ids"], ids)
            and np.array_equal(z["seeds"], SEEDS)
            and np.array_equal(z["noise"], EXTRA)
        )
        ref = z["roll"][:, which].reshape(3, len(keys), 2, len(EXTRA))
        diff = np.abs(result[:, :, [0, 3]] - ref)
        print(
            "match on unmodified",
            float(diff.max()),
            np.count_nonzero((result[:, :, [0, 3]] < 0) != (ref < 0)),
        )
        assert diff.max() < 1e-3
    for side in (0, 1):
        for t in (0, 2):
            z = result[:, (keys[:, 1] == side) & (keys[:, 2] == t)]
            print("camera", side, "wording", t, np.round((z < 0).mean((0, 1, 3)), 5))
    with a.out.open("xb") as f:
        np.savez_compressed(
            f,
            ids=keys,
            seeds=SEEDS,
            noise=EXTRA,
            masks=MASKS,
            values=result,
            max_difference=diff.max(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "frames", "capture", "models", "check", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
