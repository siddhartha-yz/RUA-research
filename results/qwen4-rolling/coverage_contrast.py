"""Can the deployed architecture learn to distinguish three goals at one real fork?"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from coverage_cases import read, save
from coverage_change import model
from coverage_names import FORMS, PAIRS, readouts
from experiment import noise_bank
from policy import K
from tail_data import DRAWS, SEEDS

ARMS = ("base", "one", "three", "shuffled")
UPDATES = 1000


def load(inp, conditions):
    rows = read(inp / "items.json")
    tr = np.flatnonzero([r["train"] for r in rows])
    assert len(tr) == 8 and len(rows) == 30
    locations = readouts(inp, conditions)
    h = []
    for n in range(len(rows)):
        with np.load(conditions / f"{n:03d}.npz", allow_pickle=False) as f:
            h.append([f[k] for k in FORMS])
    obs = np.array(h, dtype=np.float32)
    with np.load(inp / "data.npz", allow_pickle=False) as f:
        local, age, y = (f[k] for k in ("local", "age", "y"))
        equality = (
            obs[:, 1].astype(np.float16) == f["previous"].astype(np.float16)
        ).all((-1, -2))
    assert y.shape == (len(obs), 3, K, 7) and obs.shape == (len(rows), 2, 3, 9, 2048)
    for row, flags in zip(locations, equality, strict=True):
        row["same_as_saved"] = flags.tolist()

    def f(x):
        return torch.as_tensor(x, device="cuda")

    return locations, (f(obs), f(local), f(age), f(y)), f(tr)


def fit(net, arm, data, tr, j):
    assert arm in ARMS[1:]
    h, x, age, y = (z[tr] for z in data)
    assert len(x) == 8
    v = torch.arange(len(x), device="cuda").repeat_interleave(3 * 4)
    k = torch.arange(3, device="cuda").repeat_interleave(4).repeat(len(x))
    # Same tensors of controls, normalized with the original expert's buffers.
    if arm == "one":
        k = (v + j) % 3
    target = y[v, k]
    valid = torch.ones(target.shape[:2], device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.03, fused=True
    )
    torch.manual_seed(SEEDS[j] + 741109)
    rng = torch.Generator(device="cuda").manual_seed(SEEDS[j] + 100008)
    net.train()
    errors = []
    for _step in range(UPDATES):
        # Including identity, to make the shuffled condition statistically independent.
        perm = torch.rand((8, 3), device="cuda", generator=rng).argsort(dim=-1)
        hk = perm[v, k] if arm == "shuffled" else k
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = net.loss(h[v, 0, hk], x[v], age[v], target, valid)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        errors.append(loss.detach())
    values = torch.stack(errors)
    assert torch.isfinite(values).all()
    net.eval()
    return {
        "first50": round(float(values[:50].mean()), 8),
        "last50": round(float(values[-50:].mean()), 8),
        "random": hashlib.sha256(
            torch.cuda.get_rng_state().cpu().numpy().tobytes()
        ).hexdigest(),
    }


@torch.inference_mode()
def evaluate(net, data):
    h, x, age, y = data
    n = len(x)
    c = net.project(h.flatten(0, 2))
    truth = y[:, None].double()
    out = []
    for seed in DRAWS:
        noise = noise_bank(n, "cuda", seed)[:, :K].repeat_interleave(6, dim=0)
        pred = net.full(
            c, x.repeat_interleave(6, dim=0), age.repeat_interleave(6), noise
        )
        pred = pred.reshape(n, 2, 3, K, 7).double()
        assert torch.isfinite(pred).all()
        rows = []
        for a, b in PAIRS:
            d = (truth[:, :, b] - truth[:, :, a])[..., :3]
            v = (pred[:, :, b] - pred[:, :, a])[..., :3]
            time = []
            for m in (1, 10):

                def avg(z, m=m):
                    return z[:, :, :m].mean((-1, -2))

                right = (
                    avg(
                        (pred[:, :, b, ..., :3] - truth[:, :, b, ..., :3]).square()
                        + (pred[:, :, a, ..., :3] - truth[:, :, a, ..., :3]).square()
                    )
                    / 2
                )
                wrong = (
                    avg(
                        (pred[:, :, b, ..., :3] - truth[:, :, a, ..., :3]).square()
                        + (pred[:, :, a, ..., :3] - truth[:, :, b, ..., :3]).square()
                    )
                    / 2
                )
                torch.testing.assert_close(
                    wrong - right, avg(d * v), atol=1.0e-11, rtol=1.0e-10
                )
                time.append(
                    torch.stack(
                        [
                            right,
                            wrong,
                            avg(d.square()).expand_as(right),
                            avg(v.square()),
                            avg((v - d).square()),
                        ],
                        -1,
                    )
                )
            rows.append(torch.stack(time, dim=2))
        out.append(torch.stack(rows, dim=2))
    a = torch.stack(out).mean(0)
    assert a.shape == (n, 2, 3, 2, 5)
    return a.cpu().numpy()


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    meta, data, tr = load(a.inp, a.conditions)
    a.out.mkdir(exist_ok=False, parents=True)
    save(a.out / "groups.json", meta)
    log = {}
    results = {}
    fingerprints = {}
    for arm in ARMS:
        log[arm] = []
        collected = []
        for j, seed in enumerate(SEEDS):
            net = model(a.fit, "repair", seed)
            assert sum(p.numel() for p in net.parameters()) == 1163687
            if arm != "base":
                history = fit(net, arm, data, tr, j)
                check = history.pop("random")
                assert fingerprints.setdefault(seed, check) == check
                log[arm].append(history)
                torch.save(net.state_dict(), a.out / f"{arm}_{seed}.pt")
            torch.backends.cuda.matmul.allow_tf32 = False
            collected.append(evaluate(net, data))
            torch.backends.cuda.matmul.allow_tf32 = True
            print(arm, seed, "complete", flush=True)
        results[arm] = np.stack(collected, 1)
    np.savez_compressed(a.out / "contrasts.npz", **results)
    save(a.out / "log.json", log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "conditions", "fit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
