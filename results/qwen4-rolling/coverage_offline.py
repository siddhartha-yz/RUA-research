"""Measure the deployed head on the original demonstration inputs, not on self-generated images."""

import argparse
from pathlib import Path

import numpy as np
import torch

from corpus import examples, local_inputs
from coverage_cases import read, save
from coverage_run import CONFIG, get_model
from experiment import noise_bank
from policy import K
from tail_data import DRAWS, SEEDS


def load(a):
    all_rows = read(a.inp / "all.json")
    rows = [r for r in all_rows if "main" in r and r["division"] != "dev"]
    assert len(rows) == 58 and sum("i" in r for r in rows) == 32
    n = max(d["n"] for r in rows for d in r["paths"])
    acc = []
    for row in rows:
        name = row["id"]
        item = examples(a.data / row["base"] / "targets" / (name + ".npz"))
        with np.load(a.features / (name + ".npz"), allow_pickle=False) as z:
            start = z["features"]
        for b in (0, 1):
            filename = f"{name}_{b}.npz"
            with np.load(
                a.pack / row["base"] / "rollouts" / filename, allow_pickle=False
            ) as f:
                ticks, state, past, y = (f[k] for k in ("ticks", "state", "past", "a"))
                x = local_inputs(state[1:-1], state[:-2], past[:-1])
                assert np.array_equal(np.sign(y[:, 6]), np.sign(past[1:, 6]))
                m = len(y)
                assert np.array_equal(x[:K], item["local"][b + 1])
                assert np.array_equal(y[:K], item["y"][b + 1, 0])
                assert np.array_equal(ticks, np.arange(0, m, K))
                transitions = np.where(x[:, 15] * y[:, 6] < 0)[0]
                assert (
                    len(transitions) == 1 + 2 * b and transitions[0] == row["ticks"][b]
                )
            with np.load(a.tail / filename, allow_pickle=False) as f:
                frames = np.concatenate([start[b + 1 : b + 2], f["h"]])

            def pad(z, m=n):
                return z[np.minimum(np.arange(m), len(z) - 1)]

            acc.append(
                {
                    "history": item["local"][0],
                    "delay": item["age"][0],
                    "prev": start[0],
                    "frames": pad(frames, (n + K - 1) // K),
                    "local": pad(x),
                    "target": pad(y),
                    "times": np.resize(transitions, 3),
                    "steps": m,
                }
            )
    return rows, {
        k: torch.as_tensor(np.stack([r[k] for r in acc]), device="cuda") for k in acc[0]
    }


def repeated_noise(n, length):
    arr = []
    for seed in DRAWS:
        arr.append(
            torch.cat(
                [
                    noise_bank(n, "cuda", seed),
                    torch.randn(
                        n,
                        length - K,
                        7,
                        device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(
                            seed + 314159
                        ),
                    ),
                ],
                dim=1,
            )
        )
    return torch.cat(arr, dim=0).repeat_interleave(2, dim=0)


def infer(net, d):
    size, n = d["local"].shape[:2]

    def rep(z):
        return z.repeat(len(DRAWS), *([1] * (z.ndim - 1)))

    first = rep(net.project(d["prev"]))
    h = rep(
        net.project(d["frames"].flatten(0, 1)).reshape(size, -1, 9, net.tags.shape[-1])
    )
    history, delay, x = [rep(d[k]) for k in ("history", "delay", "local")]
    noise = repeated_noise(size // 2, n)
    buf = noise[:, :K].clone()
    depth = torch.zeros(len(buf), dtype=torch.long, device="cuda")
    for t in range(K):
        _, buf, depth = net.step(
            first, history[:, t], delay[:, t], buf, depth, noise[:, K + t : K + t + 1]
        )
    assert torch.equal(buf[::2], buf[1::2])
    assert torch.equal(x[::2, 0], x[1::2, 0])
    age = torch.arange(n, device="cuda").remainder(K).float() / K
    cold = net.full(h[:, 0], x[:, 0], age[0].expand(len(buf)), noise[:, K : 2 * K])
    shifts = []
    output = []
    for t in range(n):
        c = h[:, t // K]
        now = x[:, t]
        lag = age[t].expand(len(buf))
        tail = noise[:, 2 * K + t : 2 * K + t + 1]
        changed = now.clone()
        changed[:, 15] *= -1
        alt = net.step(c, changed, lag, buf, depth, tail)[0]
        shifts.append(alt[:, 6])
        act, buf, depth = net.step(c, now, lag, buf, depth, tail)
        output.append(act)

    def split(z):
        return z.reshape(len(DRAWS), size // 2, 2, *z.shape[1:]).cpu().numpy()

    out = {
        "cold": split(cold),
        "roll": split(torch.stack(output, 1)),
        "flip": split(torch.stack(shifts, 1)),
    }
    assert all(np.isfinite(v).all() for v in out.values())
    return out


@torch.inference_mode()
def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    rows, d = load(a)
    a.out.mkdir(parents=True, exist_ok=True)
    if not (a.out / "id.json").exists():
        save(a.out / "id.json", [r["id"] for r in rows])
        np.savez_compressed(
            a.out / "reference.npz",
            **{
                k: d[k].reshape(len(rows), 2, *d[k].shape[1:]).cpu().numpy()
                for k in ("target", "times", "steps")
            },
        )
    assert read(a.out / "id.json") == [r["id"] for r in rows]
    for name in a.tags:
        for seed in SEEDS:
            dest = a.out / f"{name}_{seed}.npz"
            if dest.exists():
                continue
            if name in CONFIG:
                net = get_model(a.fit, name, seed)
            else:
                from coverage_change import model

                net = model(a.fit, name, seed)
            out = infer(net, d)
            np.savez_compressed(dest, **out)
            print(name, seed, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "features", "pack", "tail", "inp", "fit", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--tags", nargs="+", default=list(CONFIG))
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
