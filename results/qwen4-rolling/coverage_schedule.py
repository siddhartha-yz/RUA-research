"""Match initial noise to physical action times in three inference schedules. Offline only."""

import argparse
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_trace import NOISE_SLOT, SEED, WEIGHTS

NETS = ("s2", "only2", "s8", "only8", "w8", "repair")
MODES = ("roll", "first", "block")


def plans(a):
    import torch

    from coverage_change import model
    from coverage_focus import get_focus
    from coverage_offline import infer, load, repeated_noise
    from coverage_run import get_model
    from policy import K
    from tail_data import DRAWS

    torch.backends.cuda.matmul.allow_tf32 = True
    c = a.root
    a.inp = c / "input"
    rows, d = load(a)
    ids = read(c / "offline/id.json")
    assert ids == [r["id"] for r in rows]
    dest = c / "arrangements"
    dest.mkdir(exist_ok=True)
    size, n = d["local"].shape[:2]
    assert n % K == 0
    eps = repeated_noise(len(rows), n)
    assert eps.shape == (len(DRAWS) * size, n + 2 * K, 7)
    # Warm-up consumes slots 0..K-1. Action t starts at eps[:, K+t].
    assert torch.equal(eps[::2], eps[1::2])
    for tag in NETS:
        if tag in ("only2", "only8"):
            net = get_focus(c / "fit", tag, SEED)
        elif tag == "repair":
            net = model(c / "fit", tag, SEED)
        else:
            net = get_model(c / "fit", tag, SEED)
        with torch.inference_mode():
            pred = infer(net, d)
            full = []
            # Keep the same whole batch as the stored rolling and cold-start runs.
            ctx = (
                net.project(d["frames"].flatten(0, 1))
                .reshape(size, -1, 9, net.tags.shape[-1])
                .repeat(len(DRAWS), 1, 1, 1)
            )
            states = d["local"].repeat(len(DRAWS), 1, 1)
            age = torch.arange(n, device="cuda").remainder(K).float() / K
            for t in range(n):
                output = net.full(
                    ctx[:, t // K],
                    states[:, t],
                    age[t].expand(len(eps)),
                    eps[:, K + t : K + t + K],
                )
                full.append(output)
            samples = (
                torch.stack(full, 1)
                .reshape(len(DRAWS), len(rows), 2, n, K, 7)
                .cpu()
                .numpy()
            )
            assert np.array_equal(samples[:, :, :, 0], pred["cold"])
            seq = samples[NOISE_SLOT]
            val = {
                "roll": pred["roll"][NOISE_SLOT, :, 1],
                "first": seq[:, 1, :, 0],
                "block": seq[:, 1, ::K].reshape(len(rows), n, 7),
            }
            assert np.array_equal(val["first"][:, ::K], val["block"][:, ::K])
        if tag in WEIGHTS or tag == "s8":
            with np.load(
                c / "offline" / f"{tag}_{SEED}.npz", allow_pickle=False
            ) as old:
                assert np.array_equal(val["roll"], old["roll"][NOISE_SLOT, :, 1])
        path = dest / f"{tag}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as q:
                assert all(np.array_equal(v, q[k]) for k, v in val.items())
        else:
            np.savez_compressed(path, **val)
        print(tag, n, flush=True)


def schedule(c, rows):
    root = c / "offline"
    ids = read(root / "id.json")
    with np.load(root / "reference.npz", allow_pickle=False) as f:
        targets, times = f["target"], f["times"]
    bank = {}
    for tag in NETS:
        with np.load(c / "arrangements" / f"{tag}.npz", allow_pickle=False) as f:
            assert set(f.files) == set(MODES)
            vals = {k: f[k] for k in MODES}
            assert np.array_equal(vals["first"][:, ::10], vals["block"][:, ::10])
        for mode, val in vals.items():
            assert (
                val.shape == targets[:, 1].shape
                and np.isfinite(val).all()
                and np.max(abs(val)) <= 1
            )
            key = tag + "_" + mode
            if mode == "roll" and tag in WEIGHTS:
                key = tag + "_all"
            bank[key] = val
    for row in rows:
        stem = f"{row['i']:03d}"
        i = ids.index(row["id"])
        with np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as q:
            actual = q["a1"]
            n = len(actual)
            assert n == row["paths"][1]["n"]
            label = targets[i, 1, :n].astype(float)
            close = int(times[i, 1, 1])
            assert actual[close, 6] > 0 > actual[close - 1, 6]
            for key, seq in bank.items():
                yield row, q, (key, 1, close, actual, label, seq[i, :n].astype(float))


def replay(a):
    from coverage_trace import evaluate
    from world import make_env

    c = a.root
    rows = sorted(read(c / "input/pairs.json"), key=lambda r: (r["task"], r["i"]))
    task = env = None
    try:
        for row, q, params in schedule(c, rows[a.worker - 1 :: a.workers]):
            k = params[0]
            folder = c / f"trace/{row['i']:03d}" / k
            if (folder / "scores.json").is_file():
                assert np.array_equal(
                    np.load(folder / "command.npy", allow_pickle=False), params[-1]
                )
                continue
            assert not k.endswith("_all")
            if row["task"] != task:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, False)
            evaluate(env, c, row, q, *params)
    finally:
        if env is not None:
            env.close()


def compact(c, rows):
    out = {}
    for row, _, params in schedule(c, rows):
        name, _, _, actual, label, p = params
        folder = c / f"trace/{row['i']:03d}" / name
        assert np.array_equal(np.load(folder / "command.npy", allow_pickle=False), p)
        v = read(folder / "scores.json")
        assert v["steps"] == len(actual)
        assert v["rms_label_xyz"] == round(
            float(np.sqrt(np.mean((label[:, :3] - p[:, :3]) ** 2))), 8
        )
        assert v["grip_disagrees"] == int(
            (np.sign(p[:, 6]) != np.sign(actual[:, 6])).sum()
        )
        v["rms_first"] = round(
            float(np.sqrt(np.mean((label[0, :3] - p[0, :3]) ** 2))), 8
        )
        tag, method = name.split("_")
        if method == "all":
            method = "roll"
        z = out.setdefault(row["i"], {"i": row["i"]})
        z.setdefault(tag, {})[method] = v
    return list(out.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--generate", action="store_true")
    for k in ("data", "features", "pack", "tail"):
        ap.add_argument("--" + k, type=Path)
    ap.add_argument("--worker", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.workers:
        raise ValueError("Enable assertions and specify a valid worker.")
    if a.generate:
        plans(a)
    else:
        replay(a)
