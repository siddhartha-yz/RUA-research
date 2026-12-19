"""Can the same small architecture finish the 19 training pairs when all gradient steps use them?"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from coverage_cases import read

TAGS = {"only2": 2000, "only8": 8000}
SEEDS = (20261219, 20261220, 20261221)


def get_focus(folder, tag, seed):
    import torch

    from policy import Expert

    assert tag in TAGS
    net = Expert().cuda()
    weights = torch.load(
        folder / f"focus_{seed}" / f"{TAGS[tag]}.pt",
        map_location="cuda",
        weights_only=True,
    )
    net.load_state_dict(weights, strict=True)
    return net.eval()


def dataset(a):
    import torch

    from corpus import Batch, load
    from tail_data import timelines

    torch.backends.cuda.matmul.allow_tf32 = True
    all_train = timelines(a, "train")
    dev = load(a.data, a.features, "dev", "cuda")
    cases = read(a.inp / "pairs.json")
    ids = {r["id"] for r in cases if r["division"] == "train"}
    early = all_train.early
    assert len(ids) == 19 and ids.issubset(early.keys)
    assert not set(early.keys).intersection(
        r["id"] for r in cases if r["division"] != "train"
    )
    assert set(early.group).isdisjoint(dev.group)
    ix = [i for i, k in enumerate(early.keys) if k in ids]
    selected = Batch(
        [early.keys[i] for i in ix],
        [early.group[i] for i in ix],
        *(getattr(early, k)[ix] for k in ("c", "local", "age", "y", "valid")),
    )
    assert len(selected) == len(set(selected.group)) == 19
    bank = replace(
        all_train,
        early=selected,
        starts=all_train.starts[ix],
        lengths=all_train.lengths[ix],
    )
    for k in range(19):
        for b in range(2):
            j = bank.starts[k, b].item()
            assert torch.equal(bank.target[j : j + 10], selected.y[k, b + 1, 0])
            assert torch.equal(bank.features[bank.context[j]], selected.c[k, b + 1])
    return bank, dev, early


def fit(a):
    import torch

    from coverage_fit import train

    bank, dev, early = dataset(a)
    for seed in a.seeds:
        train(bank, dev, 160, seed, a.fit, None, shared_norm=early)
        for step in TAGS.values():
            ref, trained = [
                torch.load(
                    a.fit / f"{tag}_{seed}" / f"{step}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                for tag in ("w160", "focus")
            ]
            for k in ("cm", "cs", "lm", "ls", "am", "ass", "freq", "slot_t"):
                assert torch.equal(ref[k], trained[k])
            assert any(not torch.equal(ref[k], trained[k]) for k in ref)
        print("Shared preprocessing verified", seed, flush=True)


def reduce(c, rows, light):
    from coverage_extract import record
    from coverage_run import assignment

    owners = assignment(rows)
    series = []
    for seed in SEEDS:
        origin = c / f"fit/focus_{seed}"
        report = read(origin / "done.json")
        assert (
            report["parameters"] == 1163687
            and report["batch"] == 128
            and report["pairs"] == 19
        )
        train_ids = {r["id"]: r["i"] for r in rows if r["division"] == "train"}
        for tag, n in TAGS.items():
            check = next(q for q in report["checks"] if q["step"] == n)
            h = {
                "seed": seed,
                "model": tag,
                "updates": n,
                "dev": check["dev"],
                "seconds": check["seconds"],
                "peak_mib": check["peak_mib"],
            }
            with np.load(origin / f"sample_{n}.npz", allow_pickle=False) as f:
                ids = f["keys"].tolist()
                assert set(ids) == set(train_ids) and len(ids) == 19
                v = f["counts"]
                assert v[:, :3].sum() == 128 * n
                h["exposure"] = [
                    {
                        "i": train_ids[key],
                        "counts": [*a[:3].sum(-1).tolist(), int(a[2, 0]), int(a[3, 0])],
                    }
                    for key, a in zip(ids, v, strict=True)
                ]
            series.append(h)
    data = []
    for row, observed in zip(rows, light["rows"], strict=True):
        i = row["i"]
        assert observed["i"] == i
        stem = f"{i:03d}"
        item = {"i": i}
        features = c / f"worker{owners[i]}/capture"
        for tag in ("s8", *TAGS):
            arm = item[tag] = {}
            poses = []
            for b, steps in (("go", 140), ("stay", 60)):
                prefix = tag + "slow" + b
                p = stem + "/" + prefix
                arm[b] = record(p, c / "focus", c / "focused", steps)
                ref = "s2slow" + b

                def capture(t, features=features, stem=stem):
                    return np.load(
                        features / f"linear{stem}_{t}_000.npy", allow_pickle=False
                    )

                assert np.array_equal(capture(prefix), capture(ref))
                with (
                    np.load(c / "focus" / p / "policy.npz", allow_pickle=False) as q,
                    np.load(
                        c / "light" / stem / ref / "policy.npz", allow_pickle=False
                    ) as x,
                    np.load(c / "focus" / p / "sim.npz", allow_pickle=False) as z,
                ):
                    for k in ("states", "last", "digests"):
                        assert np.array_equal(q[k][0], x[k][0])
                    assert np.array_equal(q["last"], q["last"][::10].repeat(10, axis=0))
                    assert np.array_equal(q["states"], z["poses"][:-1])
                    assert np.array_equal(q["actions"], q["predictions"])
                    assert q["last"].shape == (steps, 2048)
                    poses.append(q["states"][10, :3])
                    if b == "go":
                        with np.load(
                            c / f"origins/{stem}.npz", allow_pickle=False
                        ) as source:
                            ix = read(c / "locations.json")[row["task"]][
                                row["object"] + "_joint0"
                            ]
                            start = source["state"][0, ix : ix + 3]
                            track = z["motion"][:, ix : ix + 3]
                            assert np.allclose(
                                z["motion"][0], source["state"][-1], rtol=0, atol=1e-9
                            )
                        arm[b]["gap_mm"] = round(
                            float(1000 * np.linalg.norm(track[-1, :2] - start[:2])), 4
                        )
                        last = arm[b]["held_last_ms"] // 20
                        arm[b]["height_mm"] = round(
                            float(1000 * (track[last, 2] - start[2])), 4
                        )
            arm["mm"] = round(float(np.linalg.norm(poses[0] - poses[1]) * 1000), 5)
        data.append(item)
    return {"training": series, "cases": data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "data", "features", "pack", "tail", "fit"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    fit(p.parse_args())
