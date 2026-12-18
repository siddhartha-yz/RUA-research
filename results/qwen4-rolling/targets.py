"""Same observation, two different genuine replacement requests. Diagnostic, not online."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from selection import split


def encode(a):
    from encode import Encoder, load_image

    e = Encoder(a.model)
    a.features.mkdir(exist_ok=True, parents=True)

    def work(p):
        dest = a.features / (p.stem + ".npz")
        if dest.exists():
            return
        q = json.loads(p.read_text())
        image = load_image(p.with_suffix(".png"))
        assert set(q) == {"initial", "new"} and len(set(q["new"])) == 2
        c = np.array(
            [e.get(image, q["initial"], t)[0] for t in q["new"]], dtype=np.float16
        )
        assert (
            c.shape == (2, 9, 2048)
            and np.isfinite(c).all()
            and not np.array_equal(c[0], c[1])
        )
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, h=c)
        dest.with_suffix(".part").replace(dest)

    files = sorted(a.source.glob("train-*/observations/*.json"))
    print("pairs", len(files), flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for i, _ in enumerate(pool.map(work, files), 1):
            if i % 50 == 0 or i == len(files):
                print(i, flush=True)


def source_map(data):
    out = {}
    for p in sorted(data.glob("train-*/targets/*.npz")):
        with np.load(p, allow_pickle=False) as z:
            k = str(z["task"]), int(z["demo"])
            out[k] = split(*k)
    return out


def inputs(args):
    from corpus import local_inputs

    original = source_map(args.data)
    cases = [
        c
        for p in sorted(args.source.glob("train-*/cases.json"))
        for c in json.loads(p.read_text())
    ]
    assert len(cases) == 378
    files = sorted(args.source.glob("train-*/targets/*.npz"))
    assert {f.stem for f in files} == {
        c["key"]
        for c in cases
        if all(v for k, v in c.items() if k not in ("key", "offset"))
    }
    meta = []
    fields = {k: [] for k in ["local", "age", "h", "y"]}
    for p in files:
        with (
            np.load(p, allow_pickle=False) as z,
            np.load(args.features / p.name, allow_pickle=False) as f,
        ):
            key = str(z["task"]), int(z["demo"])
            same = original.get(key, "absent")
            local = local_inputs(z["state"][1], z["state"][0], z["prev"])
            fields["local"].append(local)
            fields["age"].append(float(z["age"]) / 10)
            fields["h"].append(f["h"])
            fields["y"].append(z["target"])
            meta.append(
                {
                    "family": p.stem.split("_")[0],
                    "source": key,
                    "source_group": same,
                    "suite": key[0].split("/")[0],
                    "split": split(*key),
                    "offset": int(z["offset"]),
                }
            )
    return cases, meta, {k: np.asarray(x, dtype=np.float32) for k, x in fields.items()}


def measurements(y, hat):
    # [scene, two candidate goals, steps, 7]; label permutations never go to the model.
    truth = y[:, 1] - y[:, 0]
    gap = hat[:, 1] - hat[:, 0]
    keep = ((y - hat) ** 2).mean((1, 3))
    swap = ((y - hat[:, ::-1]) ** 2).mean((1, 3))
    assert np.allclose(swap - keep, (truth * gap).mean(-1), atol=2e-6)
    return np.stack(
        [
            keep,
            swap,
            (truth**2).mean(-1),
            (gap**2).mean(-1),
            ((gap - truth) ** 2).mean(-1),
        ],
        1,
    )


def aggregate(metrics, group):
    center = metrics.mean(0)
    # All paired comparisons from a source demonstration travel together.
    keys = sorted(set(group))
    index = {k: i for i, k in enumerate(keys)}
    w = np.random.default_rng(4049).multinomial(
        len(keys), np.full(len(keys), 1 / len(keys)), size=5000
    )
    counts = w[:, np.asarray([index[k] for k in group])]
    counts = counts / counts.sum(1, keepdims=True)

    def summarize(z):
        return {
            "value": round(float(np.mean(z)), 8),
            "interval": np.quantile(counts @ z, [0.025, 0.975]).round(8).tolist(),
        }

    out = {}
    for n in [1] if metrics.shape[-1] == 1 else [1, 10]:
        m = center[:, :, :n].mean(2)
        advantage = m[:, 1] - m[:, 0]
        ratio = 1 - m[:, 4].mean() / m[:, 2].mean()
        ci = 1 - (counts @ m[:, 4]) / (counts @ m[:, 2])
        # This asks whether the correct assignment costs less, after averaging all seeds.
        out[str(n)] = {
            "correct_mse": round(float(m[:, 0].mean()), 8),
            "swapped_mse": round(float(m[:, 1].mean()), 8),
            "swapped_minus_correct": summarize(advantage),
            "assignment_win": summarize(
                (advantage > 0).astype(float) + 0.5 * (advantage == 0)
            ),
            "ties": int((advantage == 0).sum()),
            "contrast_skill": {
                "value": round(float(ratio), 8),
                "interval": np.quantile(ci, [0.025, 0.975]).round(8).tolist(),
            },
            "rms_expert_difference": round(float(np.sqrt(m[:, 2].mean())), 7),
            "rms_model_difference": round(float(np.sqrt(m[:, 3].mean())), 7),
        }
        if metrics.shape[0] % 3 == 0:
            by_seed = (
                metrics[:, :, :, :n]
                .reshape(3, -1, *metrics.shape[1:3], n)
                .mean((1, 2, 4))
            )
            out[str(n)]["advantage_by_training_seed"] = (
                (by_seed[:, 1] - by_seed[:, 0]).round(8).tolist()
            )
    return out


def score(a):
    import torch

    from evaluate import checkpoint
    from experiment import noise_bank

    torch.backends.cuda.matmul.allow_tf32 = True
    cases, meta, fields = inputs(a)
    n = len(meta)
    shared = {
        k: torch.as_tensor(v, device="cuda").repeat_interleave(2, dim=0)
        for k, v in fields.items()
        if k in ("local", "age")
    }
    c = torch.as_tensor(fields["h"], device="cuda").flatten(0, 1)
    seeds = [20261219, 20261220, 20261221]
    noise_seeds = [18031, 62193, 72247, 91214]
    report = {
        "candidates": len(cases),
        "valid": n,
        "checks": {
            k: sum(r[k] for r in cases)
            for k in cases[0]
            if isinstance(cases[0][k], bool)
        },
        "source_groups": dict(Counter(m["source_group"] for m in meta)),
        "training_seeds": seeds,
        "noise_seeds": noise_seeds,
        "groups": {},
    }
    keep = np.asarray([m["source_group"] not in ("train", "dev") for m in meta])
    groups = {
        "unseen_source": keep,
        "unseen_initial_task": keep & np.array([m["split"] == "novel" for m in meta]),
        "unseen_object_suite_source": keep
        & np.array([m["suite"] == "libero_object" for m in meta]),
        "unseen_after_first_second": keep & np.array([m["offset"] >= 10 for m in meta]),
        "all": np.ones(n, dtype=bool),
    }
    trials = {
        k: []
        for k in ["standard/full", "repair/full", "standard/first", "repair/first"]
    }
    with torch.inference_mode():
        for kind in ["standard", "repair"]:
            for seed in seeds:
                net = checkpoint(a.checkpoints / f"{kind}-{seed}" / "best.pt")
                feat = net.project(c)
                for draw in noise_seeds:
                    noise = noise_bank(n, "cuda", draw).repeat_interleave(2, dim=0)
                    args = feat, shared["local"], shared["age"], noise[:, :10]
                    full = (
                        net.full(*args)
                        .reshape(n, 2, 10, 7)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    first = (
                        net.step(
                            *args,
                            torch.zeros(2 * n, device="cuda", dtype=torch.long),
                            noise[:, 10:11],
                        )[0]
                        .reshape(n, 2, 1, 7)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    y = fields["y"].astype(np.float64)
                    trials[kind + "/full"].append(measurements(y, full))
                    trials[kind + "/first"].append(measurements(y[:, :, :1], first))
    for name, selector in groups.items():
        selected = [m for b, m in zip(selector, meta, strict=True) if b]
        if not selected:
            continue
        ids = [z["source"] for z in selected]
        out = {
            "pairs": len(selected),
            "families": len({z["family"] for z in selected}),
            "sources": len(set(ids)),
            "tasks": len({k[0] for k in ids}),
        }
        for mode, items in trials.items():
            table = aggregate(np.asarray(items)[:, selector], ids)
            if mode.endswith("first"):
                table.pop("10", None)
            out[mode] = table
        report["groups"][name] = out
        print(
            name,
            out["pairs"],
            out["families"],
            out["sources"],
            out["repair/full"]["10"]["swapped_minus_correct"],
            out["repair/full"]["10"]["assignment_win"],
            flush=True,
        )
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["encode", "score"])
    p.add_argument("--model", type=Path)
    p.add_argument("--source", type=Path, default=Path("changed"))
    p.add_argument("--features", type=Path, default=Path("alternatives"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--out", type=Path, default=Path("targets.json"))
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    if args.action == "encode":
        encode(args)
    else:
        score(args)
