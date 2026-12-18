"""Report offline behavior, clustered by demonstration. No simulator or text scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from corpus import load
from experiment import metrics, rollout, status_only, warm
from policy import Expert


def checkpoint(path, device="cuda"):
    model = Expert().to(device)
    weights = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.eval()


def summaries(measurements):
    out = {}
    for tag, s in [("first", slice(0, 1)), ("all", slice(0, 10))]:
        m = {k: x[..., s].mean(axis=(-2, -1)) for k, x in measurements.items()}
        out[tag] = {
            "keep_mse": m["keep"],
            "switch_mse": m["switch"],
            "mse": (m["keep"] + m["switch"]) / 2,
            "contrast_skill": 1 - m["contrast_err"] / m["contrast_ref"],
            "response_gain": m["contrast_dot"] / m["contrast_ref"],
        }
    return out


def per_step(m):
    def curve(y):
        return y.mean(0).round(6).tolist()

    return {
        "keep_mse": curve(m["keep"]),
        "switch_mse": curve(m["switch"]),
        "contrast_skill": (1 - m["contrast_err"].mean(0) / m["contrast_ref"].mean(0))
        .round(6)
        .tolist(),
        "gain": (m["contrast_dot"].mean(0) / m["contrast_ref"].mean(0))
        .round(6)
        .tolist(),
    }


def aggregate(groups, runs):
    # Average training/noise seeds first. Paired bootstrap over source demonstrations.
    gids = {g: i for i, g in enumerate(sorted(set(groups)))}
    ix = np.array([gids[g] for g in groups])
    rng = np.random.default_rng(26091219)
    b = rng.multinomial(len(gids), np.ones(len(gids)) / len(gids), size=3000)[:, ix]
    weights = b / b.sum(-1, keepdims=True)
    average = {k: np.mean([m[k] for m in runs], axis=0) for k in runs[0]}
    row = summaries(average)
    boot = summaries({k: (weights @ x)[:, None, :] for k, x in average.items()})
    point = {s: {k: round(float(v), 6) for k, v in a.items()} for s, a in row.items()}
    point["by_tick"] = per_step(average)
    point["interval"] = {
        s: {k: np.quantile(v, [0.025, 0.975]).round(6).tolist() for k, v in a.items()}
        for s, a in boot.items()
    }
    return point, boot, row


@torch.inference_mode()
def score(args, name):
    d = load(args.data, args.features, name, "cuda")
    trials = {}
    logs = []
    for kind in ["standard", "repair", "bit"] + (
        ["bit-repair"] if args.bit_repair else []
    ):
        if kind.startswith("bit"):
            status_only(d)
        for seed in args.seeds:
            folder = args.checkpoints / f"{kind}-{seed}"
            model = checkpoint(folder / "best.pt")
            if name == "test":
                logs.append(json.loads((folder / "training.json").read_text()))
            # Use the same Gaussian draws across models, deployment modes and prompts.
            for noise_seed in [18031, 62193, 72247, 91214]:
                p = warm(model, d, noise_seed)
                for mode, delay in [
                    ("retain", 0),
                    ("stale", 0),
                    ("flush", 0),
                    ("rebuild", 0),
                    ("retain", 2),
                ]:
                    y = rollout(model, d, p, mode, False, delay)
                    z = rollout(model, d, p, mode, True, delay)
                    if delay and not torch.equal(z[:, 0, :delay], z[:, 1, :delay]):
                        raise RuntimeError("Movement before exposure to the cue")
                    if mode == "stale" and not torch.equal(z[:, 0], z[:, 1]):
                        raise RuntimeError("Unmatched interventions without a cue")
                    m = metrics(y, z, d.y[:, 1:, 0])
                    key = f"{kind}/{mode}" + (f"+{delay}" if delay else "")
                    trials.setdefault(key, []).append(
                        {k: v.double().cpu().numpy() for k, v in m.items()}
                    )
    outputs = {
        "families": len(d),
        "demos": len(set(d.group)),
        "tasks": len({a for a, b in d.group}),
        "conditions": {},
        "contrasts": {},
    }
    boots = {}
    points = {}
    for key, runs in trials.items():
        p, boots[key], points[key] = aggregate(d.group, runs)
        p["per_training_seed"] = []
        for j in range(0, len(runs), 4):
            single = {
                k: np.mean([m[k] for m in runs[j : j + 4]], axis=0) for k in runs[0]
            }
            p["per_training_seed"].append(
                {
                    s: {k: round(float(v), 6) for k, v in w.items()}
                    for s, w in summaries(single).items()
                }
            )
        outputs["conditions"][key] = p
    base = "standard/retain"
    for key in [
        "standard/stale",
        "standard/flush",
        "standard/rebuild",
        "standard/retain+2",
        "repair/retain",
        "bit/retain",
    ] + (["bit-repair/retain"] if args.bit_repair else []):
        outputs["contrasts"][key + " minus " + base] = {}
        for size in ["first", "all"]:
            stats = {}
            for metric in ["mse", "switch_mse", "contrast_skill", "response_gain"]:
                delta = boots[key][size][metric] - boots[base][size][metric]
                value = points[key][size][metric] - points[base][size][metric]
                stats[metric] = [
                    round(float(value), 6),
                    *np.quantile(delta, [0.025, 0.975]).round(6).tolist(),
                ]
            outputs["contrasts"][key + " minus " + base][size] = stats
    return outputs, logs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--features", type=Path, default=Path("embeddings"))
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--out", type=Path, default=Path("offline.json"))
    ap.add_argument(
        "--seeds", type=int, nargs="+", default=[20261219, 20261220, 20261221]
    )
    ap.add_argument("--bit-repair", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    out = {"optimizer_seeds": args.seeds, "noise_seeds": [18031, 62193, 72247, 91214]}
    for name in ["test", "novel"]:
        result, logs = score(args, name)
        out[name] = result
        if logs:
            out["training"] = logs
        for tag in ["standard/retain", "repair/retain", "bit/retain"]:
            print(name, tag, result["conditions"][tag]["first"], flush=True)
    with args.out.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
