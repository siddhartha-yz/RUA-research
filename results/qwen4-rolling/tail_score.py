"""Roll out on observed histories, then test assignment at a common physical state.

Private per-trajectory metrics contain neither raw images nor model outputs.
The public summary uses source-cluster resampling with a common draw per arm.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import targets
from evaluate import checkpoint
from experiment import noise_bank, warm
from policy import K
from tail_data import ARMS, DRAWS, SEEDS, timelines


def weights(ids):
    keys = sorted(set(ids))
    ix = {k: i for i, k in enumerate(keys)}
    m = len(keys)
    w = np.random.default_rng(4049).multinomial(m, np.full(m, 1 / m), size=5000)
    z = w[:, [ix[k] for k in ids]]
    return z / z.sum(axis=1, keepdims=True)


def compare(arms, group):
    base = "repeat" if "repeat" in arms else "early"
    assert base in arms
    counts = weights(group)

    def summary(values):
        assert len(values) == len(group) and np.isfinite(values).all()
        return {
            "value": round(float(values.mean()), 9),
            "interval": np.quantile(counts @ values, [0.025, 0.975]).round(9).tolist(),
        }

    return {
        **{arm: summary(values) for arm, values in arms.items()},
        **{
            arm + "_minus_" + base: summary(values - arms[base])
            for arm, values in arms.items()
            if arm != base
        },
    }


def model(a, arm, seed):
    sub = f"repair-{seed}"
    return checkpoint(
        a.archive / sub / "best.pt"
        if arm == "archived"
        else a.train / arm / sub / "last.pt"
    )


def assignment(a):
    args = argparse.Namespace(data=a.data, source=a.source, features=a.alternatives)
    _, meta, fields = targets.inputs(args)
    n = len(meta)
    local, age = [
        torch.as_tensor(fields[k], device="cuda").repeat_interleave(2, dim=0)
        for k in ("local", "age")
    ]
    c = torch.as_tensor(fields["h"], device="cuda").flatten(0, 1)
    y = fields["y"].astype(np.float64)
    trials = {}
    for arm in ["archived", *a.arms]:
        values = []
        for seed in SEEDS:
            net = model(a, arm, seed)
            h = net.project(c)
            for draw in DRAWS:
                noise = noise_bank(n, "cuda", draw).repeat_interleave(2, dim=0)
                full = (
                    net.full(h, local, age, noise[:, :K])
                    .reshape(n, 2, K, 7)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                values.append(targets.measurements(y, full))
        trials[arm] = np.stack(values)
    np.savez_compressed(a.out / "assignment.npz", **trials)
    keep = np.array([m["source_group"] not in ("train", "dev") for m in meta])
    assert keep.sum() == 306
    results = {}
    for name, sel in {
        "unseen_source": keep,
        "after_first_second": keep & np.array([m["offset"] >= K for m in meta]),
        "held_out_task": keep & np.array([m["split"] == "novel" for m in meta]),
    }.items():
        group = [m["source"] for f, m in zip(sel, meta, strict=True) if f]
        out = {"pairs": len(group), "sources": len(set(group))}
        advantage = {}
        for arm, z in trials.items():
            x = z[:, sel]
            out[arm] = targets.aggregate(x, group)["10"]
            mean = x.mean(0).mean(2)
            advantage[arm] = mean[:, 1] - mean[:, 0]
        win = {k: (v > 0).astype(float) + 0.5 * (v == 0) for k, v in advantage.items()}
        out["paired_win"] = compare(win, group)
        out["paired_cost_advantage"] = compare(advantage, group)
        results[name] = out
        print(
            name,
            len(group),
            {k: round(float(v.mean()), 4) for k, v in win.items()},
            flush=True,
        )
    return results


def predict(net, bank, projected, max_t, draw):
    data = bank.early
    count = len(data)
    _, noise, buf, depth = warm(net, data, draw)
    # The first ten use exactly the previous draw sequence. Common random numbers
    # across both continuations, all arms and all training seeds.
    tail = torch.cat(
        [
            noise[:, 2 * K :],
            torch.randn(
                count,
                max_t - K,
                7,
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(draw + 314159),
            ),
        ],
        dim=1,
    )
    buf, depth, tail = [x.repeat_interleave(2, dim=0) for x in (buf, depth, tail)]
    out = []
    origin = bank.starts.flatten()
    limit = bank.lengths.flatten() - 1
    for t in range(max_t):
        # Shorter histories have no score past their last observation. Rows are independent.
        j = origin + limit.clamp_max(t)
        act, buf, depth = net.step(
            projected[bank.context[j]],
            bank.local[j],
            bank.age[j],
            buf,
            depth,
            tail[:, t : t + 1],
        )
        out.append(act)
    return torch.stack(out, 1)


def global_scores(a, split):
    bank = timelines(a, split)
    n = len(bank.early)
    limit = int(bank.lengths.max().item())
    t = torch.arange(limit, device="cuda")
    indices = bank.starts.flatten()[:, None] + t.minimum(
        bank.lengths.flatten()[:, None] - 1
    )
    valid = t < bank.lengths.flatten()[:, None]
    y = bank.target[indices]
    masks = {
        "first10": valid & (t < K),
        "after19": valid & (t >= 19),
        "after19_active": valid & (t >= 19) & bank.active[indices],
        "after19_flip": valid & (t >= 19) & bank.flip[indices],
        "after19_no_flip": valid & (t >= 19) & ~bank.flip[indices],
        "all": valid,
    }
    error = {}
    for arm in a.arms:
        array = []
        for seed in SEEDS:
            net = model(a, arm, seed)
            projected = torch.cat(
                [net.project(chunk) for chunk in bank.features.split(384)]
            )
            trial = []
            for draw in DRAWS:
                act = predict(net, bank, projected, limit, draw)
                diff = (act - y).square()
                trial.append(
                    torch.stack(
                        [
                            diff.mean(-1),
                            diff[:, :, :6].mean(-1),
                            (act[..., 6].sign() != y[..., 6].sign()).float(),
                        ],
                        dim=-1,
                    )
                )
            array.append(torch.stack(trial).mean(0).double().cpu().numpy())
        error[arm] = np.stack(array)
        print("scored", split, arm, flush=True)
    masks = {k: v.cpu().numpy() for k, v in masks.items()}
    np.savez_compressed(a.out / f"{split}.npz", **error, **masks)
    scores = {}
    for b, label in enumerate(["keep", "switch"]):
        scores[label] = {}
        for section, use in masks.items():
            selected = use[b::2].sum(1) > 0
            m = use[b::2][selected]
            group = [g for ok, g in zip(selected, bank.early.group, strict=True) if ok]
            assert len(selected) == n and group
            out = {
                "pairs": int(selected.sum()),
                "ticks": int(m.sum()),
                "sources": len(set(group)),
            }
            for col, metric in enumerate(["mse7", "mse6", "wrong_sign"]):
                means = {
                    k: (x[:, b::2, :, col][:, selected] * m).sum(-1) / m.sum(-1)
                    for k, x in error.items()
                }
                out[metric] = compare({k: v.mean(0) for k, v in means.items()}, group)
                out[metric]["by_training_seed"] = {
                    k: v.mean(1).round(9).tolist() for k, v in means.items()
                }
            scores[label][section] = out
    return scores


def train_book(a):
    result = {}
    for arm in a.arms:
        result[arm] = []
        for seed in SEEDS:
            f = a.train / arm / f"repair-{seed}"
            book = json.loads((f / "training.json").read_text())
            assert (
                book["steps"] == 2000
                and book["parameters"] == 1163687
                and book["train"] == 453
                and book["dev"] == 58
            )
            row = {
                k: book[k]
                for k in [
                    "seed",
                    "steps",
                    "batch",
                    "peak_lr",
                    "parameters",
                    "best_step",
                    "best_dev",
                    "elapsed_s",
                    "torch_peak_allocated_mib",
                ]
            }
            if a.extra:
                assert book["extra_batch"] == 128 and book["extra_type"] == arm
                row["extra_batch"] = book["extra_batch"]
            row["last_dev"] = book["history"][-1]["dev"]
            net = model(a, arm, seed)
            base = model(a, "archived", seed)
            row["equal_stats"] = all(
                torch.equal(getattr(net, k), getattr(base, k))
                for k in ("cm", "cs", "lm", "ls", "am", "ass")
            )
            assert row["equal_stats"]
            if arm == "early":
                best = checkpoint(f / "best.pt")
                row["max_abs_delta_to_archived_best"] = max(
                    float((x - y).abs().max())
                    for x, y in zip(best.parameters(), base.parameters(), strict=True)
                )
            result[arm].append(row)
    return result


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "features": "embeddings",
        "pack": "pack",
        "tail": "tail",
        "train": "train_tail",
        "archive": "checkpoints",
        "source": "changed",
        "alternatives": "alternatives",
        "out": "offline_tail",
    }.items():
        ap.add_argument("--" + k, type=Path, default=Path(v))
    ap.add_argument(
        "--extra",
        action="store_true",
        help="Score the two equal-cost supplementary runs",
    )
    a = ap.parse_args()
    if a.extra:
        from tail_add import ADDITIONS

        a.arms = ADDITIONS
    else:
        a.arms = ARMS
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    torch.backends.cuda.matmul.allow_tf32 = True
    a.out.mkdir(parents=True, exist_ok=False)
    result = {
        "seeds": list(SEEDS),
        "noise": list(DRAWS),
        "bootstrap_draws": 5000,
        "training": train_book(a),
    }
    result["assignment"] = assignment(a)
    for split in ("test", "novel"):
        result[split] = global_scores(a, split)
    (a.out / "tail_scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
