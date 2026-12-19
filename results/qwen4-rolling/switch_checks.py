"""Exploratory checks. No changes to learned weights, no task state rollout."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import checkpoint
from experiment import noise_bank, warm
from policy import K
from switch_probe import ARMS, examples
from tail_data import DRAWS, SEEDS, timelines

CHANNELS = {
    "all7": slice(None),
    "xyz": slice(0, 3),
    "rotation": slice(3, 6),
    "grip": slice(6, 7),
}
ARMS2 = ["retain", "replace_grip", "replace_motion", "replace_all"]
AT = [1, 10, 20, 40]


def extension(n, noise, draw, count):
    # Match the archived suffix sampling rule, using the same stream for all conditions.
    extra = torch.randn(
        n,
        count - K,
        7,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(draw + 314159),
    )
    return torch.cat([noise[:, 2 * K :], extra], dim=1)


def cross_draw(net, z, draw):
    c, local, age, _y = z
    n = len(c)
    h = net.project(c.flatten(0, 1)).reshape(n, 2, 9, -1)
    old = h.transpose(0, 1).reshape(2 * n, 9, -1)
    now = h.flip(1).transpose(0, 1).reshape(2 * n, 9, -1)
    x = local.repeat(2, 1)
    t = age.repeat(2)
    noise = noise_bank(n, "cuda", draw)
    buf = noise[:, :K].repeat(2, 1, 1)
    depth = torch.zeros(2 * n, dtype=torch.long, device="cuda")
    for i in range(K - 1):
        _, buf, depth = net.step(
            old, x, t, buf, depth, noise[:, K + i : K + i + 1].repeat(2, 1, 1)
        )
    assert torch.equal(buf[:n, -1], buf[n:, -1])
    alt = buf.roll(n, dims=0)
    # Cross only at the switch. The final slot is pure shared noise in all four buffers.
    patch = [
        buf,
        torch.cat([buf[:, :, :6], alt[:, :, 6:]], -1),
        torch.cat([alt[:, :, :6], buf[:, :, 6:]], -1),
        alt,
    ]
    a = len(patch)
    b = torch.cat(patch)
    h = now.repeat(a, 1, 1)
    x = x.repeat(a, 1)
    t = t.repeat(a)
    d = depth.repeat(a)
    more = extension(n, noise, draw, max(AT))
    tail = torch.cat([noise[:, 2 * K - 1 : 2 * K], more], 1).repeat(2 * a, 1, 1)
    out = []
    for i in range(max(AT)):
        u, b, d = net.step(h, x, t, b, d, tail[:, i : i + 1])
        if i + 1 in AT:
            out.append(u.reshape(a, 2, n, 7))
    return torch.stack(out).double()


def mstats(a, groups, draws):
    # Pooled (ratio of sums), individual pairs (mean by seed and draw before sign),
    # and sensitivity to dropping highest-reference-energy pairs.
    dot, ref, energy, flip, agree, samediff = a.T
    ok = (ref > 0) & (energy > 0)
    cos = dot[ok] / np.sqrt(ref[ok] * energy[ok])
    keep = np.argsort(ref, kind="stable")[: int(len(ref) * 0.90)]
    boot = draws @ np.stack([dot, ref], 1)
    assert (boot[:, 1] > 0).all()
    return {
        "P": dot.sum() / ref.sum(),
        "ci95": np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).tolist(),
        "mean_dot": dot.mean(),
        "mean_ref_energy": ref.mean(),
        "mean_energy": energy.mean(),
        "nonzero_pairs": int(ok.sum()),
        "pair_negative_dot": int((dot < 0).sum()),
        "median_pair_cos": np.median(cos),
        "trim_P": dot[keep].sum() / ref[keep].sum(),
        "P_by_seed": [row[:, 0].sum() / row[:, 1].sum() for row in groups],
        "opposite_requested_signs": flip.mean(),
        "different_from_matched_sign": agree.mean(),
        "mean_square_to_matched": samediff.mean(),
    }


def bootweights(ids):
    keys = sorted(set(ids))
    k = len(keys)
    w = np.random.default_rng(4049).multinomial(k, np.ones(k) / k, 5000)
    return w[:, [keys.index(i) for i in ids]]


def cross_stats(r, ids):
    weights = bootweights(ids)
    stats = {}
    for k, sl in CHANNELS.items():
        # seed, draw, time, patch, direction, pair, component
        a = r[..., sl]
        # BC first and CB second. Replacing the whole buffer implements CC then BB.
        delta = a[..., 0, :, :] - a[..., 1, :, :]
        ref = delta[:, :, :, -1:]
        flip = np.sign(r[..., 0, :, 6]) != np.sign(r[..., 1, :, 6])
        mismatch = (np.sign(r[..., 6]) != np.sign(r[:, :, :, -1:, :, :, 6])).mean(-2)
        dist = ((a - a[:, :, :, -1:]) ** 2).sum(-1).mean(-2)
        vals = np.stack(
            np.broadcast_arrays(
                (delta * ref).sum(-1),
                (ref * ref).sum(-1),
                (delta * delta).sum(-1),
                flip,
                mismatch,
                dist,
            ),
            axis=-1,
        )
        byseed = vals.mean(1)
        agg = byseed.mean(0)
        stats[k] = {
            str(j): {
                label: mstats(agg[i, p], byseed[:, i, p], weights)
                for p, label in enumerate(ARMS2)
            }
            for i, j in enumerate(AT)
        }
        for i in [0, 1, 2, 3]:
            assert stats[k][str(AT[i])]["replace_all"]["P"] == 1
    return stats


def pulse_draw(net, bank, projected, draw):
    d = bank.early
    h, noise, buf, depth = warm(net, d, draw)
    n = len(d)
    count = 19
    assert int(bank.lengths.min()) >= count
    buf = buf.repeat(2, 1, 1)
    depth = depth.repeat(2)
    tail = extension(n, noise, draw, count).repeat(2, 1, 1)
    out = []
    for t in range(count):
        j = bank.starts[:, 1] + t
        new = projected[bank.context[j]]
        if t == 0:
            torch.testing.assert_close(h[:, 2], new, rtol=2e-5, atol=2e-5)
            now = torch.cat([new, h[:, 1]])
        else:
            now = new.repeat(2, 1, 1)
        u, buf, depth = net.step(
            now,
            bank.local[j].repeat(2, 1),
            bank.age[j].repeat(2),
            buf,
            depth,
            tail[:, t : t + 1],
        )
        out.append(u.reshape(2, n, 7))
    return torch.stack(out).double()


def pulse_stats(r, ids):
    # shape is seed, draw, tick, condition, pair, channel
    w = bootweights(ids)
    w = w / w.sum(1, keepdims=True)
    out = {}
    for key, sl in CHANNELS.items():
        diff = r[:, :, :, 1, :, sl] - r[:, :, :, 0, :, sl]
        v = (diff**2).mean(-1).mean(1)
        a = v.mean(0)
        bb = np.sqrt(w @ a.T)
        out[key] = {
            "rms": np.sqrt(a.mean(-1)).tolist(),
            "ci95": np.quantile(bb, [0.025, 0.975], axis=0).T.tolist(),
            "median_pair_rms": np.median(np.sqrt(a), axis=-1).tolist(),
            "by_seed": np.sqrt(v.mean(-1)).tolist(),
        }
    f = np.sign(r[:, :, :, 1, :, 6]) != np.sign(r[:, :, :, 0, :, 6])
    out["grip_sign_fraction"] = f.mean((0, 1, 3)).tolist()
    out["any_after_10"] = int(f[:, :, 10:].any((0, 1, 2)).sum())
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=Path, default=Path("."))
    ap.add_argument("--full", type=Path, default=Path("."))
    ap.add_argument("--summary", type=Path, default=Path("switch_summary.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    target = json.loads(a.summary.read_text())["two_requests"]
    _, ids, z = next(examples(a.session))
    out = {"two_requests": {}}
    for arm in ARMS:
        nets = [
            checkpoint(a.full / "train_tail" / arm / f"repair-{seed}" / "last.pt")
            for seed in SEEDS
        ]
        r = np.stack(
            [[cross_draw(net, z, q).cpu().numpy() for q in DRAWS] for net in nets]
        )
        s = cross_stats(r, ids)
        for key in ["all7", "xyz"]:
            np.testing.assert_allclose(
                s[key]["10"]["retain"]["P"],
                target[key][arm]["value"][9][0],
                atol=1e-5,
                rtol=1e-4,
            )
        out["two_requests"][arm] = s
        print(arm, "matches m=10", flush=True)
        for split in ["test", "novel"]:
            args = argparse.Namespace(
                data=a.session / "prepared",
                features=a.session / "embeddings",
                pack=a.full / "pack",
                tail=a.full / "tail",
            )
            bank = timelines(args, split)
            row = []
            for net in nets:
                projected = torch.cat(
                    [net.project(chunk) for chunk in bank.features.split(384)]
                )
                row.append(
                    np.stack(
                        [
                            pulse_draw(net, bank, projected, q).cpu().numpy()
                            for q in DRAWS
                        ]
                    )
                )
            out.setdefault(split, {})[arm] = pulse_stats(
                np.stack(row), bank.early.group
            )
            print(arm, split, "complete", flush=True)
    a.out.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print(round(time.perf_counter() - start, 3), torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
