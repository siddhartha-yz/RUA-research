"""Paired source-cluster bootstrap for switch_probe.py. NumPy only."""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("early", "full")
LABELS = [str(i) for i in range(1, 11)] + ["consistent"]
GROUPS = {"two_requests": 306, "test": 130, "novel": 118}
READOUTS = (
    "P",
    "G",
    "S",
    "win",
    "relative_rms",
    "self_cosine",
    "expert_cosine",
    "dot_self",
    "self_energy",
    "dot_expert",
    "expert_energy",
    "energy",
    "error",
)


def calculate(s, n, w):
    # Rows are aggregate counts of pairs, never counts of simulator successes.
    dot, ref, align, d, energy, error = np.moveaxis(s, -1, 0)
    assert np.all(d > 0) and np.all(ref > 0)
    np.testing.assert_allclose(error, energy + d - 2 * align, atol=1e-10, rtol=2e-10)
    vals = [
        dot / ref,
        align / d,
        1 - error / d,
        w / n,
        np.sqrt(energy / d),
        dot / np.sqrt(ref * energy),
        align / np.sqrt(d * energy),
        dot / n,
        ref / n,
        align / n,
        d / n,
        energy / n,
        error / n,
    ]
    return np.stack(vals, axis=-1)


def point(s, n, w):
    return calculate(s.sum(-2), n.sum(), w.sum(-1))


def group_report(data, group):
    n, s, single, pooled = [
        data[group + "_" + key] for key in ("pairs", "sums", "byseed", "pooled")
    ]
    L = len(n)
    assert n.sum() == GROUPS[group] and (n > 0).all()
    assert s.shape == (2, 3, 2, 11, L, 6) and single.shape == s.shape[:-1]
    assert pooled.shape == (2, 2, 11, L) and (pooled <= n).all() and (single <= n).all()
    assert np.isfinite(s).all() and np.isfinite(pooled).all()
    np.testing.assert_allclose(s[:, :, :, -1, :, 0], s[:, :, :, -1, :, 1], atol=1e-13)
    np.testing.assert_allclose(s[:, :, :, -1, :, 4], s[:, :, :, -1, :, 1], atol=1e-13)
    for field in [1, 3]:
        z = s[..., field]
        np.testing.assert_allclose(
            z, np.broadcast_to(z[:, :, :, :1], z.shape), atol=1e-13
        )
    rng = np.random.default_rng(4049)
    draws = rng.multinomial(L, np.full(L, 1 / L), size=5000)
    sizes = (draws @ n)[:, None]
    results = {"sources": L, "pairs": int(n.sum())}
    for j, kind in enumerate(["all7", "xyz"]):
        obs = []
        boots = []
        out = {}
        for i, name in enumerate(ARMS):
            sums = s[i, :, j].mean(0)
            wins = pooled[i, j]
            value = point(sums, n, wins)
            avg = (draws @ sums.transpose(1, 0, 2).reshape(L, -1)).reshape(
                len(draws), 11, 6
            )
            b = calculate(avg, sizes, draws @ wins.T)
            out[name] = {
                "value": value.round(9).tolist(),
                "wins": wins.sum(1).tolist(),
                "byseed": point(s[i, :, j], n, single[i, :, j]).round(9).tolist(),
            }
            obs.append(value)
            boots.append(b)
        obs.append(obs[1] - obs[0])
        boots.append(boots[1] - boots[0])
        out["full_minus_early"] = {"value": obs[2].round(9).tolist()}
        for arm, v in zip([*ARMS, "full_minus_early"], boots, strict=True):
            out[arm]["ci95"] = (
                np.quantile(v, [0.025, 0.975], axis=0)
                .transpose(1, 2, 0)
                .round(9)
                .tolist()
            )
        results[kind] = out
    return results


def report(data):
    return {
        "rows": LABELS,
        "columns": READOUTS,
        "bootstrap_draws": 5000,
        **{g: group_report(data, g) for g in GROUPS},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("switch_moments.npz"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with np.load(a.input, allow_pickle=False) as data:
        assert set(data.files) == {
            f"{g}_{k}" for g in GROUPS for k in ("pairs", "sums", "byseed", "pooled")
        }
        obj = report(data)
    if a.out:
        a.out.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    for group in GROUPS:
        print(group, obj[group]["pairs"], "pairs", obj[group]["sources"], "sources")
        for kind in ["all7", "xyz"]:
            print(kind, "\t", *READOUTS[:7])
            for arm in [*ARMS, "full_minus_early"]:
                q = obj[group][kind][arm]
                for k in [0, 4, 9, 10]:
                    print(arm, LABELS[k], *np.array(q["value"][k][:7]).round(4))


if __name__ == "__main__":
    main()
