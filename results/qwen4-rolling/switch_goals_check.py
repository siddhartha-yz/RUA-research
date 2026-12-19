"""Validate the semantic subgroups against the original anonymous source totals."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from switch_goals import GROUPS, TIMES, TYPES


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def bootstrap(n):
    # One weight per demonstration, paired across conditions.
    active = np.flatnonzero(n)
    L = len(active)
    w = np.zeros((5000, n.size), dtype=int)
    w[:, active] = np.random.default_rng(4049).multinomial(
        L, np.full(L, 1 / L), size=len(w)
    )
    return w


def interval(x):
    return np.quantile(x, [0.025, 0.975], axis=0).T.round(8).tolist()


def validate(table, base):
    assert set(table) == set(GROUPS)
    for item in table.values():
        assert set(item) == {"n", "s", "w", "offset_hist", "byseed"}
        for k in ("n", "s", "w", "byseed"):
            item[k] = np.asarray(item[k])
            assert np.isfinite(item[k]).all()
        n, s, w, a = (item[k] for k in ("n", "s", "w", "byseed"))
        assert n.shape == (99,) and (n >= 0).all() and n.sum() > 0
        assert s.shape == (2, 2, 3, 99, 6) and w.shape == s.shape[:-1]
        assert a.shape == (2, 3, 2, 3)
        assert ((w <= n) & (w >= 0)).all()
        assert ((a <= n.sum()) & (a >= 0)).all()
        assert sum(v for _, v in item["offset_hist"]) == n.sum()
        assert (s[:, :, :, n == 0] == 0).all()
        np.testing.assert_allclose(
            s[..., 5], s[..., 4] + s[..., 3] - 2 * s[..., 2], atol=1e-12
        )
    assert np.array_equal(table["triple_place"]["n"], table["triple_object"]["n"])
    for k in ("object", "place"):
        assert (table["triple_" + k]["n"] <= table[k]["n"]).all()
        assert (table["without_sauces_" + k]["n"] <= table[k]["n"]).all()

    ref = {k.removeprefix("two_requests_"): np.asarray(v) for k, v in base.items()}
    total = {k: sum(table[g][k] for g in TYPES) for k in ("n", "w", "byseed", "s")}
    assert np.array_equal(total["n"], ref["pairs"])
    assert np.array_equal(total["w"], ref["pooled"][:, :, TIMES])
    assert np.array_equal(total["byseed"], ref["byseed"][:, :, :, TIMES].sum(-1))
    np.testing.assert_allclose(
        total["s"], ref["sums"].mean(1)[:, :, TIMES], atol=1e-12, rtol=1e-12
    )


def summary(item):
    n, w = item["n"], item["w"]
    X = bootstrap(n)
    offsets = np.repeat(*np.array(item["offset_hist"]).T)
    out = {
        "pairs": int(n.sum()),
        "sources": int((n > 0).sum()),
        "offset_q25_q50_q75": np.quantile(offsets, [0.25, 0.50, 0.75]).tolist(),
    }
    for j, name in enumerate(("early", "full")):
        for l, kind in enumerate(("all7", "xyz")):
            s = item["s"][j, l]
            wins = w[j, l]
            moments = s.sum(1)
            numer, denom, _align, d, _power, residual = moments.T
            assert (denom > 0).all() and (d > 0).all()
            estimate = {
                "wins": wins.sum(1).tolist(),
                "seed_wins": item["byseed"][j, :, l].tolist(),
                "P": (numer / denom).round(8).tolist(),
                "S": (1 - residual / d).round(8).tolist(),
            }
            if out["sources"] > 1:
                rates = (X @ wins.T) / (X @ n[:, None])
                estimate["win_ci95"] = interval(rates)
                estimate["m10_minus_1_ci95"] = interval(rates[:, 1] - rates[:, 0])
                estimate["consistent_minus_10_ci95"] = interval(
                    rates[:, 2] - rates[:, 1]
                )
            out[name + "_" + kind] = estimate
    return out


def contrast(table):
    ob, pl = table["triple_object"], table["triple_place"]
    n = ob["n"]
    X = bootstrap(n)
    out = {}
    for j, name in enumerate(("early", "full")):
        for l, kind in enumerate(("all7", "xyz")):
            diff = (ob["w"] - pl["w"])[j, l]
            scores = X @ diff.T / (X @ n[:, None])
            deltas = scores[:, 1] - scores[:, 0]
            out[name + "_" + kind] = {
                "net_wins_object_minus_place": diff.sum(-1).tolist(),
                "object_minus_place_ci95": interval(scores),
                "interaction_m10_minus_1": float((diff[1] - diff[0]).sum() / n.sum()),
                "interaction_ci95": interval(deltas),
            }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path(__file__).parent)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    f = a.folder
    table = read(f / "switch_goals_moments.json.gz")
    validate(table, read(f / "switch_moments.json.gz")["shared"])
    obj = {
        "terms": ["1", "10", "consistent"],
        "groups": {g: summary(table[g]) for g in GROUPS},
        "triple_difference": contrast(table),
    }
    output = f / "switch_goals.json"
    if a.write:
        output.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    assert json.loads(output.read_text()) == obj
    for g, x in obj["groups"].items():
        print(g, x["pairs"], x["sources"], x["offset_q25_q50_q75"])
        for kind in ("full_all7", "early_all7", "full_xyz", "early_xyz"):
            q = x[kind]
            print(
                kind,
                q["wins"],
                np.round(q["P"], 3),
                np.round(q["S"], 3),
                q.get("m10_minus_1_ci95"),
            )
    print(json.dumps(obj["triple_difference"]["full_all7"]))


if __name__ == "__main__":
    main()
