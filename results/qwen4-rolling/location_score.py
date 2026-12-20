"""Recompute the main and follow-up comparisons with NumPy alone. Distances are horizontal mm."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

MODES = ["blank_one", "blank_both", "axis_one", "axis_both", "xy_one", "xy_both"]
FOLLOWUP = ["xy_hide_hand", "xy_hide_context", "xy_hide_both"]
ESTIMATED = ["estimate_both", "estimate_only", "weak_both", "weak_only"]


def direction(z, cutoff=20.0):
    return np.where(np.abs(z) >= cutoff, np.sign(z), 0.0)


def same_signs(z, cutoff=20.0):
    h = direction(z, cutoff)
    return (h[:, 0] == h[:, 1]).all(axis=-1)


def measure(a):
    rows = a["rows"]
    assert len(rows) == 64 and a["modes"] in (
        MODES,
        MODES + FOLLOWUP,
        MODES + FOLLOWUP + ESTIMATED,
    )
    modes = a["modes"]
    assert a["config"]["order"] == [r["tag"] for r in rows]
    assert a["config"]["train"] == [i for i, r in enumerate(rows) if r["used"]]
    src = np.array([int(r["tag"].split("_")[0]) for r in rows])
    train = np.array([r["used"] for r in rows])
    test = np.array([not r["train"] for r in rows])
    assert (train.sum(), test.sum()) == (14, 48)
    assert len(set(src[test])) == 22 and len(set(src[train])) == 7
    assert not (set(src[train]) & set(src[test]))
    delta = np.array([r["dxy"] for r in rows])
    offset = np.array([r["reset_minus_feature"] for r in rows])[:, None]
    demos = np.array([r["demo_mm"] for r in rows])
    moves = np.array([r["move_mm"] for r in rows])
    assert moves.shape == (64, len(modes), 3, 4, 2, 2, 2) and np.isfinite(moves).all()
    # Actions start at the simulator hand. The cue sees the archived controller input.
    initial = np.stack([delta - offset, (delta - offset)[:, ::-1]], 1)
    axis = initial[:, :, 1] - initial[:, :, 0]
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    assert np.allclose(axis[:, 0], -axis[:, 1])
    separation = (
        (moves[..., 1, :] - moves[..., 0, :]) * axis[:, None, None, None]
    ).sum(-1)
    mean_sep = separation.mean((2, 3))
    assert mean_sep.shape == (64, len(modes), 2)
    margins = mean_sep.min(-1)
    per_seed = separation.mean(3).min(-1)
    d0 = initial[:, None, None, None]
    progress = np.linalg.norm(d0, axis=-1) - np.linalg.norm(d0 - moves, axis=-1)
    mean_gain = progress.mean((2, 3, 4, 5))
    both = margins > 10
    # Post-hoc. A correct relative order may occur even if a hand moves away.
    endpoint = moves.mean((2, 3))
    center_dist = np.linalg.norm(initial[:, None] - endpoint, axis=-1)
    drift = np.linalg.norm(endpoint[:, :, 0] - endpoint[:, :, 1, ::-1], axis=-1)
    closer = np.linalg.norm(initial[:, None], axis=-1) - center_dist
    opposite = closer[:, :, 0] * closer[:, :, 1, ::-1] < 0
    all_nearer = (center_dist < np.linalg.norm(initial[:, None], axis=-1)).all((-2, -1))
    nearer_than_alternative = (
        center_dist < np.linalg.norm(initial[:, None, :, ::-1] - endpoint, axis=-1)
    ).all((-2, -1))

    cuts = {}
    for k in (10, 20, 30):
        same = same_signs(delta, k) & test
        cuts[str(k)] = {
            "same_on_both_axes": int(same.sum()),
            "same_using_physics_hand": int(
                (same_signs(delta - offset, k) & test).sum()
            ),
            "pairs": [r["tag"] for r, flag in zip(rows, same, strict=True) if flag],
        }

    # An object request can occur in two pairs from one fork. Count its demo once.
    distinct = {}
    for j in np.flatnonzero(test):
        for p, request in enumerate(rows[j]["requests"]):
            key = (src[j], request)
            v = np.stack([delta[j, p], demos[j, p]])
            assert np.array_equal(distinct.setdefault(key, v), v)
    unique = np.stack(list(distinct.values()))
    assert len(unique) == 57
    begin, motion = unique.transpose(1, 0, 2)
    diagnostics = {
        "horizontal": cuts,
        "heldout_distinct_demonstrations": len(unique),
        "demo_median_hand_travel_mm": round(
            float(np.median(np.linalg.norm(motion, axis=-1))), 3
        ),
        "changed_code_if_static_target_after_demo": int(
            (direction(begin) != direction(begin - motion)).any(-1).sum()
        ),
        "max_reset_minus_feature_mm": round(
            float(np.linalg.norm(offset, axis=-1).max()), 5
        ),
    }

    for choice in ("estimate", "weak"):
        if not a.get(choice):
            continue
        fit = a[choice]
        folds = np.array(fit["cv_by_source_mm"])
        assert folds.shape == (7, 12)
        np.testing.assert_allclose(folds.mean(0), fit["cv_mean_mm"])
        k = (
            int(np.argmin(folds.mean(0)))
            if choice == "estimate"
            else fit["grid"].index([True, 0.0001])
        )
        assert k == fit["selection"]
        # Both the stored prediction and the truth here subtract the feature hand.
        actual = np.stack([delta, delta[:, ::-1]], axis=1)
        val = np.array(fit["dxy"])
        est = {}
        for name, mask in (("used", train), ("heldout", test)):
            err = np.linalg.norm(val[mask] - actual[mask], axis=-1)
            alt = np.linalg.norm(val[mask] - actual[mask][:, :, ::-1], axis=-1)
            est[name] = {
                "queries": err.size,
                "median_mm": round(float(np.median(err)), 3),
                "mean_mm": round(float(err.mean()), 3),
                "within_30mm": int((err <= 30).sum()),
                "nearer_to_requested": int((err < alt).sum()),
                "closer_all_four": int((err < alt).all((1, 2)).sum()),
            }
        diagnostics[choice] = {
            "selected_product_l2": fit["grid"][k],
            "cv_mean_mm": round(fit["cv_mean_mm"][k], 3),
            **est,
        }

    def counts(mask):
        table = {}
        for j, name in enumerate(modes):
            m = margins[mask, j]
            table[name] = {
                "pairs": len(m),
                "posthoc_same_position_median_delta_mm": round(
                    float(np.median(drift[mask, j])), 4
                ),
                "posthoc_same_position_delta_gt50": int((drift[mask, j] > 50).sum()),
                "posthoc_same_position_opposite_approach": int(opposite[mask, j].sum()),
                "posthoc_both_gt10_all_four_closer": int(
                    (both[mask, j] & all_nearer[mask, j]).sum()
                ),
                "posthoc_both_gt10_all_four_nearest_requested": int(
                    (both[mask, j] & nearer_than_alternative[mask, j]).sum()
                ),
                "both_gt0_10_50": [int((m > k).sum()) for k in (0, 10, 50)],
                "by_seed_gt10": (per_seed[mask, j] > 10).sum(0).tolist(),
                "original_gt10": int((mean_sep[mask, j, 0] > 10).sum()),
                "swap_gt10": int((mean_sep[mask, j, 1] > 10).sum()),
                "mean_distance_closed_mm": round(float(mean_gain[mask, j].mean()), 3),
                "median_worse_margin_mm": round(float(np.median(m)), 3),
                "per_trial_both_gt10_fraction": round(
                    float((separation[mask, j].min(-1) > 10).mean()), 5
                ),
            }
        return table

    # Pairwise differences; sources (not trials or seeds) are the sampling unit.
    s = src[test]
    groups, inv = np.unique(s, return_inverse=True)
    rng = np.random.default_rng(20261220)
    draws = rng.integers(0, len(groups), (10000, len(groups)))
    denom = np.bincount(inv)[draws].sum(-1)

    def ci(values):
        u = np.bincount(inv, weights=values)
        q = np.quantile(u[draws].sum(-1) / denom, [0.025, 0.975])
        return np.round([values.mean(), *q], 4).tolist()

    pairs = {}
    comparisons = [
        (1, 0),
        (3, 2),
        (5, 4),
        (2, 0),
        (3, 1),
        (4, 0),
        (5, 1),
        (4, 2),
        (5, 3),
    ]
    if len(modes) >= 9:
        comparisons.extend([(6, 5), (7, 5), (8, 5), (8, 7)])
    if len(modes) == 13:
        comparisons.extend(
            [(9, 1), (10, 1), (9, 5), (10, 7), (11, 1), (12, 1), (11, 5), (12, 7)]
        )
    for m, b in comparisons:
        shift = both[test, m].astype(int) - both[test, b].astype(int)
        pairs[modes[m] + "_minus_" + modes[b]] = {
            "gains_losses": [int((shift == i).sum()) for i in (1, -1)],
            "gt10_diff_and_95_pp": ci(100 * shift),
            "progress_diff_and_95_mm": ci(mean_gain[test, m] - mean_gain[test, b]),
        }
    difference = both[test, :6].astype(int) @ np.array([1, -1, 0, 0, -1, 1])
    return {
        "input_check": diagnostics,
        "used": counts(train),
        "heldout": counts(test),
        "comparisons": pairs,
        "xy_by_layout_interaction_pp": ci(100 * difference),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("location_rows.json.gz"))
    ap.add_argument("--check", type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    with gzip.open(args.data, "rt") as stream:
        result = measure(json.load(stream))
    if args.check:
        assert result == json.loads(args.check.read_text())
        print("All input, per-seed, endpoint and grouped comparisons agree.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
