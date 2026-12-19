"""Recalculate from anonymous numeric rows. Requires only Python and NumPy.
Order everywhere is (original site, replacement site) x (original text, new text).
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ARMS = ("keep", "baseline", "read_10_old", "read_10")
WORDS = ("back", "backthen", "floor", "floorthen")
UNIFORM = ("inside", "outside", "compact")
EXPECT = {"act": [1, -1, -1, 1], "land": [1, 1, -1, -1], "want": [1, -1, 1, -1]}
NREP = 5000


def simplify(obj):
    if isinstance(obj, dict):
        return {k: simplify(v) for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, list, tuple)):
        return [simplify(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 7)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


class Sample:
    def __init__(self, rows):
        self.rows = rows
        self.n = len(rows)
        groups, inv = np.unique([q["source"] for q in rows], return_inverse=True)
        self.ng = len(groups)
        draw = np.random.default_rng(20261219).integers(
            0, self.ng, size=(NREP, self.ng)
        )
        frequency = np.zeros((NREP, self.ng), int)
        np.add.at(frequency, (np.arange(NREP)[:, None], draw), 1)
        self.weight = frequency[:, inv].astype(float)
        assert self.n >= self.ng > 0 and self.weight.shape == (NREP, self.n)

    def interval(self, x, den=None):
        x = np.asarray(x, float)
        y = np.ones(self.n) if den is None else np.asarray(den, float)
        assert x.shape == y.shape == (self.n,)
        if not y.sum():
            return None
        div = self.weight @ y
        ok = div > 0
        res = (self.weight @ x)[ok] / div[ok]
        return [x.sum() / y.sum(), *np.quantile(res, [0.025, 0.975])]

    def cell(self, name, k):
        return np.array([v[name][k] for v in self.rows])

    def facts(self):
        return {"n": self.n, "sources": self.ng}


def language(z, offset=0):
    assert z.shape[-2:] == (2, 6) and np.isfinite(z).all()
    assert ((z[..., 4] >= 0) & (z[..., 4] <= 1)).all() and np.isin(
        z[..., 5], [-1, 0, 1, 2, 3]
    ).all()
    diff = (z[..., offset] - z[..., offset + 1]) * np.array([1, -1])
    return np.sign(diff.mean(-1)), diff


def greedy(z):
    pick = z[..., 5]
    return np.where(
        pick == -1, 0, np.where((pick == 0) | (pick == 2), 1, -1)
    ) * np.array([1, -1])


def all_four(sign, truth):
    assert sign.ndim == 2 and sign.shape[1] == 4
    right = sign == truth
    return {
        "by_cell": right.sum(0),
        "correct": right.sum(),
        "all": right.all(1).sum(),
        "ties": (sign == 0).sum(),
        "both_texts_fixed_image": right[:, :2].all(1).sum() + right[:, 2:].all(1).sum(),
    }


def contrast(x):
    a = x.reshape(-1, 2, 2)
    return (a[:, 0, 0] > a[:, 0, 1]) & (a[:, 1, 1] > a[:, 1, 0])


def questions(sample, key):
    out = {}
    for q, expected in {**EXPECT, "match": EXPECT["act"]}.items():
        if q not in sample.rows[0][key]:
            continue
        z = sample.cell(key, q)
        y = np.array(expected)
        pred, diff = language(z)
        alt, diff2 = language(z, 2)
        hi = greedy(z)
        agree = (np.sign(diff) == y[None, :, None]).all(-1)
        strict = (hi == y[None, :, None]).all(-1)
        good = pred == y
        item = {
            **all_four(pred, y),
            "fraction": sample.interval(good.mean(1)),
            "each_option_order": (diff * y[None, :, None] > 0).sum((0, 1)),
            "both_orders": agree.sum(),
            "both_orders_all": agree.all(1).sum(),
            "order_disagrees": (diff[..., 0] * diff[..., 1] < 0).sum(),
            "tie_on_any_order": (diff == 0).any(-1).sum(),
            "bare_letters": all_four(alt, y),
            "changed_on_bare": (pred != alt).sum(),
            "bare_both_orders": (diff2 * y[None, :, None] > 0).all(-1).sum(),
            "mass_median": np.median(z[..., 4]),
            "unforced_other_token": (hi == 0).sum(),
            "greedy_correct": (hi * y[None, :, None] > 0).sum(),
            "greedy_both_orders": strict.sum(),
            "greedy_all": strict.all(1).sum(),
            "positive": (pred > 0).sum(0),
        }
        if q in ("act", "match"):
            item["rank_pair"] = contrast(diff.mean(-1)).sum()
        out[q] = item
    if "want" in out:
        a, l, w = [language(sample.cell(key, k))[0] for k in EXPECT]
        both = (l == EXPECT["land"]) & (w == EXPECT["want"])
        correct = a == EXPECT["act"]
        comp = all_four(l * w, EXPECT["act"])
        oriented = {
            q: language(sample.cell(key, q))[1] * np.asarray(expected)[None, :, None]
            for q, expected in EXPECT.items()
        }
        reliable = (oriented["land"] > 0).all(-1) & (oriented["want"] > 0).all(-1)
        open_choices = [
            greedy(sample.cell(key, q)) * np.asarray(expected)[None, :, None]
            for q, expected in EXPECT.items()
        ]
        reliable_free = (open_choices[1] > 0).all(-1) & (open_choices[2] > 0).all(-1)
        comp["both_right_stable"] = reliable.sum()
        comp["both_right_stable_act_stably_wrong"] = (
            reliable & (oriented["act"] < 0).all(-1)
        ).sum()
        comp["native_both_right_stable"] = reliable_free.sum()
        comp["native_both_right_stable_act_stably_wrong"] = (
            reliable_free & (open_choices[0] < 0).all(-1)
        ).sum()
        comp["stable_coverage"] = (
            (oriented["land"].prod(-1) > 0) & (oriented["want"].prod(-1) > 0)
        ).sum()
        comp["stable_correct"] = (
            (oriented["land"].prod(-1) > 0)
            & (oriented["want"].prod(-1) > 0)
            & (l * w == EXPECT["act"])
        ).sum()
        comp.update(
            {
                "components_both_right": both.sum(),
                "both_right_action_wrong": (both & ~correct).sum(),
                "both_right_action_strictly_wrong": (
                    both & (a == -np.array(EXPECT["act"]))
                ).sum(),
                "delta_over_act": sample.interval(
                    ((l * w == EXPECT["act"]).astype(float) - correct).mean(1)
                ),
            }
        )
        out["compare"] = comp
        if "match" in out:
            direct_match, _ = language(sample.cell(key, "match"))
            match_ok = direct_match == EXPECT["act"]
            out["match"]["both_right_match_wrong"] = (both & ~match_ok).sum()
            out["match"]["delta_over_act"] = sample.interval(
                (match_ok.astype(float) - correct).mean(1)
            )
            out["match"]["delta_over_compare"] = sample.interval(
                (match_ok.astype(float) - (l * w == EXPECT["act"])).mean(1)
            )
    return out


def movement(sample, key, mode):
    v = sample.cell(key, mode)
    initial = np.array([q["four"] for q in v])
    open_n = np.array([q["nopen"] for q in v])
    assert (
        initial.shape == open_n.shape == (sample.n, 3, 4)
        and 0 <= open_n.min() <= open_n.max() <= 128
    )
    # Positive for OPEN in the scoring code only. Raw robot commands have the opposite sign.
    init = -initial.mean(1)
    avg = open_n.mean(1) / 128
    data = {
        **all_four(np.sign(init), EXPECT["act"]),
        "rank_pair": contrast(init).sum(),
        "open_by_cell": (init > 0).sum(0),
        "four_by_seed": [
            all_four(np.sign(-initial[:, s]), EXPECT["act"]) for s in range(3)
        ],
        "rate_128": avg.mean(0),
        "rate_per_seed": open_n.mean(0) / 128,
        "opening_count": open_n.sum((0, 1)),
        "rank_pair_128": contrast(avg).sum(),
        "majority_128": all_four(np.sign(avg - 0.5), EXPECT["act"]),
        "rank_first_only": (avg[:, 0] > avg[:, 1]).sum(),
        "rank_second_only": (avg[:, 2] < avg[:, 3]).sum(),
        "two_right_basket": ((avg[:, 0] > 0.5) & (avg[:, 1] < 0.5)).sum(),
        "two_right_outside": ((avg[:, 2] < 0.5) & (avg[:, 3] > 0.5)).sum(),
        "match_preference": sample.interval(
            ((avg[:, 0] - avg[:, 1]) + (avg[:, 3] - avg[:, 2])) / 2
        ),
        "basket_old_minus_new": sample.interval(avg[:, 0] - avg[:, 1]),
        "outside_old_minus_new": sample.interval(avg[:, 2] - avg[:, 3]),
        "open_128_by_cell": [sample.interval(v) for v in avg.T],
    }
    return data


def order(sample, key):
    n = sample.cell(key, "order")
    assert n.shape == (sample.n, 3, 4, 2, 4) and 0 <= n.min() <= n.max() <= 128
    for k, a, t in (("roll", 1, 3), ("aligned", 0, 0)):
        counts = np.array([r[key][k]["nopen"] for r in sample.rows])
        assert np.array_equal(n[:, :, :, a, t], counts)
    rates = n.mean(1).reshape(sample.n, 2, 2, 2, 4) / 128
    delta = rates[:, :, 1] - rates[:, :, 0]
    out = {
        **sample.facts(),
        "modes": ["current", "history_vlm", "history_arm", "history_both"],
        "order": ["synchronous", "rolling"],
        "rates": rates.mean(0),
        "per_seed": n.mean(0) / 128,
        "desired_directions": ((delta[:, 0] < 0) & (delta[:, 1] > 0)).sum(0),
    }
    for site, name in enumerate(("above_basket", "outside")):
        effect = delta[:, site]
        syn, roll = effect[:, 0], effect[:, 1]
        out[name] = {
            "new_minus_old": [
                [sample.interval(effect[:, i, j]) for j in range(4)] for i in (0, 1)
            ],
            "change_order_current": sample.interval(roll[:, 0] - syn[:, 0]),
            "change_order_hist": sample.interval(roll[:, 3] - syn[:, 3]),
            "roll_restore_arm": sample.interval(roll[:, 2] - roll[:, 0]),
            "roll_restore_vlm": sample.interval(roll[:, 1] - roll[:, 0]),
            "roll_restore_arm_after_vlm": sample.interval(roll[:, 3] - roll[:, 1]),
            "roll_restore_vlm_after_arm": sample.interval(roll[:, 3] - roll[:, 2]),
            "difference_of_differences": sample.interval(
                (roll[:, 3] - roll[:, 0]) - (syn[:, 3] - syn[:, 0])
            ),
        }
    return out


def hidden(sample, key):
    n = sample.cell(key, "hidden")
    assert n.shape == (sample.n, 3, 2, 12) and 0 <= n.min() <= n.max() <= 128
    intact = np.array([r[key]["roll"]["nopen"] for r in sample.rows]).reshape(
        sample.n, 3, 2, 2
    )
    assert np.array_equal(n[:, :, :, [0, 3]], intact)
    p = n.mean(1) / 128
    delta = p[:, :, 3] - p[:, :, 0]
    out = {
        **sample.facts(),
        "masks": [0, 1, 510, 511, 2, 4, 8, 16, 32, 64, 128, 256],
        "lower_at_both": (delta < 0).all(1).sum(),
        "higher_at_both": (delta > 0).all(1).sum(),
        "desired_directions": ((delta[:, 0] < 0) & (delta[:, 1] > 0)).sum(),
        "opposite_directions": ((delta[:, 0] > 0) & (delta[:, 1] < 0)).sum(),
        "any_tie": (delta == 0).any(1).sum(),
        "per_seed": n.mean(0)[:, :, :4] / 128,
        "location_interaction": sample.interval(delta[:, 1] - delta[:, 0]),
    }
    for s, name in enumerate(("above_basket", "outside")):
        orig, last, visual, full = p[:, s, :4].T
        out[name] = {
            "rates": [sample.interval(x) for x in p[:, s].T],
            "delimiter_minus_old": sample.interval(last - orig),
            "regions_minus_old": sample.interval(visual - orig),
            "full_minus_old": sample.interval(full - orig),
            "regions_minus_delimiter": sample.interval(visual - last),
            "full_minus_regions": sample.interval(full - visual),
            "interaction": sample.interval(full - last - visual + orig),
            "changed_one_region_avg": sample.interval(p[:, s, 4:].mean(1) - orig),
            "lower": (full < orig).sum(),
        }
    return out


def panel(sample, key):
    out = {"questions": questions(sample, key)}
    for mode in ["now", "aligned", "roll"]:
        out[mode] = movement(sample, key, mode)
    return out


def swap(sample):
    fields = [r["feedback"] for r in sample.rows]
    f = np.array([q["four"] for q in fields])
    count = np.array([q["counts"] for q in fields])
    d = np.array([q["separated"] for q in fields])
    assert f.shape == count.shape == (sample.n, 3, 4, 4) and d.shape == (
        sample.n,
        3,
        4,
        6,
    )
    assert np.array_equal(d[:, :, :, [0, 3]], count[:, :, :, [0, 1]])
    assert min(count.min(), d.min()) >= 0 and max(count.max(), d.max()) <= 128
    # Dimensions after averaging the three policies: observed state path x text x feedback.
    p = (count.mean(axis=1) / 128).reshape(-1, 2, 2, 4)
    t = (d.mean(axis=1) / 128).reshape(-1, 2, 2, 6)
    z = (-f.mean(axis=1)).reshape(-1, 2, 2, 4)
    main = p[:, 0, 0]
    text = main[:, 0] - p[:, 0, 1, 0]
    linear = main[:, 0] - main[:, 1]
    overall_text = p[:, :, 0, ::3] - p[:, :, 1, ::3]
    overall_hist = p[..., 0] - p[..., 3]

    def reduced(delta):
        return sample.interval(delta.mean((1, 2)))

    return {
        "primary_feedback_order": [
            "original",
            "replacement_xyz",
            "replacement_rotation",
            "both",
        ],
        "per_cell": p.mean(0),
        "opening_count": count.sum((0, 1)),
        "base_rates": [sample.interval(x) for x in main.T],
        "text_only": sample.interval(text),
        "xyz_only": sample.interval(linear),
        "effect_gap": sample.interval(linear - text),
        "rotation_only": sample.interval(main[:, 0] - main[:, 2]),
        "bigger_xyz": (linear > text).sum(),
        "xyz_under_new": sample.interval(p[:, 0, 1, 0] - p[:, 0, 1, 1]),
        "mean_text_all": reduced(overall_text),
        "mean_feedback_all": reduced(overall_hist),
        "mean_observed_path_all": reduced(p[:, 0, :, ::3] - p[:, 1, :, ::3]),
        "mean_xyz_all": reduced(p[..., 0] - p[..., 1]),
        "mean_rotation_all": reduced(p[..., 0] - p[..., 2]),
        "mean_diff_xyz_vs_text_all": reduced(p[..., 0] - p[..., 1] - overall_text),
        "per_seed_reference": count[:, :, 0].mean(0) / 128,
        "per_seed_changed_text": count[:, :, 1, 0].mean(0) / 128,
        "four_text_flips": ((z[:, :, 0, ::3] > 0) != (z[:, :, 1, ::3] > 0)).sum(),
        "four_xyz_flips": ((z[..., 0] > 0) != (z[..., 1] > 0)).sum(),
        "separated_order": [
            "original",
            "direction",
            "length",
            "xyz",
            "last_only",
            "earlier_only",
        ],
        "separated": t.mean(0),
        "separated_all": t.mean((0, 1, 2)),
        "length_minus_direction": reduced(t[..., 2] - t[..., 1]),
        "last_minus_earlier": reduced(t[..., 4] - t[..., 5]),
    }


def names(sample):
    h = sample.cell("natural", "held")
    t = sample.cell("natural", "target")
    good = (h == 0) & (t == [0, 1, 0, 1])
    return {
        **sample.facts(),
        "held": (h == 0).sum(0),
        "target": (t == [0, 1, 0, 1]).sum(0),
        "both": good.sum(0),
        "held_unmatched": (h < 0).sum(),
        "target_unmatched": (t < 0).sum(),
        "held_new": (h[:, 1::2] == 0).sum(),
        "target_new": (t[:, 1::2] == 1).sum(),
        "joint_new": good[:, 1::2].sum(),
        "joint_new_both_sites": good[:, 1::2].all(1).sum(),
        "all_four": good.all(1).sum(),
    }


def response(sample):
    shift = sample.cell("response", "shift_mm")
    gap = sample.cell("response", "gap_mm")
    proj = sample.cell("response", "along_mm")
    cmd = sample.cell("response", "xyz_command_diff")
    assert np.isfinite(shift).all() and (gap > 0).all()
    assert (np.abs(proj) <= shift + 2e-6).all()
    return {
        **sample.facts(),
        "at_tenths": [1, 4, 10],
        "changed_all_rows": (sample.cell("response", "rows_changed") == 9).sum(),
        "changed_motion": (cmd > 0).sum(),
        "both_closed": sample.cell("response", "close_both").sum(),
        "median_shift_mm": np.median(shift, axis=0),
        "median_demo_mm": np.median(gap, axis=0),
        "median_along_mm": np.median(proj, axis=0),
        "mean_along_mm": [sample.interval(v) for v in proj.T],
        "same_direction": (proj > 0).sum(0),
        "opposite": (proj < 0).sum(0),
        "over_10mm": (shift > 10).sum(0),
    }


def opened_names(sample):
    table = {}
    for b, k in enumerate(ARMS):
        events = [
            r["watch"][b] for r in sample.rows if r["watch"][b]["open"] is not None
        ]
        h = np.array([m["held_name"] for m in events])
        t = np.array([m["target_name"] for m in events])
        assert all(m["held"] for m in events)
        both = (h == 0) & (t == (b % 2))
        wrong = np.asarray(
            [
                r["world"][k]["outcome"] == ("in" if b % 2 else "out")
                for r in sample.rows
                if r["watch"][b]["open"] is not None
            ]
        )
        table[k] = {
            "n": len(events),
            "held_correct": (h == 0).sum(),
            "target_correct": (t == b % 2).sum(),
            "both": both.sum(),
            "held_unmatched": (h < 0).sum(),
            "target_unmatched": (t < 0).sum(),
            "actual_wrong_side": wrong.sum(),
            "both_names_correct_wrong_side": (both & wrong).sum(),
        }
    return table


def closed(sample, field="world", arms=ARMS):
    out = sample.facts()
    rows = sample.rows
    world = [[r[field][k] for k in arms] for r in rows]
    y = np.array([[a["outcome"] for a in part] for part in world])
    inside = y == "in"
    ground = y == "out"
    assert np.isin(y, ["in", "out", "other"]).all()
    first = []
    for part in world:
        opens = []
        for a in part:
            assert (
                0 <= a["touch"] <= 5
                and a["on_basket_inside"] + a["on_floor_outside"] <= 5
            )
            stable = a["touch"] == 0 and a["drift_mm"] <= 10
            assert (stable and a["on_basket_inside"] >= 4) == (a["outcome"] == "in")
            assert (stable and a["on_floor_outside"] >= 4) == (a["outcome"] == "out")
            assert len(a["send_us"]) == 60 and min(a["send_us"]) > 0
            if a["first_open"] is not None:
                assert 0 <= a["first_open"] < 60
                opens.append(a["first_open"])
            else:
                opens.append(np.nan)
        first.append(opens)
    t = np.array(first)
    send = (
        np.array([[x["send_us"] for x in part] for part in world]).astype(float) / 1000
    )
    elapsed = np.array([[x["elapsed_ms"] for x in part] for part in world]) / 1000
    out.update(
        {
            "episodes": int(y.size),
            "open_count": np.isfinite(t).sum(0),
            "median_first_open_s": np.nanmedian(t, axis=0) / 10,
            "in": inside.sum(0),
            "out": ground.sum(0),
            "undetermined": (y == "other").sum(0),
            "wall_sum_s": elapsed.sum(),
            "sim_sum_s": y.size * 6,
            "send_ms": np.quantile(send, [0.5, 0.95, 0.99]),
            "wall_by_episode": np.quantile(elapsed, [0.5, 0.95, 0.99]),
        }
    )
    comparisons = (
        ("text", 0, 1),
        ("text_with_feedback", 2, 3),
        ("feedback_original", 0, 2),
        ("feedback_new", 1, 3),
    )
    if field == "world":
        out["cases_complete"] = (
            inside[:, 0] & inside[:, 1] & ground[:, 2] & ground[:, 3]
        ).sum()
    elif field == "uniform":
        out["arms"] = list(arms)
        out["repeats"] = [sum(x["uniform_repeat"] == k for x in rows) for k in arms]
        out["all_expected"] = (inside[:, 0] & ground[:, 1] & ground[:, 2]).sum()
        out["all_inside"] = inside.all(1).sum()
        comparisons = (
            ("explicit", 0, 1),
            ("inside_vs_compact", 0, 2),
            ("outside_vs_compact", 1, 2),
        )
    elif field == "phrasing":
        out["arms"] = list(arms)
        comparisons = [
            ("outside_vs_plainfloor", 1, 3),
            ("compact_vs_plainfloor", 2, 3),
            ("compact_vs_shortin", 2, 4),
            ("inside_vs_shortin", 0, 4),
        ]
        if len(arms) == 6:
            comparisons.append(("compact_vs_shortthen", 2, 5))
    elif field == "wording":
        out["arms"] = list(arms)
        comparisons = (
            ("add_second_back", 0, 1),
            ("add_second_floor", 2, 3),
            ("make_explicit_only", 0, 2),
            ("make_explicit_with_second", 1, 3),
        )
        old = np.array([r["world"]["baseline"]["outcome"] for r in rows])
        out["original_new"] = [(old == k).sum() for k in ("in", "out", "other")]
        out["in_to_out_from_original_new"] = ((old[:, None] == "in") & ground).sum(0)
        out["out_to_in_from_original_new"] = ((old[:, None] == "out") & inside).sum(0)
        out["outside_at_least_once"] = ground.any(1).sum()
        out["outside_every_time"] = ground.all(1).sum()
        out["always_inside"] = inside.all(1).sum()
    for name, i, j in comparisons:
        out[name] = {
            "inside_to_outside": (inside[:, i] & ground[:, j]).sum(),
            "outside_to_inside": (ground[:, i] & inside[:, j]).sum(),
            "to_outside_delta": sample.interval(
                ground[:, j].astype(float) - ground[:, i]
            ),
            "inside_delta": sample.interval(inside[:, j].astype(float) - inside[:, i]),
            "same_outcome": (y[:, i] == y[:, j]).sum(),
            "same_clear": ((y[:, i] == y[:, j]) & (y[:, i] != "other")).sum(),
        }
    return out


def warning(sample, when, arms=range(4)):
    indices = []
    statuses = []
    labels = []
    regrip = []
    events = []
    missed = {"no_open": 0, "not_held": 0, "unclear": 0}
    for j, r in enumerate(sample.rows):
        for b in arms:
            e = r["watch"][b]
            if e["open"] is None:
                missed["no_open"] += 1
                continue
            if not e["held"]:
                missed["not_held"] += 1
                continue
            y = e["outcome_1s"] if when == "early" else r["world"][ARMS[b]]["outcome"]
            if y == "other":
                missed["unclear"] += 1
                continue
            assert y in ("in", "out")
            labels.append((b % 2 == 0) != (y == "in"))
            statuses.append(bool(b % 2))
            events.append(e)
            regrip.append(e["reclosed"])
            indices.append(j)
    n = len(events)
    assert n + sum(missed.values()) == sample.n * len(arms)
    if not n:
        return {"n": 0, "skipped": missed}
    label = np.array(labels)
    idx = np.array(indices)

    def interval(a, mask):
        # Numerators and denominators are counts within an episode origin.
        return sample.interval(
            np.bincount(idx, weights=a, minlength=sample.n),
            np.bincount(idx, weights=mask, minlength=sample.n),
        )

    full = np.ones(n, bool)

    def result(alarm, valid=full):
        alarm = alarm.astype(bool)
        fp = alarm & valid & ~label
        tp = alarm & valid & label
        fn = ~alarm & valid & label
        tn = ~alarm & valid & ~label
        hits = tp | tn
        return {
            "answered": valid.sum(),
            "correct": hits.sum(),
            "TP": tp.sum(),
            "FP": fp.sum(),
            "FN": fn.sum(),
            "TN": tn.sum(),
            "accuracy": interval(hits, valid),
            "recall": interval(tp, valid & label),
            "false_alarm_rate": interval(fp, valid & ~label),
        }

    raw = {k: np.array([e[k] for e in events]) for k in EXPECT}
    parsed = {k: language(z) for k, z in raw.items()}
    mode = [parsed[k][0] for k in EXPECT]
    confident = [np.prod(parsed[k][1], axis=-1) > 0 for k in EXPECT]
    a, l, w = mode
    ca, cl, cw = confident
    direct = a < 0
    compare = l * w < 0
    flag = np.array(statuses)
    # Post-hoc leakage check. The original inclusion rule itself contrasts
    # releases before one second with releases afterwards.
    early = np.array([e["open"] < 10 for e in events])
    clock_alarm = flag == early
    out = {
        "n": n,
        "source_rows": len(set(idx)),
        "errors": label.sum(),
        "correct_releases": n - label.sum(),
        "skipped": missed,
        "reclosed": sum(regrip),
        "always": result(full),
        "changed_only": result(flag),
        "time_and_change": result(clock_alarm),
        "direct": result(direct),
        "compare": result(compare),
        "direct_strict": result(direct, ca),
        "compare_strict": result(compare, cl & cw),
        "direct_tied": (a == 0).sum(),
        "compare_tied": ((l == 0) | (w == 0)).sum(),
        "direct_vs_changed": interval(
            (label == direct).astype(float) - (label == flag), full
        ),
        "compare_vs_direct": interval(
            (label == compare).astype(float) - (label == direct), full
        ),
        "compare_vs_changed": interval(
            (label == compare).astype(float) - (label == flag), full
        ),
        "compare_vs_clock": interval(
            (label == compare).astype(float) - (label == clock_alarm), full
        ),
        "want_right": (((w > 0) == ~flag) & (w != 0)).sum(),
        "landing_right": (((l > 0) == ~(flag ^ label)) & (l != 0)).sum(),
    }
    # When the first generated token is not either letter, abstain in this check.
    greed = [greedy(raw[k]) for k in EXPECT]
    agree = [v.prod(-1) > 0 for v in greed]
    out["greedy_direct"] = result(greed[0][:, 0] < 0, agree[0])
    out["greedy_compare"] = result(
        greed[1][:, 0] * greed[2][:, 0] < 0, agree[1] & agree[2]
    )
    out["other_token"] = [(v == 0).sum() for v in greed]
    if "match" in events[0]:
        extra = np.array([e["match"] for e in events])
        m, diff = language(extra)
        mg = greedy(extra)
        bad = m < 0
        out["match"] = result(bad)
        out["match_strict"] = result(bad, diff.prod(-1) > 0)
        out["match_tied"] = (m == 0).sum()
        out["greedy_match"] = result(mg[:, 0] < 0, mg.prod(-1) > 0)
        out["match_other_token"] = (mg == 0).sum()
        out["match_vs_direct"] = interval(
            (label == bad).astype(float) - (label == direct), full
        )
        out["match_ms"] = np.quantile(
            [sum(e["match_ms"]) for e in events], [0.5, 0.95, 0.99]
        )
    out["single_ms"] = {
        k: np.quantile([e[k + "_ms"] for e in events], [0.5, 0.95, 0.99])
        for k in EXPECT
    }
    for typ, keys in (("direct_ms", ["act"]), ("compare_ms", ["land", "want"])):
        times = [sum(sum(e[k + "_ms"]) for k in keys) for e in events]
        out[typ] = np.quantile(times, [0.5, 0.95, 0.99])
    if when == "early":
        out["last_touch_ms"] = np.quantile(
            [e["last_touch_ms"] for e in events], [0.5, 0.95, 0.99]
        )
    return out


def subset(rows, key="natural"):
    sample = Sample(rows)
    return {
        **sample.facts(),
        "language": questions(sample, key),
        "action": movement(sample, key, "roll"),
    }


def direct_projection(rows):
    """Per-step winners and two supplied candidate names. The names are scored only."""
    all_top = np.asarray([[v["top"] for v in r["vocab"]] for r in rows])
    assert all_top.shape == (23, 4, 60) and ((all_top >= 0) & (all_top < 248320)).all()

    def counts(ids):
        return {f"id{int(i)}": int((ids == i).sum()) for i in np.unique(ids)}

    at = []
    for r in rows:
        for b, e in enumerate(r["watch"]):
            if e["open"] is None:
                continue
            assert r["vocab"][b]["top"][e["open"]] == e["first_token"]
            at.append(e["first_token"])
    report = {
        "positions": all_top.size,
        "top": counts(all_top),
        "release_top": counts(np.array(at)),
        "verified": len(at),
    }
    for epoch in ("start", "release"):
        x = np.asarray(
            [[v[epoch] for v in r["vocab"][:2]] for r in rows if r["two_objects"]]
        )
        assert x.shape == (13, 2, 2, 4)
        ranks = x[:, :, 1, :]
        assert (ranks >= 1).all() and (ranks <= 248320).all()
        base = {"median_ranks": np.median(ranks, axis=0)}
        for j, mode in [(0, "space"), (2, "bare")]:
            margin = x[:, :, 0, j + 1] - x[:, :, 0, j]
            base[mode] = {
                "new_higher": (margin > 0).sum(0),
                "ties": (margin == 0).sum(0),
            }
            if epoch == "start":
                base[mode].update(
                    both_correct=((margin[:, 0] < 0) & (margin[:, 1] > 0)).sum(),
                    nearer_new=(margin[:, 1] > margin[:, 0]).sum(),
                )
        report[epoch] = base
    return report


def changed_images(rows):
    neutral = np.array([r["picture"]["neutral"] for r in rows])
    ids = np.asarray([r["i"] for r in rows])
    z = np.asarray([r["picture"]["swaps"] for r in rows])
    assert z.shape == (13, 2, 3) and np.isin(z[:, :, 1:], [-1, 0, 1, 2]).all()
    for j, k in enumerate((6, 7)):
        assert np.array_equal(z[:, j, 0], np.roll(ids, -k))
    report = {"n": len(rows), "neutral_held_correct": (neutral == 0).sum()}
    for key, answer in zip(("held", "target"), (z[:, :, 1], z[:, :, 2]), strict=True):
        report[key] = {
            name: {
                "each": (answer == v).sum(0),
                "total": (answer == v).sum(),
                "both": (answer == v).all(1).sum(),
            }
            for v, name in [
                (0, "first_text"),
                (1, "second_text"),
                (2, "picture"),
                (-1, "other"),
            ]
        }
    return report


def variants(rows):
    arms = ["inside", "outside", "compact", "plainfloor", "shortin"]
    if all(v["two_objects"] for v in rows):
        arms.append("shortthen")
    merged = [
        {"source": r["source"], "phrasing": r["uniform"] | r["variant"]} for r in rows
    ]
    out = closed(Sample(merged), "phrasing", arms)
    offsets = np.array([q["phrasing_motion"] for q in rows])
    out["initial_rows_changed"] = (offsets[:, :, 0] == 9).sum(0)
    out["initial_translation_changed"] = (offsets[:, :, 1] > 0).sum(0)
    out["median_hand_distance_mm_1s"] = np.median(offsets[:, :, 2], axis=0)
    return out


def target_contacts(rows):
    out = {}
    for parent, arm in (
        ("world", "baseline"),
        ("wording", "backthen"),
        ("wording", "floorthen"),
        ("uniform", "compact"),
        ("variant", "shortthen"),
    ):
        events = [r["second_contact"][arm] for r in rows]
        for event in events:
            first, n = event["first_ms"], event["count"]
            assert isinstance(event["in_basket"], bool)
            assert 0 <= event["on_floor"] <= 301
            assert 0 <= event["contact_off_floor"] <= min(n, 301 - event["on_floor"])
            assert 0 <= n - event["contact_off_floor"] <= event["on_floor"]
            assert event["peak_mm"] >= 0
            assert (
                first is None and n == 0 and event["original_contact_at_first"] is None
            ) or (
                first is not None
                and 0 < first <= 6000
                and first % 20 == 0
                and 0 < n <= 301 - first // 20
                and isinstance(event["original_contact_at_first"], bool)
            )
        floor = [r[parent][arm]["outcome"] == "out" for r in rows]
        out[arm] = {
            "runs": len(rows),
            "first_on_floor": sum(floor),
            "contact": sum(e["count"] > 0 for e in events),
            "contact_while_first_still_held": sum(
                e["original_contact_at_first"] is True for e in events
            ),
            "contact_off_floor": sum(e["contact_off_floor"] > 0 for e in events),
            "in_basket": sum(e["in_basket"] for e in events),
            "first_on_floor_and_contact": sum(
                f and e["count"] > 0 for f, e in zip(floor, events, strict=True)
            ),
            "first_on_floor_and_second_in_basket": sum(
                f and e["in_basket"] for f, e in zip(floor, events, strict=True)
            ),
        }
    return out


def later_outcomes(rows):
    result = {}
    for arm in ("demo", "baseline", "shortthen"):
        runs = [r["later"][arm] for r in rows]
        for e in runs:
            assert e["steps"] == 140 or arm == "demo" and e["steps"] in [110, 120, 130]
            for field in ("contact_ms", "contact_off_floor_ms"):
                stamps = e[field]
                assert sorted(set(stamps)) == stamps
                assert all(t % 20 == 0 and 0 < t <= 100 * e["steps"] for t in stamps)
            assert set(e["contact_off_floor_ms"]).issubset(e["contact_ms"])
            assert len(e["contact_off_floor_ms"]) <= 5 * e["steps"] + 1 - e["on_floor"]
            for obj in ("first", "second"):
                o = e[obj]
                clear = o["touch"] == 0 and o["drift_mm"] <= 10
                expected = (
                    "in"
                    if clear and o["on_basket_inside"] >= 4
                    else "out"
                    if clear and o["on_floor_outside"] >= 4
                    else "other"
                )
                assert o["outcome"] == expected
        summary = {
            "n": len(runs),
            "first": {
                v: sum(e["first"]["outcome"] == v for e in runs)
                for v in ("in", "out", "other")
            },
            "second": {
                v: sum(e["second"]["outcome"] == v for e in runs)
                for v in ("in", "out", "other")
            },
            "both": sum(
                e["first"]["outcome"] == "out" and e["second"]["outcome"] == "in"
                for e in runs
            ),
            "max_rise_mm": max(e["peak_mm"] for e in runs),
        }
        for field in ("contact_ms", "contact_off_floor_ms"):
            first_times = [e[field][0] for e in runs if e[field]]
            summary[field] = {
                "n": len(first_times),
                "by_6s": sum(t <= 6000 for t in first_times),
                "after_6s": sum(any(t > 6000 for t in e[field]) for e in runs),
                "first_min_median_max": np.quantile(first_times, [0, 0.5, 1])
                if first_times
                else None,
            }
        if arm == "demo":
            starts = [e["held_ms"][0] for e in runs]
            summary["reported_hold_min_median_max_ms"] = np.quantile(
                starts, [0, 0.5, 1]
            )
            summary["reported_by_6s"] = sum(t <= 6000 for t in starts)
            summary["max_replay_error_mm"] = max(e["peak_hand_error_mm"] for e in runs)
        else:
            answered = np.array([e["names"] for e in runs])
            assert answered.shape == (13, 2) and np.isin(answered, [-1, 0, 1]).all()
            summary["names"] = {
                k: (answered == v).sum(0)
                for k, v in [("new", 1), ("original", 0), ("other", -1)]
            }
            summary["new_at_both"] = (answered == 1).all(axis=1).sum()
            summary["elapsed_s"] = sum(e["elapsed_ms"] for e in runs) * 0.001
            summary["first_out_at_both"] = sum(
                row["world" if arm == "baseline" else "variant"][arm]["outcome"]
                == "out"
                and row["later"][arm]["first"]["outcome"] == "out"
                for row in rows
            )
            summary["first_touched_again_after_floor"] = sum(
                row["world" if arm == "baseline" else "variant"][arm]["outcome"]
                == "out"
                and row["later"][arm]["held_last_ms"] > 6000
                for row in rows
            )
        result[arm] = summary
    return result


def exposure(bits):
    a = np.asarray(bits)
    assert a.dtype == np.bool_ and a.shape == (453, 8)
    keys = (
        "object_suite",
        "compact",
        "compact_casefold",
        "outside_word",
        "floor_word",
        "basket_word",
        "shortin_casefold",
        "plainfloor_casefold",
    )
    return {
        k: {"n": len(sub), **dict(zip(keys, sub.sum(0), strict=True))}
        for k, sub in [("all", a), ("object", a[a[:, 0]])]
    }


def repeated_readouts(rows):
    names = np.array(
        [
            [[v["watch"][1]["held_name"], v["watch"][1]["target_name"]]]
            + [m["names"] for m in v["repeat"][:2]]
            for v in rows
        ]
    )
    assert names.shape == (13, 3, 2)
    ok = names == [0, 1]
    report = {
        "n": len(rows),
        "correct_each": ok.sum(0),
        "both_each": ok.all(2).sum(0),
        "all_three": ok.all(1).sum(0),
        "both_all_three": ok.all((1, 2)).sum(),
        "same_class_all_three": (names == names[:, 0:1]).all(1).sum(0),
    }
    milk = next(v["repeat"] for v in rows if v["i"] == 23)
    groups = np.array([m["equivalence"] for m in milk])
    assert groups.shape == (8, 12, 3)
    keys = ["post1", "post6", "held", "target"] + [
        f"{a}{b}" for a in ("act", "land", "want", "match") for b in (0, 1)
    ]
    counts = {
        k: [np.unique(y).size for y in groups[:, i].T] for i, k in enumerate(keys)
    }
    res = {
        "distinct": counts,
        "n": len(milk),
        "correct_names": (np.array([m["names"] for m in milk]) == [0, 1]).sum(0),
    }
    for q in ("act", "land", "want", "match"):
        result, delta = language(np.array([m[q] for m in milk]))
        res[q] = {
            "positive_each": (delta > 0).sum(0),
            "negative_each": (delta < 0).sum(0),
            "ties_each": (delta == 0).sum(0),
            "positive": (result > 0).sum(),
            "negative": (result < 0).sum(),
            "ties": (result == 0).sum(),
            "order_agrees": (delta.prod(1) > 0).sum(),
        }
    report["milk"] = res
    scores = next(v["repeat_cosines"] for v in rows if v["i"] == 23)
    assert all(
        len(vals) == 28 and min(vals) >= -1 and max(vals) <= 1
        for vals in scores.values()
    )
    res["min_cosine"] = {k: min(scores[k]) for k in keys}
    return report


def summarize(data):
    assert data["version"] == 1
    rows = data["rows"]
    assert [r["i"] for r in rows] == list(range(46))
    main = [r for r in rows if r["basket"]]
    other = [r for r in rows if not r["basket"]]
    strict = [r for r in main if all(s[0] and s[1] for s in r["check"])]
    diff = [r for r in main if r["two_objects"]]
    same = [r for r in main if not r["two_objects"]]
    assert (len(main), len(other), len(strict), len(diff)) == (23, 23, 21, 13)
    sample = Sample(main)
    assert sample.ng == 21
    repeats = [[r["start_group"], r["i"]] for r in rows if r["start_group"] != r["i"]]
    assert repeats == [[21, 26]]
    unique_rows = [r for r in main if r["i"] == r["start_group"]]
    unique_sample = Sample(unique_rows)
    assert unique_sample.n == 22 and unique_sample.ng == 21
    assert (
        data["integrity"]["forced_equal"] == 1560
        and data["integrity"]["repeat_raw_equal"] == 196
    )
    assert data["milk"]["exact"] == 130 and len(data["milk"]["cases"]) == 17
    episodes = [e for r in main for e in r["watch"]]
    opened = sum(e["open"] is not None for e in episodes)
    assert len(episodes) == 92 and data["check_watch"]["forced_equal"] == 6 * opened
    assert data["check_match"]["forced_equal"] == 2 * (8 * len(main) + 2 * opened)
    assert data["check_repeat"]["forced_equal"] == 144
    assert data["check_picture"]["forced_equal"] == 65
    fresh = Sample([r for r in main if r["i"] != 23])
    stats = {
        "version": 1,
        "integrity": data["integrity"],
        "check_watch": data["check_watch"],
        "check_repeat": data["check_repeat"],
        "check_picture": data["check_picture"],
        "changed_images": changed_images(diff),
        "training_words": exposure(data["training_words"]),
        "variants": variants(main),
        "variants_switch": variants(diff),
        "target_contacts": target_contacts(diff),
        "later_outcomes": later_outcomes(diff),
        "variants_same": variants(same),
        "variants_unique": variants(unique_rows),
        "variants_heldout_task": variants([v for v in main if v["novel"]]),
        "variants_heldout_demo": variants([v for v in main if not v["novel"]]),
        "projection": direct_projection(main),
        "repeated_answers": repeated_readouts(diff),
        "check_match": data["check_match"],
        "hidden_max_difference": data["hidden_max_difference"],
        "order_max_difference": data["order_max_difference"],
        "n_open": opened,
        "n_audit": len(rows) * 2,
        "main": sample.facts(),
        "same_start": repeats,
        "unique_start": {
            "natural": subset(unique_rows),
            "direct": subset(unique_rows, "direct"),
            "closed": closed(unique_sample),
            "warning": warning(unique_sample, "early"),
            "feedback": swap(unique_sample),
            "hidden": hidden(unique_sample, "natural"),
        },
        "heldout_tasks": subset([r for r in main if r["novel"]]),
        "heldout_demos": subset([r for r in main if not r["novel"]]),
        "strict": subset(strict),
        "same_object": subset(same),
        "change_object": subset(diff),
        "other": subset(other),
        "names": names(Sample(diff)),
        "names_real_switch": opened_names(Sample(diff)),
        "natural": panel(sample, "natural"),
        "direct": panel(sample, "direct"),
        "response": response(sample),
        "response_switch": response(Sample(diff)),
        "response_same": response(Sample(same)),
        "response_unique": response(unique_sample),
        "difference": swap(sample),
        "difference_new": swap(fresh),
        "order": {k: order(sample, k) for k in ("natural", "direct")},
        "hidden": {
            k: {
                name: hidden(Sample(subset_rows), k)
                for name, subset_rows in (
                    ("all", main),
                    ("strict", strict),
                    ("switch", diff),
                    ("same", same),
                )
            }
            for k in ("natural", "direct")
        },
        "closed": closed(sample),
        "closed_except_milk": closed(fresh),
        "closed_strict": closed(Sample(strict)),
        "closed_same": closed(Sample(same)),
        "closed_switch": closed(Sample(diff)),
        "words": closed(Sample(diff), "wording", WORDS),
        "uniform": closed(sample, "uniform", UNIFORM),
        "uniform_same": closed(Sample(same), "uniform", UNIFORM),
        "uniform_switch": closed(Sample(diff), "uniform", UNIFORM),
        "uniform_unique": closed(unique_sample, "uniform", UNIFORM),
        "watch_1s": warning(sample, "early"),
        "watch_6s": warning(sample, "end"),
        "watch_except_milk": warning(fresh, "early"),
        "watch_policy": warning(sample, "early", [0, 1]),
        "watch_intervention": warning(sample, "early", [2, 3]),
        "watch_original": warning(sample, "early", [0, 2]),
        "watch_new": warning(sample, "early", [1, 3]),
        "milk": data["milk"],
    }
    return simplify(stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    p.add_argument("--rows", type=Path, default=here / "grip_rows.json.gz")
    p.add_argument("--report", type=Path, default=here / "grip_results.json")
    p.add_argument("--create", action="store_true")
    a = p.parse_args()
    with gzip.open(a.rows, "rt", encoding="utf8") as f:
        stats = summarize(json.load(f))
    if a.create:
        with a.report.open("x", encoding="utf8") as f:
            json.dump(stats, f, allow_nan=False, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        assert json.loads(a.report.read_text()) == stats
        print("Recomputed all fields.")
    for k in ("in", "out", "undetermined"):
        print(k, stats["closed"][k])
    for k in ("direct", "compare", "changed_only"):
        print(k, stats["watch_1s"][k])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
