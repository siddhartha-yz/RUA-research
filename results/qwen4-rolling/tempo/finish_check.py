"""Check exact task pairing, measured deadlines and fixed-decision replays."""

import argparse
import json
from pathlib import Path

import numpy as np

from pulse_stats import image_matches, paid
from report import get


def read(*names):
    result = {}
    for stem in names:
        data = get(Path(stem + ".gz"))
        assert result.keys().isdisjoint(data)
        result.update(data)
    return result


def align(runs, start, count):
    order = [(start + i, j) for i in range(count) for j in range(8)]
    for records in runs.values():
        records.sort(key=lambda x: (x["layout"], x["pair"]))
        assert [(x["layout"], x["pair"]) for x in records] == order
    for rows in zip(*runs.values(), strict=True):
        for key in ("init", "reset", "question", "goal"):
            assert len({r[key] for r in rows}) == 1
        assert all(image_matches(rows[0], r) for r in rows[1:])


def interval(a, bootstrap):
    return np.round([a, *np.quantile(bootstrap, [0.025, 0.975])], 5).tolist()


def draws(count):
    return np.random.default_rng(710389).integers(count, size=(10000, count))


def summary(rows, reference=None):
    n = len(rows) // 8
    assert all(0 < r["steps"] <= 240 and 0 <= r["held"] <= 50 for r in rows)
    assert all(not r["ok"] or r["elapsed"] <= 12000 for r in rows)
    costs = np.array(list(map(paid, rows))).reshape(n, 8)
    ok = np.array([r["ok"] for r in rows], dtype=int).reshape(n, 8)
    stable = [r["elapsed"] * 0.001 for r in rows if r["ok"]]
    idx = draws(n)
    x = {
        "n": len(rows),
        "success": int(ok.sum()),
        "by8": sum(a <= 8 for a in stable),
        "by10": sum(a <= 10 for a in stable),
        "percent": interval(100 * ok.mean(), 100 * ok.mean(1)[idx].mean(1)),
        "all8": int(ok.all(1).sum()),
        "strict": sum(r["ok"] and r["held"] == 50 for r in rows),
        "wrong_lift": sum(r["wrong_lift"] for r in rows),
        "safe_success": sum(r["ok"] and not r["wrong_lift"] for r in rows),
        "successful_median_s": round(float(np.median(stable)), 5) if stable else None,
        "charged_s": interval(costs.mean(), costs.mean(1)[idx].mean(1)),
        "late_ticks": sum(r["late"] for r in rows),
        "trials_with_late_ticks": sum(r["late"] > 0 for r in rows),
        "trials_with_command_at_least_50ms_late": sum(r["worst"] >= 50 for r in rows),
        "max_command_delay_ms": max(r["worst"] for r in rows),
        "ticks": sum(r["steps"] for r in rows),
        "jobs_ending_after_deadline": sum(r.get("finished", 0) > 12000 for r in rows),
    }
    if reference is not None:
        direct = np.array(list(map(paid, reference))).reshape(n, 8)
        ratio = costs.mean() / direct.mean()
        x["mean_ratio_to_known_goal"] = interval(
            ratio, costs.mean(1)[idx].mean(1) / direct.mean(1)[idx].mean(1)
        )
        x["clears_both_targets"] = bool(ok.mean() >= 0.9 and ratio <= 1.2)
    return x


def live():
    pm = read("pm-main", "pm-ora", "pm27-extra", "pm27-pi")
    rv = read("rv-A", "rv-Ora", "rv-Pi", "rv27-extra")
    am = read("am27-live")
    align(pm, 37300, 32)
    align(rv, 36300, 24)
    align(am, 39700, 32)
    assert set(pm) == {
        "locked",
        "old",
        "wait",
        "contact",
        "free",
        "strict",
        "movie",
        "off",
        "ora",
        "direct",
        "raw",
    }
    assert set(rv) == {
        "carry",
        "erase",
        "static",
        "direct_read",
        "erase_read",
        "movie",
        "movie16",
        "ora",
        "direct",
        "raw",
    }
    assert set(am) == {"carry"}
    for runs in (pm, rv, am):
        for label, rows in runs.items():
            for r in rows:
                if label in ("direct", "raw"):
                    assert r["base"] == "openpi"
                elif label == "ora":
                    assert r["base"] == "ora"
                else:
                    assert r["base"] == "qwen4" and r["mtp"]
                    assert r["weights"] == "896f035a2affad73"
                    assert r["readout"] == "9d550e9ea045f58b"
                    assert r["mode"] == ("movie" if label == "movie16" else label)
                    if runs is not pm:
                        assert r["fixed"] and r["prefix_tokens"] <= (
                            16 if label == "movie16" else 240
                        )
    prior = read("pm-pi")
    for label in ("direct", "raw"):
        assert len(prior[label]) == 48 and pm[label][:48] == prior[label]
    out = {
        tag: {k: summary(v, runs.get("direct")) for k, v in runs.items()}
        for tag, runs in [("permit", pm), ("reveal", rv), ("amount", am)]
    }
    for name, group in [("reveal", rv), ("amount", am)]:
        for label, trials in group.items():
            if trials[0]["base"] != "qwen4":
                continue
            out[name][label]["delivery"] = delivery(trials)
    out["reveal_timing_check"] = {}
    for a, b in [
        ("movie", "carry"),
        ("movie", "erase"),
        ("movie16", "carry"),
        ("movie", "movie16"),
        ("carry", "static"),
        ("direct_read", "erase_read"),
    ]:
        pairs = list(zip(rv[a], rv[b], strict=True))
        checks = {}
        for criterion, keep in [
            ("neither_missed_a_tick", lambda x: not x["late"]),
            ("both_max_delay_under_50ms", lambda x: x["worst"] < 50),
        ]:
            kept = [(x, y) for x, y in pairs if keep(x) and keep(y)]
            checks[criterion] = {
                "paired_n": len(kept),
                a: sum(x["ok"] for x, _ in kept),
                b: sum(y["ok"] for _, y in kept),
                "first_minus_second_mean_s": round(
                    float(np.mean([paid(x) - paid(y) for x, y in kept])), 5
                )
                if kept
                else None,
            }
        out["reveal_timing_check"][a + "-" + b] = checks
    for tag, part in (("previous", slice(48)), ("additional", slice(48, None))):
        out[tag] = {
            k: summary(pm[k][part], pm["direct"][part])
            for k in ("locked", "raw", "direct")
        }
    return out


def delivery(trials):
    """Describe the last signal actually received by the arm in a two-message run."""
    groups = {"missing": [], "correct": [], "wrong": []}
    for r in trials:
        if "choice" not in r:
            key = "missing"
        else:
            key = "correct" if r["choice"] == r["goal"] else "wrong"
        groups[key].append(r)
    result = {
        key: {"n": len(group), "success": sum(r["ok"] for r in group)}
        for key, group in groups.items()
    }
    result["missing_at_768"] = sum(r["final_tokens"] == 768 for r in groups["missing"])
    result["wrong_initial_item"] = sum(
        bool(r.get("pick_active")) and r["pick"] != int(r["goal"] >= 3) for r in trials
    )
    return result


def difference(a, b, metric):
    delta = np.array([metric(x) - metric(y) for x, y in zip(a, b, strict=True)])
    grouped = delta.reshape(-1, 8).mean(1)
    return interval(delta.mean(), grouped[draws(len(grouped))].mean(1))


def first_move(live):
    """Group only by the *original* tentative command, before any intervention."""
    signals = [e for e in live["events"] if e["kind"] == "approach" and e["active"]]
    assert len(signals) <= 1
    if not signals or not live["tentative_moves"]:
        return "no_tentative_move"
    item = int(live["goal"] >= 3)
    return "correct" if signals[0]["category"] == item else "wrong"


def amount(stem):
    """Secondary check. Did the soft readout and the hand change in the same direction?"""
    from amount_stats import check
    from pulse_stats import site

    groups = check(get(Path(stem + "-words.gz")), get(Path(stem + "-phys.gz")))
    rows = [{r["mode"]: r for r in g} for g in groups]
    assert len(rows) == (32 if stem.endswith("dev") else 256)
    out = {
        "n": len(rows),
        "matching_first_80_steps": len(rows),
        "requests": sum(2 + 2 * int(g["same"]["begin"]["valid"]) for g in rows),
        "restored_frames_by_arm": {
            k: sum(len(g[k]["physical"]["restored"]) for g in rows) for k in rows[0]
        },
    }
    out["top_other_target"] = {
        k: sum(g[k]["pred"] == g[k]["physical"]["other"] for g in rows) for k in rows[0]
    }

    def directional(x, y, *, reverse=False):
        original, opposite = x["goal"], x["physical"]["other"]
        assert original != opposite and site(original) != site(opposite)
        u, v = (y, x) if reverse else (x, y)
        moved = u["physical"]["ok"] and v["physical"]["correct_other"]
        readout = u["pred"] == original and v["pred"] == opposite
        verbal = u["first"] == site(original) and v["first"] == site(opposite)
        return {
            "hand": moved,
            "readout": readout,
            "word": verbal,
            "hand_and_readout": moved and readout,
            "hand_and_word": moved and verbal,
            "hand_readout_word": moved and readout and verbal,
        }

    for a, b in [("placebo", "flip"), ("same", "repeat"), ("same", "placebo")]:
        pairs = [(g[a], g[b]) for g in rows]
        result = out[a + "-" + b] = {
            "both_returned": sum(
                x["pred"] is not None and y["pred"] is not None for x, y in pairs
            ),
            "changed_top_choice_with_both": sum(
                x["pred"] is not None
                and y["pred"] is not None
                and x["pred"] != y["pred"]
                for x, y in pairs
            ),
        }
        for reverse, label in [(False, "to_other"), (True, "to_original")]:
            stats = [directional(x, y, reverse=reverse) for x, y in pairs]
            result[label] = {k: sum(int(r[k]) for r in stats) for k in stats[0]}
    return out


def by_direction(actual, arm):
    out = {}
    for label in ("correct", "wrong", "no_tentative_move"):
        rows = [r for a, r in zip(actual, arm, strict=True) if first_move(a) == label]
        out[label] = {
            "n": len(rows),
            "by8": sum(r["ok"] and r["steps"] <= 160 for r in rows),
            "success": sum(r["ok"] for r in rows),
            "wrong_lift": sum(r["wrong_lift"] for r in rows),
        }
    assert sum(x["n"] for x in out.values()) == len(arm)
    return out


def fork(method):
    actual = read("pm-main" if method == "locked" else "pm27-extra")[method]
    arms = read("pm27-" + method)
    names = {"identical", "wait", "no_place", "no_final"}
    if method != "locked":
        names.update(("free", "firm", "invert"))
    assert set(arms) == names
    align(dict(timed=actual, **arms), 37300, 32)
    base = arms["identical"]
    for a, b in zip(actual, base, strict=True):
        assert all(a[k] == b[k] for k in ("steps", "wrong_lift"))
        assert a["actions"] == b["motion"]
        if a["ok"] != b["ok"]:
            assert a["elapsed"] > 12000 and b["ok"]
    out = {
        "identical_motion_trials": len(base),
        "trials_using_saved_motor_rgb": sum(r["restored"] > 0 for r in base),
        "motor_rgb_frames_restored": sum(r["restored"] for r in base),
        "at_deadline_only": sum(
            a["ok"] != b["ok"] for a, b in zip(actual, base, strict=True)
        ),
    }
    for name, rows in arms.items():
        assert all(r["elapsed"] == 50 * r["steps"] for r in rows)
        matched = list(zip(base, rows, strict=True))
        both = [(a, b) for a, b in matched if a["ok"] and b["ok"]]
        out[name] = {
            "success": sum(r["ok"] for r in rows),
            "by8": sum(r["ok"] and r["steps"] <= 160 for r in rows),
            "by10": sum(r["ok"] and r["steps"] <= 200 for r in rows),
            "held": sum(r["ok"] and r["held"] == 50 for r in rows),
            "wrong_lift": sum(r["wrong_lift"] for r in rows),
            "safe_success": sum(r["ok"] and not r["wrong_lift"] for r in rows),
            "mean_sim_seconds": round(float(np.mean(list(map(paid, rows)))), 5),
            "original_only": sum(a["ok"] and not b["ok"] for a, b in matched),
            "branch_only": sum(b["ok"] and not a["ok"] for a, b in matched),
            "different_actions": sum(a["motion"] != b["motion"] for a, b in matched),
            "both_success": len(both),
            "both_original_faster": sum(a["steps"] < b["steps"] for a, b in both),
            "both_same_steps": sum(a["steps"] == b["steps"] for a, b in both),
            "both_original_slower": sum(a["steps"] > b["steps"] for a, b in both),
            "original_minus_branch": {
                "success_pp": difference(base, rows, lambda r: 100 * int(r["ok"])),
                "by8_pp": difference(
                    base, rows, lambda r: 100 * int(r["ok"] and r["steps"] <= 160)
                ),
                "sim_seconds": difference(base, rows, paid),
                "wrong_lift_pp": difference(
                    base, rows, lambda r: 100 * int(r["wrong_lift"])
                ),
                "safe_success_pp": difference(
                    base, rows, lambda r: 100 * int(r["ok"] and not r["wrong_lift"])
                ),
            },
        }
        if method != "locked":
            out[name]["by_original_direction"] = by_direction(actual, rows)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "part", choices=("live", "locked", "contact", "strict", "am27", "am27-dev")
    )
    arg = p.parse_args().part
    if arg.startswith("am27"):
        data = amount(arg)
    else:
        data = live() if arg == "live" else fork(arg)
    print(json.dumps(data, indent=1, sort_keys=True, allow_nan=False))
