"""Recompute interleaved change-of-instruction scores from public numeric traces."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from report import get, q


def key(x):
    return (x["family"], x["layout"], x["when"], x["pair"])


def seconds(x):
    return x["elapsed"] / 1000 if x["ok"] else 12.0


def choice(x):
    return x.get("choice") == x["goal"]


def place(x):
    return x if x < 4 else 2


def matched(rows):
    p = defaultdict(list)
    for r in rows:
        p[key(r)[:-1]].append(r)
    result = []
    for g in p.values():
        if len(g) == 1:
            continue
        a, b = g
        assert (
            {a["pair"], b["pair"]} == {0, 1}
            and a["goal"] != b["goal"]
            and a["change"] != b["change"]
        )
        for k in ("was", "old", "init", "reset", "image"):
            assert a[k] == b[k]
        result.append((a, b))
    return result


def metrics(rows, direct):
    pairs = matched(rows)
    vs = [
        (x, direct[key(x)])
        for x in rows
        if x["ok"] and key(x) in direct and direct[key(x)]["ok"]
    ]

    def quant(k, p=0.5):
        return q((v.get(k) for v in rows), p)

    ok = [x for x in rows if x["ok"]]
    out = {
        "n": len(rows),
        "success": len(ok),
        "pairs": len(pairs),
        "both": sum(a["ok"] and b["ok"] for a, b in pairs),
        "same_pre_action": sum(a["hands"] == b["hands"] for a, b in pairs),
        "early_motion": sum(x["acted_early"] for x in rows),
        "early_motion_ok": sum(x["acted_early"] for x in ok),
        "early_touch": sum(x["touch_before"] for x in rows),
        "early_lift": sum(x["prior_lift"] for x in rows),
        "changed": sum(x["change"] for x in rows),
        "same_goal": sum(x["same_goal"] for x in rows),
        "wrong_lift": sum(x["wrong_lift"] is not None for x in rows),
        "wrong_place": sum(bool(x["wrong"]) for x in rows),
        "right_lift": sum(x["lift_tick"] > 0 for x in rows),
        "wrong_lift_and_ok": sum(x["wrong_lift"] is not None for x in ok),
        "end_still": sum(x["last"] == 1 for x in ok),
        "held": sum(x["held"] == 50 for x in ok),
        "held_site": sum(x["retained"] for x in ok),
        "touched_again": sum(x["recontact"] for x in ok),
        "mean_incl_timeout_s": round(sum(map(seconds, rows)) / len(rows), 5),
        "success_s": q(r["elapsed"] / 1000 for r in ok),
        "limits": [
            sum(x["elapsed"] <= v for x in ok) for v in (6000, 8000, 10000, 12000)
        ],
        "latency_ms": quant("movement"),
        "message_ms": quant("message"),
        "new_command_count": sum(x["first_new_command"] is not None for x in rows),
        "new_command_ms": [quant("first_new_command", p) for p in (0.5, 0.95)],
        "old_actions": sum(r["sent_previous"] for r in rows),
        "late_ticks": sum(x["late"] for x in rows),
        "step_count": sum(x["steps"] for x in rows),
        "stall_ms": max(x["worst"] for x in rows),
        "neutral": sum(x["idle"] for x in rows),
        "inferences": sum(x["calls"] for x in rows),
        "median_episode_visual_age_ms": q(x["age"][0] for x in rows if x["age"]),
        "median_episode_network_ms": q(x["motor"][0] for x in rows if x["motor"]),
        "matched": len(vs),
        "ratio": q(a["elapsed"] / b["elapsed"] for a, b in vs),
        "same_success_delta_s": q((a["elapsed"] - b["elapsed"]) / 1000 for a, b in vs),
    }
    if "reason" in rows[0]:
        out.update(
            was_right=sum(x.get("original") == x["old"] for x in rows),
            was_visible=sum("original" in x for x in rows),
            ongoing_motion=sum(
                x["acted_early"] and x["thinking_at_change"] for x in rows
            ),
            reuse=sum(x["reuse"] for x in rows),
            early_answer=sum("item" in x for x in rows),
            early_right=sum(x.get("item") == int(x["goal"] >= 3) for x in rows),
            early_new_motion=sum(x["moves_before_update_answer"] > 0 for x in rows),
            answers=sum("choice" in x for x in rows),
            chose_item=sum(
                int(x["choice"] >= 3) == int(x["goal"] >= 3)
                for x in rows
                if "choice" in x
            ),
            chose=sum(choice(x) for x in rows),
            both_choices=sum(choice(a) and choice(b) for a, b in pairs),
            correct_failed=sum(choice(x) and not x["ok"] for x in rows),
            wrong_success=sum(not choice(x) for x in ok),
            repeated_old=sum(
                x.get("choice") == x["was"] and not x["same_goal"] for x in rows
            ),
            monitored=sum(x["monitor"] >= 0 for x in rows),
            place_right=sum(x["monitor"] == place(x["goal"]) for x in rows),
            place_diff=sum(
                x["monitor"] >= 0 and x["monitor"] != place(x["choice"])
                for x in rows
                if "choice" in x
            ),
            tokens_old=quant("before"),
            reason_tokens_new=quant("reason"),
            reused_tokens=q(x["cached"] for x in rows if x["reuse"]),
            next_word_ms=[quant("time_to_first", p) for p in (0.5, 0.95)],
            answer_ms=[quant("delay", p) for p in (0.5, 0.95)],
        )
    else:
        out["discarded"] = sum(v["discarded"] for v in rows)
    return out


def cluster_series(rows, feature):
    # All repeated deadlines and both alternatives stay in their original reset.
    groups = defaultdict(list)
    for x in sorted(rows, key=key):
        groups[key(x)[:2]].append(feature(x))
    assert len({len(g) for g in groups.values()}) == 1
    return np.asarray(list(groups.values()), dtype=float).mean(1)


def interval(a):
    rng = np.random.default_rng(598220)
    ids = rng.integers(len(a), size=(20000, len(a)))
    lower, upper = np.quantile(a[ids].mean(1), [0.025, 0.975])
    return [round(float(t), 5) for t in (a.mean(), lower, upper)]


def compare(alts, ref):
    keys = set(map(key, ref)) & set(map(key, alts))
    a = sorted([x for x in alts if key(x) in keys], key=key)
    b = sorted([x for x in ref if key(x) in keys], key=key)
    assert len(keys) == len(a) == len(b) > 0
    both = []
    for x, y in zip(a, b, strict=True):
        assert key(x) == key(y)
        if x["ok"] and y["ok"]:
            both.append(x["elapsed"] / y["elapsed"])
    out = {
        "n": len(keys),
        "clusters": len({x["layout"] for x in a}),
        "overlap": len(both),
        "ratio": q(both),
        "gained": sum(x["ok"] and not y["ok"] for x, y in zip(a, b, strict=True)),
        "lost": sum(y["ok"] and not x["ok"] for x, y in zip(a, b, strict=True)),
    }
    functions = {
        "difference": lambda x: x["ok"],
        "seconds": seconds,
        "durable": lambda x: x["ok"] and x["held"] == 50,
    }
    if "reason" in a[0] and "reason" in b[0]:
        functions["choice"] = choice
    for name, f in functions.items():
        out[name] = interval(cluster_series(a, f) - cluster_series(b, f))
    return out


def slices(rows):
    extra = {
        **{
            k: [x for x in rows if x["family"] == k]
            for k in ("simple", "reuse", "decide")
        },
        **{f"t{t}": [x for x in rows if x["when"] == t] for t in (20, 36)},
    }
    for k, v in {"": rows, **extra}.items():
        if not v:
            continue
        yield k or "all", v
        if k in ("simple", "reuse", "decide"):
            continue
        for state, title in [(True, "switch"), (False, "keep")]:
            group = [x for x in v if x["change"] == state]
            if group:
                yield (k + "_" if k else "") + title, group


def evaluate(data):
    runs = data["runs"]
    ver = {}
    ids = {}
    direct = {key(x): x for x in runs.get("direct", [])}
    out = {}
    for name, rows in runs.items():
        assert len(set(map(key, rows))) == len(rows)
        for x in rows:
            layout = x["layout"]
            physical = (x["init"], x["reset"], x["image"])
            assert ids.setdefault(layout, physical) == physical
            label = tuple(x[k] for k in ("was", "old", "change", "goal"))
            assert ver.setdefault(key(x), label) == label
            assert x["change"] == (x["old"] != int(x["goal"] >= 3))
        out[name] = {k: metrics(v, direct) for k, v in slices(rows)}
        assert 2 * out[name]["all"]["pairs"] == len(rows)
        out[name]["intervals"] = {
            "success": interval(cluster_series(rows, lambda x: x["ok"])),
            "charged": interval(cluster_series(rows, seconds)),
        }
    assert len(ids) == len({v[0] for v in ids.values()})
    effects = {}
    if "role" in runs:
        for name, rows in runs.items():
            if name == "role":
                continue
            ref = dict(slices(rows))
            effects[name] = {
                k: compare(v, ref[k]) for k, v in slices(runs["role"]) if k in ref
            }
    return {
        "cohort": data["split"],
        "starts": len(ids),
        "methods": out,
        "role_minus": effects,
        "brief_minus": {
            k: compare(runs["brief"], v)
            for k, v in runs.items()
            if "brief" in runs and k != "brief"
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    args = p.parse_args()
    print(
        json.dumps(evaluate(get(args.path)), allow_nan=False, sort_keys=True, indent=1)
    )
