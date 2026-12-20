"""Query efficiency and clustered, paired uncertainty across starting layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from report import get, q
from trust_conditions import DEV, GROUPS, ITEMS, NAMES, TEST, N, conditions


def cost(x):
    return (x["steps"] if x["ok"] else 200) / 20


def rate(x):
    return 20 * x["q"] / (x["steps"] - x["lag"])


def clean(x):
    return not (x["overlap"] or x["touch"] or x["held"])


def trigger(x):
    return any(x["t"] < v <= x["t"] + 3 for v in x["extras"])


def summarize(rows):
    def sumof(k):
        return sum(x[k] for x in rows)

    def per(k):
        return round(sumof(k) / len(rows), 5)

    def med(k):
        return q([x[k] for x in rows])

    successes = [x for x in rows if x["ok"]]
    td = sumof("trigger_ms")
    qd = sumof("query_ms")
    pd = sumof("pixels_ms")
    return {
        "n": len(rows),
        "complete": len(successes),
        "kept": sum(x["still"] == 50 for x in rows),
        "also_lifted": sumof("extra"),
        "clean": sum(clean(x) for x in rows),
        "clean_done": sum(clean(x) for x in successes),
        "charged_s": round(sum(map(cost, rows)) / len(rows), 5),
        "success_s": q([cost(x) for x in successes]),
        "all_queries": sumof("q"),
        "q_by_4": sumof("q80"),
        "per_task": per("q"),
        "active_hz": round(float(np.mean(list(map(rate, rows)))), 6),
        "interrupted": sum(len(x["extras"]) for x in rows),
        "asked": sumof("gate"),
        "unused": sum(x.get("skipped", 0) for x in rows),
        "trigger_150": sum(trigger(x) for x in rows),
        "first_was_extra": sumof("first_extra"),
        "first_fresh_action_ms": round(50 * per("latency"), 4),
        "mean_input_ms": per("pixels_ms"),
        "mean_model_ms": per("query_ms"),
        "mean_gate_ms": per("trigger_ms"),
        "median_per_query_ms": med("med_query_ms"),
        "median_per_gate_ms": med("med_trigger_ms"),
        "all_processing_ms": round((td + qd + pd) / len(rows), 5),
        "med_frame_age_ms": 50 * med("med_age"),
        "ended_before_4": sum(x["steps"] < 80 for x in rows),
        "no_lift": sum(x["first_lift"] is None for x in rows),
    }


def compare(a, b, layouts, weights, both=False):
    stats = {}
    for x, y in zip(a, b, strict=True):
        assert (x["layout"], x["item"], x["group"]) == (
            y["layout"],
            y["item"],
            y["group"],
        )
        if both and not (clean(x) and clean(y)):
            continue
        v = stats.setdefault(x["layout"], np.zeros(11))
        win, loss = x["ok"] and not y["ok"], y["ok"] and not x["ok"]
        v += [
            1,
            x["ok"],
            y["ok"],
            win,
            loss,
            cost(x) - cost(y),
            rate(x) - rate(y),
            x["q"] - y["q"],
            int(trigger(x)) - int(trigger(y)),
            x["q80"] - y["q80"],
            x["latency"] - y["latency"],
        ]
    if not stats:
        return {"n": 0}
    raw = np.stack([stats.get(i, np.zeros(11)) for i in layouts])
    totals = raw.sum(0)
    sim = weights @ raw
    valid = sim[:, 0] > 0
    sim = sim[valid]

    def out(v):
        c = np.quantile(v[1:] / sim[:, 0], [0.025, 0.975])
        return [round(float(z), 5) for z in (v[0] / totals[0], *c)]

    stack = np.vstack([totals, sim]).T
    result = {
        k: int(v)
        for k, v in zip(
            ("n", "first", "second", "win", "loss"), totals[:5], strict=True
        )
    }
    result.update(
        pp=out((stack[3] - stack[4]) * 100),
        s=out(stack[5]),
        hz=out(stack[6]),
        q=out(stack[7]),
        trigger_pp=out(stack[8] * 100), q80=out(stack[9]), fresh_ms=out(stack[10] * 50),
    )
    return result


def analyze(data, dev=False):
    rows = {(x["layout"], x["item"], x["group"], x["mode"]): x for x in data}
    start, n = (
        (DEV, len(data) // (len(ITEMS) * len(GROUPS) * len(NAMES)))
        if dev
        else (TEST, N)
    )
    assert len(data) == len(rows) == n * len(GROUPS) * len(ITEMS) * len(NAMES)
    assert len({(r["net"], r["head"]) for r in data}) == 1
    ordered = []
    layouts = list(range(start, start + n))
    seen = {}
    for i in layouts:
        for item in ITEMS:
            lag, settings, donors = conditions(i, item)
            source = {g: rows[i, item, g, "value"] for g in GROUPS}
            for j, g in enumerate(GROUPS):
                current = {k: rows[i, item, g, k] for k in NAMES}
                for name, x in current.items():
                    assert seen.setdefault(i, (x["initial"], x["start"])) == (
                        x["initial"],
                        x["start"],
                    )
                    assert (x["moved"], x["t"], x["side"], 30) == settings[j] and x[
                        "lag"
                    ] == lag
                    assert (x["latency"] - 1) == (x["first_query"] - x["t"])
                    assert x["ok"] or x["steps"] == 200
                    if name == "yoke":
                        assert x["donor"] == GROUPS[donors[j]]
                        orig = source[x["donor"]]["extras"]
                        assert x["extras"] == [v for v in orig if v < x["steps"]]
                        assert len(x["extras"]) + x["skipped"] == len(orig)
                ordered.append((item, j, current))
    assert len(set(seen.values())) == len(layouts)
    weights = (
        np.random.default_rng(5019).multinomial(n, [1 / n] * n, 10000).astype(float)
    )
    sections = {
        "all": lambda i, j: True,
        "target": lambda i, j: j >= 2,
        "early": lambda i, j: j in (2, 3),
        "late": lambda i, j: j >= 4,
        "quiet": lambda i, j: j == 0,
        "other": lambda i, j: j == 1,
        "seen": lambda i, j: j >= 2 and i not in (1, 5),
        "unseen": lambda i, j: j >= 2 and i in (1, 5),
    }
    sections.update({f"target_{a}": lambda i, j, a=a: j >= 2 and i == a for a in ITEMS})
    outcome = {}
    for title, choose in sections.items():
        sub = [d for i, j, d in ordered if choose(i, j)]
        arms = {m: [d[m] for d in sub] for m in NAMES}
        contrasts = {}
        for m in NAMES[1:]:
            contrasts[m] = compare(arms["value"], arms[m], layouts, weights)
            contrasts[m]["clean"] = compare(
                arms["value"], arms[m], layouts, weights, True
            )
        outcome[title] = {
            "methods": {m: summarize(g) for m, g in arms.items()},
            "value_minus": contrasts,
        }
    return outcome


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            analyze(get(a.file), a.dev), sort_keys=True, indent=2, allow_nan=False
        )
    )
