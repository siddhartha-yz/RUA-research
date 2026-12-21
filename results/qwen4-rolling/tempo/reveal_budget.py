"""Does preserving a generated prefix help mainly under a short final decoding ceiling?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from pulse_stats import paid, right
from report import get, q
from reveal_stats import live


def key(r):
    return r["layout"], r["pair"]


def cap(r):
    last = r["turns"][-1]
    return int(last["written"] == last["cap"] and last["answer_at"] is None)


def vector(r):
    return np.array(
        [
            r["ok"],
            paid(r),
            cap(r),
            "choice" in r,
            right(r),
            r.get("received", 1e7) <= 6000.0,
            max(r["finished"], r["elapsed"]) * 0.001,
        ],
        dtype=float,
    )


LABELS = ["success", "cost_s", "capped_silent", "delivered", "correct", "by6", "work_s"]


def describe(rows):
    return dict(
        n=len(rows),
        complete=sum(r["ok"] for r in rows),
        cap_without_answer=sum(map(cap, rows)),
        never_answered=sum(r["turns"][-1]["answer_at"] is None for r in rows),
        arrived=sum("choice" in r for r in rows),
        right=sum(map(right, rows)),
        late=sum("candidate" in r and "choice" not in r for r in rows),
        work_overrun=sum(r["finished"] > 12000 for r in rows),
        words=q(r["total_tokens"] for r in rows),
        after=q(r["final_tokens"] for r in rows),
        final_s=q(r["received"] * 0.001 for r in rows if "choice" in r),
        **{
            f"mean_{k}": round(float(v), 6)
            for k, v in zip(LABELS, np.mean([vector(r) for r in rows], 0), strict=True)
        },
    )


def layer(x, y):
    assert len(x) == len(y) == 192
    cache = []
    for r, s in zip(x, y, strict=True):
        assert all(
            r[k] == s[k]
            for k in (
                "layout",
                "goal",
                "pair",
                "question",
                "late_msg",
                "init",
                "reset",
                "base",
                "weights",
                "readout",
                "effort",
                "fixed",
                "mtp",
            )
        )
        assert r["views"][0] == s["views"][0]
        cache.append(vector(r) - vector(s))
    return np.array(cache)


def decompose(x, y):
    result = {}
    for choice in ("both", "carry", "erase", "neither"):
        z = [
            (a, b)
            for a, b in zip(x, y, strict=True)
            if (
                "both"
                if "choice" in a and "choice" in b
                else "carry"
                if "choice" in a
                else "erase"
                if "choice" in b
                else "neither"
            )
            == choice
        ]
        result[choice] = {
            "n": len(z),
            "carry": sum(a["ok"] for a, b in z),
            "erase": sum(b["ok"] for a, b in z),
        }
    return result


def report(paths):
    names = {768: "short", 1536: "long"}
    scores = {}
    gradients = {}
    summary = {}
    pairs = {}
    for p in paths:
        group = get(p)
        assert set(group) == {"carry", "erase"}
        limits = {r["turns"][-1]["cap"] for g in group.values() for r in g}
        (n,) = limits
        name = names[n]
        assert name not in scores
        scores[name] = live(group, ["carry"])
        for k, g in group.items():
            g.sort(key=key)
            assert all(
                r["turns"][0]["cap"] == 240
                and r["mode"] == k
                and r["base"] == "qwen4"
                and r["fixed"]
                and r["effort"] == "high"
                and r["mtp"]
                for r in g
            )
            assert len({key(r) for r in g}) == 192 and set(
                Counter(r["layout"] for r in g).values()
            ) == {8}
            summary[name + "-" + k] = describe(g)
        gradients[name] = layer(group["carry"], group["erase"])
        pairs[name] = decompose(group["carry"], group["erase"])
        scores[name]["runs"] = group
    if len(scores) == 2:
        for k in ("carry", "erase"):
            gradients[k + "_more"] = layer(
                scores["long"]["runs"][k], scores["short"]["runs"][k]
            )
        gradients["short_minus_long"] = gradients["short"] - gradients["long"]
    idx = np.random.default_rng(20731).integers(0, 24, size=(10000, 24))
    changes = {}
    for k, d in gradients.items():
        boot = d.reshape(24, 8, -1).mean(1)[idx].mean(1)
        changes[k] = {
            key: np.round([v, *np.quantile(boot[:, j], [0.025, 0.975])], 6).tolist()
            for j, (key, v) in enumerate(zip(LABELS, d.mean(0), strict=True))
        }
    for entry in scores.values():
        del entry["runs"]
    return {"overview": summary, "effects": changes, "both": pairs, "timed": scores}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    print(
        json.dumps(
            report(p.parse_args().paths), sort_keys=True, allow_nan=False, indent=1
        )
    )
