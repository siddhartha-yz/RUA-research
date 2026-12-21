"""Statistics on complete trials and separate, equal-length language interventions."""

import argparse
import gzip
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from contest_stats import pairs, score
from pulse_stats import compare, indexed, site
from report import get, q

FACTORS = ("view", "facts", "message")


def interval(x):
    return np.quantile(x, [0.025, 0.975]).round(5).tolist()


def matching(rows):
    for g in indexed(rows).values():
        assert set(g) == set(range(8))
        for k, r in g.items():
            for b, name in zip((1, 2, 4), ("color", "early", "late_msg"), strict=True):
                y = g[k ^ b]
                for key in ("init", "reset", "layout", "family", "windows", "tint"):
                    assert y[key] == r[key]
                for key in ("color", "early", "late_msg"):
                    assert (y[key] != r[key]) == (key == name)
                assert y["goal"] != r["goal"] and int(y["goal"] >= 3) == int(
                    r["goal"] >= 3
                )
                if "views" in r:
                    assert y["views"][0] == r["views"][0]


def describe(rows):
    s = score(rows)
    if "monitor" in rows[0]:
        s.update(
            kept=q(r["retained"] for r in rows),
            available=q(r["private_length"] for r in rows),
            first_stage_finished=sum(r["turns"][0]["cut"] > 0 for r in rows),
            read_before_image=sum(
                r.get("started", 1e9) is not None
                and r.get("started", 1e9) < r["samples"][1]
                for r in rows
            ),
            begin_s=q(r["turns"][0]["first"] / 1000 for r in rows),
            late_ms=q(r["delivery"][1] - r["delivery"][0] for r in rows),
            charged_with_tail=round(
                float(
                    np.mean(
                        [
                            max(r["elapsed"] if r["ok"] else 12000, r["finished"])
                            for r in rows
                        ]
                    )
                    / 1000
                ),
                5,
            ),
            opening_correct=sum(r["opening"] == site(r["goal"]) for r in rows),
            rate=q(
                (t["written"] - 1) * 1000 / (t["done"] - t["first"])
                for r in rows
                for t in r["turns"]
                if t["written"] > 1 and t["done"] > t["first"]
            ),
        )
    elif rows[0]["mode"] == "raw":
        s["after"] = q(r["message_active"] for r in rows)
    stats = pairs(rows)
    assert not stats["swap_fixed"]["n"]
    s["changes"] = {
        tag: stats[k]
        for tag, k in zip(FACTORS, ("flash", "comparison", "swap_changed"), strict=True)
    }
    return s


def live(runs, refs):
    out = {}
    for label, rows in runs.items():
        rows.sort(key=lambda x: (x["layout"], x["pair"]))
        matching(rows)
        out[label] = {"all": describe(rows)}
        for k in ("race", "fee", "discount"):
            g = [r for r in rows if r["family"] == k]
            if g:
                out[label][k] = describe(g)
    for ref in refs:
        for label, rows in runs.items():
            if label != ref:
                out[ref].setdefault("minus", {})[label] = compare(runs[ref], rows)
    return out


def success(r):
    return r["pred"] == r["goal"]


def pair_summary(rows):
    groups = indexed(rows)
    assert all(set(g) == set(range(8)) for g in groups.values())
    return {
        "n": len(rows),
        "right": sum(map(success, rows)),
        "opening": sum(x["first"] == site(x["goal"]) for x in rows),
        "miss": sum(x["pred"] is None for x in rows),
        "median_ms": q(x["arrival"] for x in rows if x["arrival"] is not None),
        "tokens": q(x["n"] for x in rows),
        "held": q(x["retained"] for x in rows),
        "all": sum(all(map(success, g.values())) for g in groups.values()),
        "early": sum(x["begin"].get("pick") == int(x["goal"] >= 3) for x in rows),
        "mentions": sum(x["source"]["n_sites"] > 0 for x in rows),
        "paired": {
            key: sum(
                success(x) and success(g[k ^ b])
                for g in groups.values()
                for k, x in g.items()
                if not k & b
            )
            for key, b in zip(FACTORS, (1, 2, 4), strict=True)
        },
    }


def effect(ref, other):
    g1, g2 = indexed(ref), indexed(other)
    assert set(g1) == set(g2)
    n = len(g1)
    w = np.random.default_rng(760144).integers(n, size=(10000, n))
    gains = loss = 0
    switch = restore = 0
    first = 0
    counts = []
    for i, g in g1.items():
        delta = []
        for k, x in g.items():
            y = g2[i][k]
            assert x["goal"] == y["goal"] and x["begin"] == y["begin"]
            if x["mode"] in ("same", "shuffle") and y["mode"] in (
                "same",
                "other",
                "counter",
                "shuffle",
            ):
                assert (
                    x["prompt"] == y["prompt"]
                    and x["retained"] == y["retained"] == x["common"]
                )
            gains += success(x) and not success(y)
            loss += success(y) and not success(x)
            switch += success(x) and y["pred"] == g[k ^ 2]["goal"]
            restore += success(y) and x["pred"] == g[k ^ 2]["goal"]
            first += x["first"] == site(x["goal"]) and y["first"] == site(
                g[k ^ 2]["goal"]
            )
            delta.append(int(success(x)) - int(success(y)))
        counts.append(100 * np.mean(delta))
    return {
        "n": len(ref),
        "layouts": n,
        "advantage": gains,
        "loss": loss,
        "to_other": switch,
        "back": restore,
        "opening_to_other": first,
        "pp": round(float(np.mean(counts)), 5),
        "ci_pp": interval(np.array(counts)[w].mean(1)) if n >= 3 else None,
    }


def probe(rows):
    checks = ("same", "other", "shuffle", "counter")
    assert len({(x["pilot"], x["budget"], x["effort"], x["limit"]) for x in rows}) == 1
    jobs = defaultdict(list)
    for x in sorted(rows, key=lambda r: (r["layout"], r["pair"])):
        jobs[x["mode"]].append(x)
    out = {"decisions": {k: pair_summary(g) for k, g in jobs.items()}}
    effects = {}
    for a, b in (
        ("carry", "erase"),
        ("carry", "movie"),
        ("same", "other"),
        ("same", "shuffle"),
        ("shuffle", "counter"),
        ("same", "erase"),
        ("direct_read", "erase_read"),
    ):
        if a in jobs and b in jobs:
            effects[a + "-" + b] = effect(jobs[a], jobs[b])
    out["effects"] = effects
    if set(jobs) >= set(checks):
        g = indexed(jobs["same"])
        # Average of two sign-sensitive contrasts, holding surface order fixed each time.
        n = len(g)
        w = np.random.default_rng(760144).integers(n, size=(10000, n))
        columns = [
            np.array([int(success(r)) for r in jobs[name]]).reshape(n, 8)
            for name in checks
        ]
        s, o, p, c = columns
        core = 50 * (s - o + p - c).mean(1)
        out["meaning_pp"] = round(float(core.mean()), 5)
        out["meaning_ci"] = interval(core[w].mean(1)) if n >= 3 else None
        out["clean"] = sum(
            not any(r["source"]["n_sites"] for r in z)
            for z in zip(*(jobs[name] for name in checks), strict=True)
        )
        out["n"] = int(s.size)
        out["common"] = q(b[0]["common"] for b in g.values())
    return out


def loadprobe(p):
    if p.is_file():
        return json.loads(gzip.decompress(p.read_bytes()))
    return list(
        itertools.chain.from_iterable(
            json.loads(gzip.decompress(x.read_bytes()))
            for x in sorted(p.glob("*.json.gz"))
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", nargs="+", type=Path)
    p.add_argument("--compare", nargs="*", default=["carry"])
    p.add_argument("--probe", action="store_true")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    if a.probe:
        assert len(a.source) == 1
        rows = loadprobe(a.source[0])
        info = probe(rows)
        if a.save:
            a.save.write_bytes(
                gzip.compress(
                    json.dumps(rows, sort_keys=True, allow_nan=False).encode(), mtime=0
                )
            )
    else:
        runs = {}
        for f in a.source:
            extra = get(f)
            assert not set(runs).intersection(extra)
            runs.update(extra)
        info = live(runs, a.compare)
    print(json.dumps(info, sort_keys=True, indent=1, allow_nan=False))
