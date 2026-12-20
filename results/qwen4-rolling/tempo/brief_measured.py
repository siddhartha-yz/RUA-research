"""Recount outcomes after giving each policy the other policy's last-decision time."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from amend_effect import collect, summary
from amend_stats import key
from report import get, q

from extract import save


def gather(root, plain, fast):
    sources = {"plain": ("change_short", plain), "accelerated": ("change_brief", fast)}
    rows = {}
    for k, (source, base) in sources.items():
        other = fast if k == "plain" else plain
        clocks = {key(x): x for x in other}
        rows[k] = collect(
            root,
            source,
            Path("briefClocks") / source,
            base,
            ("identical", "exchange", "delay"),
            log_mode="brief",
            clocks=clocks,
        )
    return rows


def effect(treat, ref):
    pairs = defaultdict(list)
    for x in treat:
        y = ref[key(x)]
        f = x["layout"]
        assert y["goal"] == x["goal"]
        if x["common"] == y["common"]:
            assert y["prefix"] == x["prefix"]
        pairs[f].append(
            (
                int(x["ok"]) - int(y["ok"]),
                int(x["ok"] and x["held"] == 50) - int(y["ok"] and y["held"] == 50),
                ((x["steps"] if x["ok"] else 240) - (y["steps"] if y["ok"] else 240))
                * 0.05,
            )
        )
    sizes = np.array([len(g) for g in pairs.values()])
    totals = np.array([np.sum(g, axis=0) for g in pairs.values()])
    idx = np.random.default_rng(48127).integers(len(pairs), size=(20000, len(pairs)))
    avg = totals[idx].sum(axis=1) / sizes[idx].sum(axis=1)[:, None]
    result = {
        "n": len(treat),
        "layout_count": len(pairs),
        "gain": sum(x[0] > 0 for g in pairs.values() for x in g),
        "loss": sum(x[0] < 0 for g in pairs.values() for x in g),
    }
    for j, name in enumerate(("pass", "held", "seconds")):
        result[name] = [
            round(float(totals[:, j].sum() / len(treat)), 5),
            *np.round(np.quantile(avg[:, j], [0.025, 0.975]), 5).tolist(),
        ]
    return result


def describe(data):
    assert set(data) == {"accelerated", "plain"}
    ref = {k: {key(x): x for x in d["identical"]} for k, d in data.items()}
    assert len(ref["plain"]) == len(ref["accelerated"]) == 144
    valid = {k for k in ref["plain"] if all(r[k]["had_final"] for r in ref.values())}
    out = {}
    for tag, rec in data.items():
        original = ref[tag]
        other = ref["plain" if tag == "accelerated" else "accelerated"]
        same = [x for x in rec["identical"] if key(x) in valid]
        for method, g in rec.items():
            assert len(g) == len(set(map(key, g)))
            assert set(map(key, g)) == (
                valid if method == "exchange" else set(original)
            )
            for x in g:
                y = original[key(x)]
                assert (
                    x["goal"] == y["goal"]
                    and x["readout"] == y["readout"]
                    and x["sent_early"] == y["sent_early"]
                )
                assert x["init"] == y["init"] and x["reset"] == y["reset"]
                if method == "identical":
                    assert x["changed"] is None
                else:
                    alt = (
                        other[key(x)]["cut"]
                        if method == "exchange"
                        else min(y["cut"] + 20, 240)
                    )
                    assert x["cut"] == alt and x["original_cut"] == y["cut"]
                    assert x["changed"] is None or x["changed"] >= min(alt, y["cut"])
                if x["cut"] == y["cut"] and y["steps"] < 240:
                    assert x["actions"] == y["actions"]
        entry = {name: summary(g) for name, g in rec.items()}
        entry["shared"] = summary(same)
        entry["clock_earlier"] = sum(
            x["cut"] < x["original_cut"] for x in rec["exchange"]
        )
        entry["median_move_s"] = q(
            (x["cut"] - x["original_cut"]) * 0.05 for x in rec["exchange"]
        )
        for name in ("exchange", "delay"):
            g = rec[name]
            entry[name + "_effect"] = effect(g, original)
            entry[name + "_switch"] = effect([x for x in g if x["change"]], original)
            entry[name + "_keep"] = effect([x for x in g if not x["change"]], original)
        out[tag] = entry
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--plain", type=Path, default=Path("brief-new.gz"))
    p.add_argument("--fast", type=Path, default=Path("amend-live.gz"))
    a = p.parse_args()
    if a.root:
        raw = gather(a.root, get(a.plain), get(a.fast)["runs"]["brief"])
        describe(raw)
        save(a.file, raw)
    else:
        print(
            json.dumps(describe(get(a.file)), sort_keys=True, indent=1, allow_nan=False)
        )
