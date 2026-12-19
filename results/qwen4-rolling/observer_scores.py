"""Recompute aggregate observer results. No GPU needed for the public tables."""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def dump(path, x):
    path.write_text(json.dumps(x, allow_nan=False, indent=2, sort_keys=True) + "\n")


def clean(root):
    language = json.loads((root / "responses.json").read_text())
    views = {}
    for label, v in language.items():
        view = {k: v[k] for k in ("target", "prefix_positions")}
        for mode in ("free", "stem", "basket_first", "floor_first"):
            z = v[mode]
            if mode.endswith("_first"):
                choices = (
                    ["basket", "floor"]
                    if mode == "basket_first"
                    else ["floor", "basket"]
                )
                match = re.fullmatch(r"([AB])[.)]?", z["text"].strip())
                assert z["choice"] == (
                    choices["AB".index(match[1])] if match else "other"
                )
            present = [
                w
                for w in ["floor", "basket"]
                if re.search(r"\b" + w + r"\b", z["text"].lower())
            ]
            assert z["mention"] == (
                present[0] if len(present) == 1 else "both" if present else "neither"
            )
            view[mode] = {
                k: z[k]
                for k in (
                    "tokens",
                    "mention",
                    "positions",
                    "eos",
                    "floor_minus_basket_logp",
                    "choice",
                )
                if k in z
            }
        views[label] = view
    # The two forced choices are coded by goal, not by letter.
    grid = []
    for row in map(json.loads, (root / "grid.jsonl").read_text().splitlines()):
        x = row["text"].strip()
        assert row["choice"] in (-1, 0, 1)
        m = re.fullmatch(r"([AB])[.)]?", x)
        assert ((("AB".index(m[1])) ^ row["reverse"]) if m else -1) == row["choice"]
        grid.append({k: row[k] for k in ("index", "branch", "reverse", "choice")})
    raw = root / "word_motion"
    seen = set()
    top = Counter()
    n = 0
    for entry in map(json.loads, (raw / "raw_lm.jsonl").read_text().splitlines()):
        label = entry["episode"]
        assert not label.startswith("015_check_")
        pair = label, entry["tick"]
        assert pair not in seen
        seen.add(pair)
        assert 0 <= entry["tick"] < 60 and len(entry["prob"]) == 5
        assert 0 <= entry["prob"][-1] <= entry["prob"][0] <= 1
        assert entry["prob"] == sorted(entry["prob"], reverse=True)
        top[str(entry["ids"][0])] += 1
    for member in sorted(raw.glob("015_*_policy.npz")):
        if "_check_" in member.name:
            continue
        tag = member.name.split("_policy.npz")[0]
        with np.load(member, allow_pickle=False) as z:
            assert z["last"].shape == (60, 2048)
            assert np.all(
                z["positions"]
                == views[tag[4:].removeprefix("redo_")]["prefix_positions"]
            )
            n += len(z["last"])
    lost = json.loads((raw / "dropped.json").read_text())
    assert n == 1200 and sum(top.values()) + lost == n
    return {"butter": views, "grid": grid, "raw_top": dict(top), "lm_dropped": lost}


def count(subset):
    n = len(subset)
    return {
        "n": n,
        "original_correct_both_orders": sum(x[:2] == (0, 0) for x in subset),
        "update_correct_both_orders": sum(x[2:] == (1, 1) for x in subset),
        "update_old_both_orders": sum(x[2:] == (0, 0) for x in subset),
        "update_order_sensitive": sum(set(x[2:]) == {0, 1} for x in subset),
        "all_four_correct": sum(x == (0, 0, 1, 1) for x in subset),
        "invalid": sum(x.count(-1) for x in subset),
    }


def score(cases, baseline, words, swap, precomputed):
    all_rows = {
        (r["index"], r["branch"], r["reverse"]): r["choice"] for r in cases["grid"]
    }
    assert len(cases["grid"]) == len(all_rows) == 96
    answers = {
        i: tuple(all_rows[i, b, s] for b in (0, 1) for s in (0, 1)) for i in range(24)
    }
    control = [r for r in baseline if r["arm"] == "full" and r["branch"] == 1]
    assert len(control) == 24
    b = cases["butter"]
    assert len(b) == 10
    for branch, name in enumerate(("keep", "recorded")):
        rec = b[name]
        got = tuple(
            {"basket": 0, "floor": 1, "other": -1}[rec[o]["choice"]]
            for o in ("basket_first", "floor_first")
        )
        assert answers[15][2 * branch : 2 * branch + 2] == got
    item = {r["name"]: r for r in words}
    cross = {r["name"]: r for r in swap}
    assert len(item) == len(words) == 22 and len(cross) == len(swap) == 4
    assert (
        len(precomputed["argmax_counts"]) > 0
        and sum(precomputed["argmax_counts"].values()) == 72
    )
    assert sum(cases["raw_top"].values()) + cases["lm_dropped"] == 1200

    def category(v):
        return (
            "both"
            if v["native"] and v["new"]
            else "basket"
            if v["native"]
            else "floor"
            if v["new"]
            else "neither"
        )

    language = {}
    for name, rec in b.items():
        out = {
            "target": rec["target"],
            "mentions": rec["free"]["mention"],
            "finished": rec["free"]["eos"],
            "forced_choices": [
                rec[key]["choice"] for key in ("basket_first", "floor_first")
            ],
            "logp_gap": rec["stem"].get("floor_minus_basket_logp"),
        }
        for prefix, key in [("", "retained"), ("redo_", "rebuilt")]:
            x = item[prefix + name]
            assert x["n"] == 60 and x["index"] == 15
            out[key] = category(x)
        language[name] = out
    grid = {
        "all": count(list(answers.values())),
        "old_goal_reached": count(
            [answers[r["index"]] for r in control if r["native"]]
        ),
        "updated_goal_reached": count(
            [answers[r["index"]] for r in control if r["new"]]
        ),
        "answers_by_index": {str(k): v for k, v in answers.items()},
    }
    passive = {
        k: sum(item["check_" + w]["identical"][k] for w in ("recorded", "direct"))
        for k in ("last", "actions", "digests")
    }
    passive.update(n=120)
    return {
        "language": language,
        "grid": grid,
        "raw_replay": precomputed["argmax_counts"],
        "live_projection": cases["raw_top"],
        "lm_dropped": cases["lm_dropped"],
        "off_on_check": passive,
        "crossed": {k: category(v) for k, v in cross.items()},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "baseline": "tail_outcomes.jsonl.gz",
        "words": "words_events.json",
        "swap": "word_swap_events.json",
        "rows": "observer_rows.json",
        "logits": "observer_logits.json",
        "out": "observer_results.json",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.add_argument("--private", type=Path)
    a = p.parse_args()
    if a.private:
        dump(a.rows, clean(a.private))
    result = score(
        json.loads(a.rows.read_text()),
        list(map(json.loads, gzip.decompress(a.baseline.read_bytes()).splitlines())),
        json.loads(a.words.read_text()),
        json.loads(a.swap.read_text()),
        json.loads(a.logits.read_text()),
    )
    dump(a.out, result)
    print("checked 96 option responses, 10 language conditions, 26 trajectories")
