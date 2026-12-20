"""Retest the existing exchange problems using a policy trained on both start distributions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import counter
import numpy as np
from arm_results import carried, counts, paired
from report import get, key, summarize
from series import lasting

from extract import export, read, save, summary


def motor_traces(base, rows):
    for r in rows:
        f = base / r["kind"] / r["family"] / f"{r['case']:03d}" / str(r["pair"])
        with np.load(f.with_suffix(".npz")) as z:
            c = z["checks"]

            def first(col):
                v = np.flatnonzero(col)
                return int(v[0] + 1) if len(v) else None

            r["contacts"] = [first(c[:, i]) for i in (0, 1)]
            r["lifts"] = [first(c[:, i]) for i in (2, 3)]
            r["stable_ticks"] = [first(c[:, 9 + i]) for i in range(5)]
            r["first_from_final"] = None
            r["old_after_final"] = 0
            if not r.get("choice_live"):
                continue
            idx = next(
                i
                for i, e in enumerate(read(f.with_suffix(".json"))["signals"])
                if e["stage"] == "dest"
            )
            t = z["trace"][:, 0]
            k = np.flatnonzero((np.arange(len(t)) >= r["answer_tick"]) & (t >= 0))
            if len(k):
                sources = z["calls"][t[k], 2]
                assert (sources == idx).all()
                r["first_from_final"] = int(k[0])
                r["slot_after"] = int(z["trace"][k[0], 1])
                r["queue_at_request"] = int(z["calls"][t[k[0]], 3])


def intervention(root, source, fx):
    rows = counter.extract(root / fx)
    counter.validate(rows)
    for r in rows:
        path = Path(r["family"]) / f"{r['case']:03d}" / f"{r['pair']}.json"
        x = read(root / "audit" / fx / r["method"] / path)
        assert x["verified"] and x["steps"] == r["steps"] and x["goal"] == r["request"]
        assert x["success"] == r["success"]
        r["replay"] = True
        if r["method"] == "identical":
            src = root / source / path
            with (
                np.load(src.with_suffix(".npz")) as original,
                np.load((root / fx / r["method"] / path).with_suffix(".npz")) as repeat,
            ):
                for name in ["states", "actions", "checks"]:
                    np.testing.assert_array_equal(original[name], repeat[name])
    return rows


def collect(root):
    fit = {}
    for folder in ("combined", "more/2", "more/3", "diverse/routeall"):
        r = summary(root / folder / "fit.json")
        if folder != "diverse/routeall":
            assert r["episodes"] == 2632 and r["steps"] == 20000
            r["subsets"] = read(root / folder / "fit.json")["subsets"]
            assert r["labels"] == [542, 544, 540, 503, 503] and r["subsets"] == [
                1308,
                1324,
            ]
        fit[folder] = r
    runs = export(root, ["mixQ"], "read1.npz", True)
    runs.update(export(root, ["mixOra"], "orabase1.npz", True))
    for name, rows in runs.items():
        assert len(rows) == 80 and all(
            r["kind"] == "parallel" and r["clear"] for r in rows
        )
        motor_traces(root / name, rows)
    lasting(root, runs, runs)
    reuse = {
        k: carried(root, k) for k in ("revarfull", "revarmix", "mixctrl/2", "mixctrl/3")
    }
    fx = intervention(root, "mixQ/parallel", "mixflip")
    return {"fits": fit, "reuse": reuse, "runs": runs, "interventions": fx}


def score(d, main, arm):
    runs = {**main["runs"], **arm["runs"], **d["runs"]}
    old = sorted((r for r in runs["holdq"] if r["kind"] == "parallel"), key=key)
    baseline = {key(r): r for r in old}
    out = {"reused": {}, "additional": {}}
    for tag, rows in d["reuse"].items():
        assert len(rows) == 80 and len({key(r) for r in rows}) == 80
        for r in rows:
            v = baseline[key(r)]
            assert r["replay"] and v["goal"] == r["goal"] and r["init"] == v["init"]
            assert r["decision"] == (v.get("choice") if v.get("choice_live") else -1)
            assert r["changed_tick"] == (
                v["answer_tick"] if v.get("choice_live") else 240
            )
        out["reused"][tag] = {**counts(rows), **paired(old, sorted(rows, key=key), 2)}
    for name, rows in d["runs"].items():
        assert all(v["replay"] and not v["old_after_final"] for v in rows)
        ok = [r for r in rows if r["ok"]]
        out["additional"][name] = {
            "touch_again": sum(r["postcheck"]["reasons"] == ["touch"] for r in ok),
            "still_at_site": sum(r["postcheck"]["last_site"] for r in ok),
            "after_final": sum(r["first_from_final"] is not None for r in rows),
            "full_misses": sum(
                not r["ok"] and r.get("choice_live") and r["choice"] == r["goal"]
                for r in rows
            ),
            "against_original_qwen": paired(old, sorted(rows, key=key), 2),
            "release_dt": dict(
                Counter(
                    str(r["first_from_final"] - r["answer_tick"])
                    for r in rows
                    if r["first_from_final"] is not None
                )
            ),
        }
    bag = d["interventions"]
    counter.validate(bag)
    for r in bag:
        assert r["replay"]
        if r["method"] in ("flip", "mute"):
            assert r["arrival"] == r["same_steps"]
    out["interventions"] = counter.summarize(bag)
    out["changed_next"] = sum(
        r["method"] == "flip" and r["changed"] == r["arrival"] + 1 for r in bag
    )
    out["same_choice"] = sum(
        r["method"] == "flip" and r["choice"] == r["donor"] for r in bag
    )
    refs = (
        "holdp/direct-skip",
        "holdp/raw-skip",
        "holdq/parallel",
        "varyq/parallel",
        "mixOra/parallel",
    )
    out["timing"] = summarize(
        {"runs": runs}, "holdp/direct-skip", ["mixQ/parallel," + t for t in refs]
    )
    out["missed"] = [
        {
            k: r.get(k)
            for k in (
                "family",
                "case",
                "pair",
                "goal",
                "pick",
                "answer_tick",
                "choice",
                "first_from_final",
                "queue_at_request",
                "contacts",
                "lifts",
                "stable_ticks",
            )
        }
        for r in d["runs"]["mixQ"]
        if not r["ok"]
    ]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    a = p.parse_args()
    main = get(Path(__file__).with_name("main_runs.json.gz"))
    arm = get(Path(__file__).with_name("arm_runs.json.gz"))
    if a.root:
        payload = collect(a.root)
        score(payload, main, arm)
        save(a.path, payload)
    else:
        print(
            json.dumps(
                score(get(a.path), main, arm), indent=2, sort_keys=True, allow_nan=False
            )
        )
