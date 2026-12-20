"""Recount motion after changing the final language row at a recorded arrival time."""

import argparse
import json
from pathlib import Path


def summarize(bag):
    stats = {}
    for name in sorted({r["method"] for r in bag}):
        rows = [r for r in bag if r["method"] == name]
        paired = [
            r
            for r in rows
            if r["choice"] == r["request"] and r["donor"] == r["assigned"]
        ]
        stats[name] = {
            "n": len(rows),
            "requested": sum(r["success"] for r in rows),
            "paired_target": sum(r["other"] for r in rows),
            "aligned_with_donor": sum(
                r["donor"] >= 0 and r["hit"] == r["donor"] for r in rows
            ),
            "differs": sum(r["changed"] >= 0 for r in rows),
            "both_choices_right": len(paired),
            "correct_both_source": sum(r["success"] for r in paired),
            "correct_both_swapped": sum(r["other"] for r in paired),
            "steps_on_success": [r["steps"] for r in rows if r["success"]],
        }
    return stats


def extract(d):
    rows = []
    for file in sorted(d.glob("*/*/*/*.json")):
        value = json.loads(file.read_text())
        keys = (
            "method",
            "family",
            "case",
            "pair",
            "choice",
            "donor",
            "arrival",
            "request",
            "assigned",
            "success",
            "other",
            "same_steps",
            "pre",
            "changed",
            "hit",
            "steps",
            "stable",
        )
        r = {k: value[k] for k in keys}
        if "image_differences" in value:
            r["image_differences"] = value["image_differences"]
        assert r["method"] == file.parts[-4] and int(file.stem) == r["pair"]
        rows.append(r)
    return rows


def validate(rows):
    table = {}
    for r in rows:
        key = (r["family"], r["case"], r["pair"])
        assert r["method"] not in table.setdefault(key, {})
        table[key][r["method"]] = r
        assert r["success"] == (r["stable"][r["request"]] > 0)
        assert r["other"] == (r["stable"][r["assigned"]] > 0)
    for (fam, j, i), s in table.items():
        a = s["identical"]
        other = table[fam, j, 1 - i]["identical"]
        assert a["changed"] == -1
        assert a["request"] == other["assigned"] and a["request"] != a["assigned"]
        assert a["choice"] == other["donor"]
        if a["arrival"] < 240 and a["donor"] >= 0:
            assert "flip" in s
        for k in ("flip", "mute"):
            if k not in s:
                continue
            b = s[k]
            if a["same_steps"] == a["arrival"] and b["same_steps"] == b["arrival"]:
                assert b["pre"] == a["pre"]
            assert b["changed"] == -1 or b["changed"] >= a["arrival"]
        for b in s.values():
            assert (a["choice"], a["donor"], a["request"], a["assigned"]) == (
                b["choice"],
                b["donor"],
                b["request"],
                b["assigned"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--from-dir", type=Path)
    a = p.parse_args()
    if a.from_dir:
        trials = extract(a.from_dir)
        validate(trials)
        a.file.write_text(
            json.dumps(trials, separators=(",", ":"), sort_keys=True) + "\n"
        )
    else:
        trials = json.loads(a.file.read_text())
        validate(trials)
    print(json.dumps(summarize(trials), indent=2, sort_keys=True))
