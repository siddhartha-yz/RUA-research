"""Locked evaluation of price/duration orders. Supplementary runs never replace the locked rows."""

import argparse
import json
from collections import Counter
from pathlib import Path

from bills import make
from carry_stats import by_kind, pack, score
from mixed import motor_traces
from report import get, key, q, resample
from series import lasting

from extract import save

BASE = {
    "billhigh": "depth/smooth",
    "billlow": "no_menu/smooth",
    "billraw": "no_menu/v16",
    "billpi": None,
    "billora": "ora_plain/smooth",
}
MODES = {
    "billhigh": "parallel wait",
    "billlow": "parallel wait off short",
    "billraw": "parallel",
    "billpi": "direct-skip raw-skip",
    "billora": "parallel off",
}
FX = {"billhigh": "billhighfx", "billlow": "billlowfx", "billraw": "billrawfx"}


def collect(root, names):
    spec = {k: BASE[k] for k in names}
    d = pack(root, "test", spec, {k: v for k, v in FX.items() if k in spec})
    for name, rows in d["runs"].items():
        assert set(MODES[name].split()) == {v["kind"] for v in rows}
        for v in rows:
            assert v["replay"] and v["deadline"] == 12000
            if name == "billpi":
                continue
            assert v["effort"] == (
                "off"
                if v["kind"] in ("off", "short")
                else "high"
                if name == "billhigh"
                else "low"
            )
            assert (
                v["factor"]
                and v["template"] == "verify"
                and v["minimum"] == 0.5
                and v["clear"]
            )
            assert v["raw"] == (name == "billraw") and v["history"] == (
                1 if name == "billraw" else 16
            )
            assert v["base"] == ("ora" if name == "billora" else "qwen4")
        motor_traces(root / name, rows)
        lasting(root, d["runs"], [name])
    return d


def failure(rows):
    st = Counter()
    for v in rows:
        goal = v["goal"]
        obj = int(goal >= 3)
        if v["ok"]:
            stage = "done"
        elif "base" in v and not v.get("choice_live"):
            stage = "no_decision"
        elif "base" in v and not v["raw"] and v.get("choice") != goal:
            stage = "wrong_choice"
        elif v["lifts"][obj] is None:
            stage = "no_lift"
        elif v["first"] <= 0:
            stage = "no_place"
        else:
            stage = "not_stable"
        st[stage] += 1
    assert sum(st.values()) == len(rows)
    return dict(st)


def detail(rows, qs):
    def label(r):
        target = qs[key(r)]
        vals = target["totals"]
        y = r.get("choice") if r.get("choice_live") else None
        if y is None:
            return "late"
        assert len(set(vals)) == 3
        if y not in target["rows"]:
            return "absent"
        a = target["rows"].index(y)
        return ("low", "middle", "high")[sorted(vals).index(vals[a])]

    by = Counter(label(v) for v in rows)
    if "base" in rows[0]:
        assert by["middle"] == sum(
            v.get("choice_live", False) and v["choice"] == v["goal"] for v in rows
        )
    correct = [r for r in rows if r["ok"]]
    outcome = {
        "n": len(rows),
        "stages": failure(rows),
        "all50": sum(r["held"] == 50 for r in correct),
        "any_late_touch": sum(
            r.get("postcheck", {}).get("touch", 0) > 0 for r in correct
        ),
        "other_lift": sum(
            r["lifts"][1 - int(r["goal"] >= 3)] is not None for r in rows
        ),
        "right_lift": sum(r["lifts"][int(r["goal"] >= 3)] is not None for r in rows),
        "by_goal": [
            [
                sum(r["ok"] and r["goal"] == y for r in rows),
                sum(r["goal"] == y for r in rows),
            ]
            for y in range(5)
        ],
        "success_curve_250ms": [
            sum(r["elapsed_ms"] <= i for r in correct) for i in range(0, 12001, 250)
        ],
    }
    if "base" in rows[0]:
        ready = [v for v in rows if v.get("choice_live")]
        outcome.update(
            rank=dict(by),
            first_ms=q(v["first_word_ms"] for v in rows),
            first_to_answer_ms=q(v["answer_ms"] - v["first_word_ms"] for v in ready),
            correct_item=sum((r["choice"] >= 3) == (r["goal"] >= 3) for r in ready),
            correct_site=sum(
                [0, 1, 2, 3, 2][r["choice"]] == [0, 1, 2, 3, 2][r["goal"]]
                for r in ready
            ),
            named_unique=sum(r["place_monitor"] >= 0 for r in rows),
            took_wrong_early=sum(
                r.get("picked_live", False) and r["pick"] != int(r["goal"] >= 3)
                for r in rows
            ),
        )
    return outcome


def all_scores(d):
    assert d["split"] == "test"
    assert "billhigh" in d["runs"]
    groups = by_kind(d, "test")
    ref = "billpi/direct-skip" if "billpi" in d["runs"] else "billhigh/parallel"
    result = score(d, ref, "billhigh/parallel")
    qs = {key(r): r for r in make("test")}
    result["details"] = {}
    for name, rows in groups.items():
        for tag in ("all", "quote", "dispatch"):
            part = [x for x in rows if tag == "all" or x["family"] == tag]
            result["details"][name + ("" if tag == "all" else "/" + tag)] = detail(
                part, qs
            )
    result["other_comparisons"] = {}
    for a, b in [
        ("billhigh/wait", "billlow/off"),
        ("billlow/wait", "billlow/off"),
        ("billlow/parallel", "billlow/wait"),
        ("billora/parallel", "billora/off"),
        ("billraw/parallel", "billlow/parallel"),
        ("billlow/parallel", "billpi/direct-skip"),
        ("billlow/parallel", "billpi/raw-skip"),
    ]:
        if not (a in groups and b in groups):
            continue
        for tag in ("all", "quote", "dispatch"):
            x, y = (
                [v for v in groups[n] if tag == "all" or v["family"] == tag]
                for n in (a, b)
            )
            result["other_comparisons"][a + "," + b + "/" + tag] = resample(x, y)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--only", nargs="+", choices=list(BASE))
    a = p.parse_args()
    if a.root:
        save(a.path, collect(a.root, a.only or list(BASE)))
    else:
        print(
            json.dumps(
                all_scores(get(a.path)), indent=2, sort_keys=True, allow_nan=False
            )
        )
