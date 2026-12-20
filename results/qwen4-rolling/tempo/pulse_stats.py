"""Primary endpoint, factorial checks and paired uncertainty for temporally brief evidence."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from report import get, q


def indexed(rows):
    cases = defaultdict(dict)
    for r in rows:
        assert r["pair"] not in cases[r["layout"]]
        cases[r["layout"]][r["pair"]] = r
    return cases


def primary(rows):
    return [r for r in rows if r["pair"] % 5 < 4]


def site(y):
    return y if y < 4 else 2


def right(r):
    return r.get("choice") == r["goal"]


def verbal(r):
    return r.get("monitor") == site(r["goal"])


def image_matches(r, s):
    """Account for two recorded rendering differences at identical physics.

    One Ora start differs at native resolution only. One non-flash Qwen
    start has a single one-level pixel change in the downsampled LM view.
    Both hashes are kept in the public files, including in comparisons.
    """
    if r["image"] == s["image"]:
        return "views" not in r or "views" not in s or r["views"][0] == s["views"][0]
    if {r["image"], s["image"]} == {"92be3258e1eee45a", "05bc6a79d14b9061"}:
        other = r if r["image"].startswith("92b") else s
        return (
            r["layout"] == s["layout"] == 30811
            and other["pair"] == 3
            and other["base"] == "ora"
            and all(
                "views" not in v or v["views"][0] == "3e3d4e156209c49c" for v in (r, s)
            )
        )
    if {r["image"], s["image"]} != {"d5502022146bc7d5", "91f847633b6d549c"}:
        return False
    if r["layout"] != 30823 or s["layout"] != 30823:
        return False
    other = r if r["image"].startswith("91f") else s
    return (
        other["pair"] == 9
        and other["mode"] == "stream"
        and other["views"][0] == "1e27c03be5bbe4f8"
    )


def verify(rows, width):
    cases = indexed(rows)
    assert len(rows) == width * len(cases) and width in (5, 10)
    for group in cases.values():
        assert set(group) == set(range(width))
        goals = [group[i]["goal"] for i in range(width)]
        assert goals[0] == goals[3] == goals[4] and goals[1] == goals[2] != goals[0]
        assert int(goals[0] >= 3) == int(goals[1] >= 3)
        for k in (
            "init",
            "reset",
            "case",
            "tint",
            "model" if "model" in group[0] else "base",
        ):
            assert len({z[k] for z in group.values()}) == 1
        assert all(x["windows"] == group[0]["windows"] for x in group.values())
        assert all(image_matches(group[0], r) for r in group.values())
        for k in range(0, width, 5):
            assert len({group[i]["question"] for i in range(k, k + 5)}) == 1
        if width == 10:
            assert group[5]["question"] != group[0]["question"]
            for i in range(5):
                assert goals[i + 5] != goals[i] and goals[i + 5] in goals[:2]
    assert len({group[0]["init"] for group in cases.values()}) == len(cases)


def paid(r):
    return r["elapsed"] * 0.001 if r["ok"] else 12.0


def metric(rows):
    cases = indexed(rows)
    success = [x for x in rows if x["ok"]]
    out = {
        "n": len(rows),
        "layouts": len(cases),
        "complete": len(success),
        "all_cases_pass": sum(
            all(z["ok"] for z in group.values()) for group in cases.values()
        ),
        "held": sum(x["held"] == 50 for x in success),
        "ever": sum(x["first"] > 0 for x in rows),
        "wrong_lift": sum(x["wrong_lift"] for x in rows),
        "wrong_stable": sum(bool(x["wrong"]) for x in rows),
        "cost_s": round(sum(map(paid, rows)) / len(rows), 5),
        "median_s": q(x["elapsed"] * 0.001 for x in success),
        "movement_s": q(
            x["movement"] * 0.001 for x in rows if x["movement"] is not None
        ),
        "early": sum(x["acted_early"] for x in rows),
        "early_lift": sum(x["raised_early"] for x in rows),
        "idle_ticks": q(x["idle"] for x in rows),
        "motor_ms": q(x["motor"][0] for x in rows if x["motor"]),
        "frame_age_ms": q(x["age"][0] for x in rows if x["age"]),
        "worst_ms": max(x["worst"] for x in rows),
        "missed_ticks": sum(x["late"] for x in rows),
        "ticks": sum(x["steps"] for x in rows),
        "by_8": sum(x["elapsed"] <= 8000 for x in success),
        "by_10": sum(x["elapsed"] <= 10000 for x in success),
    }
    if "monitor" in rows[0]:
        issued = [x for x in rows if x.get("issued") is not None]
        interrupts = [
            t for x in rows for t in x["turns"] if t["interrupted"] is not None
        ]
        before = [t for x in rows for t in x["turns"][:-1]]
        out.update(
            effort=rows[0].get("effort"),
            decisions=sum(map(right, rows)),
            right_but_failed=sum(right(x) and not x["ok"] for x in rows),
            monitor=sum(map(verbal, rows)),
            opening=sum(x.get("opening") == site(x["goal"]) for x in rows)
            if all(x.get("opening") is not None for x in rows)
            else None,
            word_only=sum(verbal(x) and not right(x) for x in rows),
            choice_only=sum(right(x) and not verbal(x) for x in rows),
            no_answer=sum("choice" not in x for x in rows),
            no_text=sum(x["monitor"] < 0 for x in rows),
            all_decisions=sum(
                all(map(right, group.values())) for group in cases.values()
            ),
            started=sum(x.get("pick_active", False) for x in rows),
            correct_start=sum(
                x.get("pick_active", False) and x["pick"] == int(x["goal"] >= 3)
                for x in rows
            ),
            moved_before=sum(x["moved_before"] for x in rows),
            duration_before_s=q(x["samples"][-1] * 0.001 for x in rows),
            first_s=q(x["turns"][0]["first"] * 0.001 for x in rows),
            begin_after_s=q(x["late_after_samples"] * 0.001 for x in rows),
            answer_s=q(x["received"] * 0.001 for x in rows if "choice" in x),
            issued_s=q(x["issued"] * 0.001 for x in issued),
            after_s=q((x["issued"] - x["samples"][4]) * 0.001 for x in issued),
            final_motion=len(issued),
            fallback=sum(x["fallback"] for x in rows),
            streamed=sum(x["streamed"] for x in rows),
            four_interrupts=sum(x["interrupted"] == 4 for x in rows),
            interrupted=len(interrupts),
            requests=len(before),
            alignment_ms=q(t["interrupted"] - t["notify"] for t in interrupts),
            pre_tokens=q(x["prefix_tokens"] for x in rows),
            all_tokens=q(x["total_tokens"] for x in rows),
            after_tokens=q(x["final_tokens"] for x in rows),
            cached=q(x["turns"][-1]["cached"] for x in rows),
            prompt=q(x["turns"][0]["added"] for x in rows),
            final_input=q(x["turns"][-1]["added"] for x in rows),
            final_eval=q(
                x["turns"][-1]["history"]
                + x["turns"][-1]["added"]
                - x["turns"][-1]["cached"]
                for x in rows
            ),
        )
        if "pixel_errors" in rows[0]:
            out["pixel_mismatches"] = sum(
                x > 0 for r in rows for x in r["pixel_errors"]
            )
            out["worst_pixel_count"] = max(max(x["pixel_errors"]) for x in rows)
    return out


def edges(rows, width):
    # At fixed instructions, flipping either one of the two flashes flips the answer.
    # At fixed flashes, swapping two purchase records also flips the answer.
    pairs = {"first_light": [], "second_light": [], "both_lights": [], "still": []}
    for k in range(0, width, 5):
        for key, spec in (
            ("first_light", [(0, 2), (1, 3)]),
            ("second_light", [(0, 1), (2, 3)]),
            ("both_lights", [(0, 3), (1, 2)]),
            ("still", [(0, 4), (3, 4)]),
        ):
            pairs[key].extend((k + i, k + j) for i, j in spec)
    if width == 10:
        pairs.update(numbers=[(i, i + 5) for i in range(4)], numbers_still=[(4, 9)])
    out = {}
    groups = indexed(rows)
    for name, keys in pairs.items():
        comparisons = [(g[i], g[j]) for g in groups.values() for i, j in keys]
        same = name in ("both_lights", "still")
        assert all((a["goal"] == b["goal"]) == same for a, b in comparisons)
        stats = {
            "n": len(comparisons),
            "complete": sum(a["ok"] and b["ok"] for a, b in comparisons),
        }
        if "monitor" in rows[0]:
            stats.update(
                correct=sum(right(a) and right(b) for a, b in comparisons),
                text=sum(verbal(a) and verbal(b) for a, b in comparisons),
                comparable=sum("choice" in a and "choice" in b for a, b in comparisons),
                answer_changes=sum(
                    "choice" in a and "choice" in b and a["choice"] != b["choice"]
                    for a, b in comparisons
                ),
            )
        out[name] = stats
    return out


def ci(x):
    return np.round(np.quantile(x, [0.025, 0.975]), 5).tolist() if len(x) else None


def compare(rows, other):
    groups = defaultdict(list)
    for i, (r, s) in enumerate(zip(rows, other, strict=True)):
        assert all(
            r[k] == s[k]
            for k in ("layout", "pair", "goal", "question", "init", "reset")
        )
        assert image_matches(r, s)
        groups[r["layout"]].append(i)
    g = np.array(list(groups.values()))
    idx = g[
        np.random.default_rng(710389).integers(len(g), size=(10000, len(g)))
    ].reshape(10000, -1)
    diff = np.array(
        [int(r["ok"]) - int(s["ok"]) for r, s in zip(rows, other, strict=True)]
    )
    time = np.array([paid(r) - paid(s) for r, s in zip(rows, other, strict=True)])
    rel = np.array(
        [
            r["elapsed"] / s["elapsed"] if r["ok"] and s["ok"] else np.nan
            for r, s in zip(rows, other, strict=True)
        ]
    )
    valid = np.isfinite(rel[idx]).any(1)
    summary = {
        "gain": int(sum(diff > 0)),
        "loss": int(sum(diff < 0)),
        "pp": round(float(diff.mean() * 100), 4),
        "ci_pp": ci(diff[idx].mean(1) * 100),
        "sec": round(float(time.mean()), 5),
        "ci_s": ci(time[idx].mean(1)),
        "both": int(np.isfinite(rel).sum()),
        "ratio": q(rel[np.isfinite(rel)]),
        "ci_ratio": ci(np.nanmedian(rel[idx][valid], axis=1)) if valid.any() else None,
        "undefined": int(sum(~valid)),
    }
    if "monitor" in rows[0] and "monitor" in other[0]:
        for name, fn in (("decisions", right), ("monitor", verbal)):
            v = np.array(
                [int(fn(r)) - int(fn(s)) for r, s in zip(rows, other, strict=True)]
            )
            summary[name] = {
                "pp": round(float(v.mean() * 100), 4),
                "ci_pp": ci(v[idx].mean(1) * 100),
            }
    return summary


def report(data, main):
    width = 5 if data["split"] == "dev" else 10
    groups = {
        "core": primary,
        "all": lambda g: g,
        "still": lambda g: [r for r in g if r["pair"] % 5 == 4],
        "different": lambda g: [r for r in g if r["pair"] % 5 in (1, 2)],
        "same": lambda g: [r for r in g if r["pair"] % 5 in (0, 3)],
        "bowl": lambda g: [r for r in primary(g) if r["goal"] < 3],
        "bottle": lambda g: [r for r in primary(g) if r["goal"] >= 3],
    }
    results = {}
    for name, rows in data["runs"].items():
        verify(rows, width)
        results[name] = {"edges": edges(rows, width)}
        for title, sub in groups.items():
            piece = sub(rows)
            if piece:
                results[name][title] = metric(piece)
    for name in main:
        subset = data["runs"][name]
        for k, rows in data["runs"].items():
            if name == k:
                continue
            results[name].setdefault("comparison", {})[k] = {
                v: compare(groups[v](subset), groups[v](rows))
                for v in ("core", "all", "still")
            }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path, nargs="+")
    p.add_argument("--compare", nargs="*", default=[])
    a = p.parse_args()
    packed = get(a.file[0])
    for path in a.file[1:]:
        more = get(path)
        assert more["split"] == packed["split"]
        assert not set(more["runs"]) & set(packed["runs"])
        packed["runs"].update(more["runs"])
    print(
        json.dumps(report(packed, a.compare), sort_keys=True, indent=1, allow_nan=False)
    )
