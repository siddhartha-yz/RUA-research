"""Recompute step costs and matched displacement errors from a two-frame run."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from clocks import scrub
from frequency import interval, score, vectors
from summarize import stats


def export(a, plan):
    lines = []
    starts = {}
    for row in map(json.loads, (a.run / "live.jsonl").read_text().splitlines()):
        i = row["index"]
        with np.load(a.run / (row["label"] + ".npz")) as z:
            m = z["motion"]
            assert np.array_equal(starts.setdefault(i, m[:11]), m[:11])
        r = scrub(row)
        r.update(
            stride=row["stride"],
            paired=row["paired"],
            scores=score(row, plan[i], a.data),
        )
        for public, full in zip(r["frames"], row["frames"], strict=True):
            public.update(n=full["n"], pre=full["pre"], reported=full["reported"])
        lines.append(json.dumps(r, separators=(",", ":")) + "\n")
    assert len(starts) == 24 and len(lines) == 192
    a.table.write_bytes(gzip.compress("".join(lines).encode(), mtime=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--run", type=Path)
    p.add_argument("--table", type=Path, default=Path("twoview.jsonl.gz"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    if a.run:
        export(a, plan)
    rows = list(
        map(json.loads, gzip.decompress(a.table.read_bytes()).decode().splitlines())
    )
    assert len(rows) == 192 and len(plan) == 24
    cells = {}
    for i, v in enumerate(plan):
        cells.setdefault((v["suite"], v["split"]), []).append(i)
    rng = np.random.default_rng(81121)
    ix = np.concatenate(
        [rng.choice(g, (10000, len(g))) for g in cells.values()], axis=1
    )
    result = {"arms": {}, "paired": {}}
    deviations = set()
    lengths = {}
    bags = {}
    for name in ("s1", "p1", "s2", "p2"):
        stride = int(name[1])
        pair = name[0] == "p"
        sub = sorted(
            [r for r in rows if r["paired"] == pair and r["stride"] == stride],
            key=lambda r: (r["index"], r["branch"]),
        )
        assert [(r["index"], r["branch"]) for r in sub] == [
            (i, b) for i in range(24) for b in (0, 1)
        ]
        after_first = []
        late = miss = n_images = used = 0
        first = []
        age = []
        cost = []
        for r in sub:
            fs = {f["frame"]: f for f in r["frames"]}
            assert fs and len(fs) == len(r["frames"]) and 0 in fs
            n_images += len(fs)
            cost.append(sum(f["total"] for f in fs.values()))
            for j, f in fs.items():
                k = (r["index"], r["branch"])
                assert lengths.setdefault(k, f["n"]) == f["n"]
                if j > 0:
                    after_first.append(f)
            ids = set()
            for j, (s, q) in enumerate(zip(r["steps"], r["compute"], strict=True)):
                v = q["version"]
                expect = -1 if j < 2 else (j - 2) // stride * stride
                assert v <= expect
                if v != expect or s["missed"]:
                    deviations.add(r["index"])
                miss += int(s["missed"])
                late += int(v != expect)
                if v < 0 or s["missed"]:
                    continue
                assert v % stride == 0 and fs[v]["end"] <= q["sent"] + 0.001
                if not ids:
                    first.append(s["applied"])
                age.append(s["applied"] - fs[v]["capture"])
                ids.add(v)
            used += len(ids)
        bags[name] = vectors(sub)
        result["arms"][name] = {
            "offered": 48 * (8 // stride),
            "encoded": n_images,
            "used": used,
            "version_misses": late,
            "missing_actions": miss,
            "first_ms": stats(first),
            "age_ms": stats(age),
            "mean_encoder_busy_ms_per_window": round(float(np.mean(cost)), 5),
            "excluding_first_ms": {
                k: stats([f[k] for f in after_first])
                for k in ["total", "pre", "reported"]
            },
            "means": {k: round(float(v.mean()), 6) for k, v in bags[name].items()},
            "switch_closer": int(bags[name]["switch_closer"].sum()),
        }
    result["matched_input_lengths"] = {
        "branches": len(lengths),
        "min": min(lengths.values()),
        "max": max(lengths.values()),
    }
    for x, y in [("p2", "s2"), ("p2", "s1"), ("p1", "s1"), ("s2", "s1")]:
        result["paired"][x + "_minus_" + y] = {
            k: interval(v - bags[y][k], ix) for k, v in bags[x].items()
        }
    good = [i for i in range(len(plan)) if i not in deviations]
    result["timing_sensitivity"] = {
        "affected_starts": sorted(deviations),
        "n_complete": len(good),
        "complete_only_means": {
            s: {k: round(float(v[good].mean()), 6) for k, v in tbl.items()}
            for s, tbl in bags.items()
        },
    }
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, v in result["arms"].items():
        print(
            k,
            v["used"],
            v["version_misses"],
            v["means"]["switch_end_mm"],
            v["means"]["mean_path_mm"],
            v["excluding_first_ms"]["total"],
            v["mean_encoder_busy_ms_per_window"],
        )


if __name__ == "__main__":
    main()
