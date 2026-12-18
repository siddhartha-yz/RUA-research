"""Paired timing and motion errors in the rate experiment. Use --run to export."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from clocks import scrub
from summarize import stats


def score(r, item, data):
    with np.load(data / item["folder"] / "targets" / (item["key"] + ".npz")) as z:
        expert = z["paths"][:, :, :3] * 1000.0
        grip = z["actual"][r["branch"], :, 6]
    b = r["branch"]
    pred = np.array([s["position"] for s in r["steps"]]) * 1000.0
    d = np.linalg.norm(pred - expert[b, 1:], axis=-1)
    alt = np.linalg.norm(pred - expert[1 - b, -1], axis=-1)[-1]
    # Second difference at a 0.1 s spacing. Ignore acceleration across the reset.
    move = np.diff(pred, n=2, axis=0) * 0.1
    actual = np.diff(expert[b, 1:], n=2, axis=0) * 0.1

    def rms(x):
        return float(np.sqrt((x**2).sum(-1).mean()))

    def changes(g):
        g = np.sign(g)
        g = g[g != 0]
        return int(np.count_nonzero(np.diff(g)))

    return {
        "end_mm": float(d[-1]),
        "path_mm": float(d.mean()),
        "closer": bool(d[-1] < alt),
        "acc_rms": rms(move),
        "acc_err_rms": rms(move - actual),
        "expert_acc_rms": rms(actual),
        "flips": changes([q["action"][6] for q in r["steps"]]),
        "expert_flips": changes(grip),
    }


def export(a, plan):
    out = []
    starts = {}
    for line in (a.run / "live.jsonl").read_text().splitlines():
        r = json.loads(line)
        i = r["index"]
        with np.load(a.run / (r["label"] + ".npz"), allow_pickle=False) as z:
            m = z["motion"]
            # Before any new observation can enter control all four rates match.
            assert np.array_equal(starts.setdefault(i, m[:11]), m[:11])
        q = scrub(r)
        q.update(stride=r["stride"], scores=score(r, plan[i], a.data))
        out.append(json.dumps(q, separators=(",", ":")) + "\n")
    assert len(out) == 192 and len(starts) == 24
    a.table.write_bytes(gzip.compress("".join(out).encode(), mtime=0))


def interval(x, ix):
    return {
        "mean": round(float(x.mean()), 5),
        "ci": np.percentile(x[ix].mean(-1), [2.5, 97.5]).round(5).tolist(),
    }


def vectors(sub):
    samples = {}
    for b, name in [(1, "switch"), (0, "keep")]:
        tbl = [r["scores"] for r in sub if r["branch"] == b]
        assert len(tbl) == 24
        for k in tbl[0]:
            samples[name + "_" + k] = np.array([s[k] for s in tbl], float)
    for k in ["path_mm", "end_mm", "acc_rms", "acc_err_rms", "flips"]:
        samples["mean_" + k] = (samples["keep_" + k] + samples["switch_" + k]) / 2.0
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--table", type=Path, default=Path("rates.jsonl.gz"))
    p.add_argument("--run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    if a.run:
        export(a, plan)
    rs = list(
        map(json.loads, gzip.decompress(a.table.read_bytes()).decode().splitlines())
    )
    assert len(rs) == 192 and len(plan) == 24
    gs = {}
    for i, row in enumerate(plan):
        gs.setdefault((row["suite"], row["split"]), []).append(i)
    rng = np.random.default_rng(81121)
    ix = np.concatenate([rng.choice(v, (10000, len(v))) for v in gs.values()], axis=1)
    result = {"groups": {}, "paired": {}}
    bags = {}
    deviations = set()
    for stride in [1, 2, 4, 8]:
        sub = sorted(
            [r for r in rs if r["stride"] == stride],
            key=lambda r: (r["index"], r["branch"]),
        )
        assert [(r["index"], r["branch"]) for r in sub] == [
            (i, b) for i in range(24) for b in (0, 1)
        ]
        late = unused = miss = changed = 0
        walls = []
        age = []
        ticks = []
        complete = []
        for r in sub:
            assert r["sim_ms"] == 1000 and r["physics_steps"] == 500
            fs = {f["frame"]: f for f in r["frames"]}
            used = set()
            activated = False
            effects = []
            for j, (step, q) in enumerate(zip(r["steps"], r["compute"], strict=True)):
                v = q["version"]
                expect = -1 if j < 2 else ((j - 2) // stride) * stride
                assert v <= expect
                late += int(v != expect)
                if v != expect or step["missed"]:
                    deviations.add(r["index"])
                miss += int(step["missed"])
                if v < 0 or step["missed"]:
                    continue
                assert v % stride == 0 and fs[v]["end"] <= q["sent"] + 0.001
                if not activated:
                    walls.append(step["applied"])
                    activated = True
                age.append(step["applied"] - fs[v]["capture"])
                used.add(v)
                effects.append(v)
            ticks.append(len(used))
            unused += len(fs) - len(used)
            complete.append(len(fs))
            changed += int(len(effects) == 8)
        vecs = vectors(sub)
        bags[stride] = vecs
        result["groups"][str(stride)] = {
            "windows": 48,
            "expected_images": 48 * (8 // stride),
            "encoded": sum(complete),
            "used": sum(ticks),
            "unused": unused,
            "version_misses": late,
            "missing_actions": miss,
            "windows_with_eight_updates_or_reuses": changed,
            "first_ms": stats(walls),
            "age_ms": stats(age),
            "averages": {k: round(float(x.mean()), 6) for k, x in vecs.items()},
            "counts": {
                k: int(x.sum())
                for k, x in vecs.items()
                if k.startswith(("keep_", "switch_"))
                and ("closer" in k or "flips" in k)
            },
        }
    for other in [2, 4, 8]:
        result["paired"]["1_minus_" + str(other)] = {
            k: interval(v - bags[other][k], ix) for k, v in bags[1].items()
        }
    # Supplemental sensitivity only. Do not replace or filter the main results.
    good = [i for i in range(len(plan)) if i not in deviations]
    result["timing_sensitivity"] = {
        "affected_starts": sorted(deviations),
        "n_complete": len(good),
        "complete_only_means": {
            str(s): {k: round(float(v[good].mean()), 6) for k, v in tbl.items()}
            for s, tbl in bags.items()
        },
    }
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, v in result["groups"].items():
        print(
            k,
            v["used"],
            v["version_misses"],
            v["first_ms"],
            v["averages"]["switch_end_mm"],
            v["averages"]["mean_path_mm"],
        )


if __name__ == "__main__":
    main()
