"""Export anonymous loss summaries. Recompute paired assignment checks with NumPy."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from selection import split

ARMS = ("early", "full", "mix")
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def export(root, folder, table, arms):
    data = root / "prepared"
    seen = set()
    phrases = set()
    for p in sorted(data.glob("train-*/targets/*.npz")):
        with np.load(p, allow_pickle=False) as z:
            key = str(z["task"]), int(z["demo"])
        group = split(*key)
        if group in ("dev", "train"):
            seen.add(key)
        if group == "train":
            rows = json.loads(
                (p.parents[1] / "observations" / "inputs.json").read_text()
            )
            row = next(r for r in rows if r["id"] == p.stem)
            phrases.add(row["new"].lower().strip())
    paths = sorted((root / "changed").glob("train-*/targets/*.npz"))
    assert len(paths) == 378
    with np.load(folder / "assignment.npz", allow_pickle=False) as z:
        metrics = {k: z[k].reshape(3, 4, len(paths), 5, 10).mean((1, 4)) for k in arms}
    # Preserve cluster identity within this table only. No task or example ID,
    # utterance, action, feature, policy state, or outcome metadata are released.
    rows = []
    for i, p in enumerate(paths):
        with np.load(p, allow_pickle=False) as z:
            key = str(z["task"]), int(z["demo"])
            offset = int(z["offset"])
        if key in seen:
            continue
        words = json.loads(
            (p.parents[1] / "observations" / (p.stem + ".json")).read_text()
        )["new"]
        matches = sum(w.lower().strip() in phrases for w in words)
        rows.append(
            {
                "source": key,
                "suite": key[0].split("/")[0],
                "held": split(*key) == "novel",
                "overlap": matches,
                "offset_bin": 0 if offset < 10 else 1 if offset < 19 else 2,
                **{arm: fields[:, i].tolist() for arm, fields in metrics.items()},
            }
        )
    codes = {k: i for i, k in enumerate(sorted({r["source"] for r in rows}))}
    for row in rows:
        row["source"] = codes[row["source"]]
    table.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n"
                for r in rows
            ).encode(),
            mtime=0,
        )
    )


def summarize(rows, arms):
    sources = [r["source"] for r in rows]
    identifiers = sorted(set(sources))
    n = len(identifiers)
    draws = np.random.default_rng(4049).multinomial(n, np.full(n, 1 / n), size=5000)
    counts = draws[:, [identifiers.index(s) for s in sources]]
    w = counts / counts.sum(1, keepdims=True)

    def metric(x):
        return {
            "value": round(float(np.mean(x)), 9),
            "interval": np.quantile(w @ x, [0.025, 0.975]).round(9).tolist(),
        }

    result = {"pairs": len(rows), "sources": n}
    scores = {}
    for arm in arms:
        raw = np.array([r[arm] for r in rows])
        assert raw.shape == (len(rows), 3, 5) and np.isfinite(raw).all()
        mean = raw.mean(1)
        by = raw[:, :, 1] - raw[:, :, 0]
        gap = mean[:, 1] - mean[:, 0]
        wins = (gap > 0).astype(float) + 0.5 * (gap == 0)
        scores[arm] = {"win": wins, "swap_advantage": gap, "correct_mse": mean[:, 0]}
        ratio = 1 - (w @ mean[:, 4]) / (w @ mean[:, 2])
        result[arm] = {
            "wins": int(np.sum(gap > 0)),
            "ties": int(np.sum(gap == 0)),
            "by_seed_win": ((by > 0) + 0.5 * (by == 0)).mean(0).round(8).tolist(),
            "by_seed_advantage": by.mean(0).round(8).tolist(),
            "contrast_skill": {
                "value": round(1 - float(mean[:, 4].mean() / mean[:, 2].mean()), 8),
                "interval": np.quantile(ratio, [0.025, 0.975]).round(8).tolist(),
            },
            **{k: metric(v) for k, v in scores[arm].items()},
        }
    base = arms[0]
    for arm in arms[1:]:
        result[arm + "_minus_" + base] = {
            k: metric(v - scores[base][k]) for k, v in scores[arm].items()
        }
        diff = scores[arm]["win"] - scores[base]["win"]
        result[arm + "_minus_" + base]["gain_pairs"] = int((diff == 1).sum())
        result[arm + "_minus_" + base]["lost_pairs"] = int((diff == -1).sum())
    return result


def report(table, arms):
    rows = list(map(json.loads, gzip.decompress(table.read_bytes()).splitlines()))
    assert len(rows) == 306 and len({r["source"] for r in rows}) == 99
    groups = {
        "all": rows,
        "first10": [r for r in rows if r["offset_bin"] == 0],
        "after_first_second": [r for r in rows if r["offset_bin"] >= 1],
        "after19": [r for r in rows if r["offset_bin"] == 2],
        "held_out_task": [r for r in rows if r["held"]],
        **{k: [r for r in rows if r["suite"] == k] for k in SUITES},
    }
    return {
        "overlap_lower_stripped": sum(r["overlap"] for r in rows),
        "arms": list(arms),
        **{k: summarize(v, arms) for k, v in groups.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--offline", type=Path, default=Path("offline_tail"))
    p.add_argument("--table", type=Path, default=Path("tail_pairs.jsonl.gz"))
    p.add_argument("--out", type=Path, default=Path("tail_matches.json"))
    p.add_argument("--scores", type=Path, default=Path("tail_scores.json"))
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    arms = ("repeat", "add") if a.extra else ARMS
    base = arms[0]
    if a.root:
        export(a.root, a.offline, a.table, arms)
    r = report(a.table, arms)
    previous = json.loads(a.scores.read_text())["assignment"]
    for src, dst in [
        ("unseen_source", "all"),
        ("held_out_task", "held_out_task"),
        ("after_first_second", "after_first_second"),
    ]:
        for arm in arms:
            for name, column in [
                ("win", "paired_win"),
                ("swap_advantage", "paired_cost_advantage"),
            ]:
                for key in [arm] + ([] if arm == base else [arm + "_minus_" + base]):
                    assert r[dst][key][name] == previous[src][column][key]
            assert (
                abs(
                    r[dst][arm]["contrast_skill"]["value"]
                    - previous[src][arm]["contrast_skill"]["value"]
                )
                < 1e-7
            )
    a.out.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print("verified", r["all"]["pairs"], r["all"][arms[1] + "_minus_" + base]["win"])


if __name__ == "__main__":
    main()
