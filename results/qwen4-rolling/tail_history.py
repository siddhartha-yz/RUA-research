"""Recheck teacher-forced scores from anonymous per-trajectory averages, with NumPy.

Each metric row is a mean over the four draws, three seeds and selected ticks
for that trajectory. Nothing can be replayed from this table.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from selection import split

METRICS = ("mse7", "mse6", "wrong_sign")
CUTS = (
    "first10",
    "after19",
    "after19_active",
    "after19_flip",
    "after19_no_flip",
    "all",
)


def export(a, arms):
    groups = {"test": [], "novel": []}
    for p in sorted(a.data.glob("train-*/targets/*.npz")):
        with np.load(p, allow_pickle=False) as z:
            k = str(z["task"]), int(z["demo"])
        name = split(*k)
        if name in groups:
            groups[name].append(k)
    out = []
    for name, ids in groups.items():
        code = {k: i for i, k in enumerate(sorted(set(ids)))}
        with np.load(a.offline / (name + ".npz"), allow_pickle=False) as f:
            fields = {k: f[k] for k in (*arms, *CUTS)}
        assert fields["all"].shape[0] == 2 * len(ids)
        for j in range(2 * len(ids)):
            section = {}
            for k in CUTS:
                use = fields[k][j]
                if use.any():
                    section[k] = {
                        "n": int(use.sum()),
                        **{
                            arm: fields[arm][:, j][:, use].mean((0, 1)).tolist()
                            for arm in arms
                        },
                    }
            out.append(
                {
                    "set": name,
                    "source": code[ids[j // 2]],
                    "branch": "switch" if j % 2 else "keep",
                    "means": section,
                }
            )
    text = "".join(
        json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in out
    )
    a.table.write_bytes(gzip.compress(text.encode(), mtime=0))


def check(a, arms):
    rows = list(map(json.loads, gzip.decompress(a.table.read_bytes()).splitlines()))
    report = json.loads(a.scores.read_text())
    assert len(rows) == 496
    checked = 0
    for name in ("test", "novel"):
        for branch in ("keep", "switch"):
            q = [r for r in rows if r["set"] == name and r["branch"] == branch]
            for cut in CUTS:
                expected = report[name][branch][cut]
                ids = [r["source"] for r in q if cut in r["means"]]
                local = [r["means"][cut] for r in q if cut in r["means"]]
                n = len(set(ids))
                assert n == expected["sources"] and len(local) == expected["pairs"]
                assert sum(item["n"] for item in local) == expected["ticks"]
                draws = np.random.default_rng(4049).multinomial(
                    n, np.ones(n) / n, size=5000
                )
                counts = draws[:, np.searchsorted(sorted(set(ids)), ids)]
                w = counts / counts.sum(1, keepdims=True)
                values = {arm: np.array([v[arm] for v in local]) for arm in arms}
                for arm in arms[1:]:
                    values[arm + "_minus_" + arms[0]] = values[arm] - values[arms[0]]
                for key, value in values.items():
                    mu = value.mean(0)
                    ci = np.quantile(w @ value, [0.025, 0.975], axis=0)
                    for col, metric in enumerate(METRICS):
                        e = expected[metric][key]
                        assert abs(mu[col] - e["value"]) < 1e-9
                        assert np.allclose(ci[:, col], e["interval"], rtol=0, atol=1e-9)
                        checked += 1
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--offline", type=Path, default=Path("offline_tail"))
    p.add_argument("--table", type=Path, default=Path("tail_history.jsonl.gz"))
    p.add_argument("--scores", type=Path, default=Path("tail_scores.json"))
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    arms = ("repeat", "add") if a.extra else ("early", "full", "mix")
    if a.data:
        export(a, arms)
    print("Means and intervals verified", check(a, arms))
