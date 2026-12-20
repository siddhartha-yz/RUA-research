"""Check if a different *actual* recommendation transfers the earlier motion.

Use private physics logs to compare a recipient, a donor, and a third run with
only the second decision replaced. The third LM request is free to disagree.
"""

import argparse, json
from pathlib import Path
import numpy as np


def path(prefix):
    record = json.loads(prefix.with_suffix(".json").read_text())
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as x:
        return record, {k: x[k] for k in ("poses", "cmd", "views", "path")}


def check(root):
    def full(i, label, seed):
        group = "butter_frozen" if label.startswith("new") else "frozen_held"
        return path(root / group / f"{i:03d}_{label}_{seed}")

    rows = []
    for f in sorted((root / "exchange_frozen").glob("*.json")):
        x, log = path(f)
        i = x["id"]
        label = x["label"]
        seed = x["seed"]
        original, donor = "go", "new" + label[-1]
        if label.startswith("take"):
            original, donor = donor, original
        a, base = full(i, original, seed)
        b, source = full(i, donor, seed)
        p, q, r = (w["requests"] for w in (a, b, x))
        t = r[1]["used"]
        assert x["goal"] == a["goal"] and a["goal"] != b["goal"]
        assert p[1]["used"] == q[1]["used"] == t
        assert p[1]["code"] == r[1]["code"]
        assert r[1]["forced"] == q[1]["code"]
        assert all(ev["code"] == ev["forced"] for j, ev in enumerate(r) if j != 1)
        assert all(
            np.array_equal(u["views"][: t + 1], log["views"][: t + 1])
            for u in (base, source)
        )
        assert all(
            np.array_equal(u["poses"][: t + 1], log["poses"][: t + 1])
            for u in (base, source)
        )
        horizon = min(
            x["task_steps"],
            *(v[2]["at"] if len(v) > 2 else x["task_steps"] for v in (q, r)),
        )
        assert horizon > t
        donor_same = all(
            np.array_equal(
                log[k][: horizon + int(k in ("poses", "path"))],
                source[k][: horizon + int(k in ("poses", "path"))],
            )
            for k in ("cmd", "poses", "path", "views")
        )
        recipient_diff = float(
            np.max(
                np.linalg.norm(
                    log["poses"][t : horizon + 1, :3]
                    - base["poses"][t : horizon + 1, :3],
                    axis=1,
                )
            )
            * 1000
        )
        k = min(t + 10, horizon)
        delta = float(np.linalg.norm(log["poses"][k, :3] - base["poses"][k, :3]) * 1000)
        rows.append(
            dict(
                i=i,
                label=label,
                seed=seed,
                original=p[1]["code"],
                donor=q[1]["code"],
                original_target=a["goal"],
                donor_target=b["goal"],
                at=t,
                end=horizon,
                donor_same=donor_same,
                max_change_mm=recipient_diff,
                first_s_mm=delta,
                donor_in=b["goal"] in x["in_basket"],
                correct=x["success"],
                original_success=a["success"],
                same_next_request=len(r) == len(q) == 2
                or (len(r) > 2 and len(q) > 2 and r[2]["at"] == q[2]["at"]),
            )
        )
    assert len(rows) == 72
    return rows


def summarize(rows):
    return dict(
        n=len(rows),
        before=sum(x["original_success"] for x in rows),
        same=sum(x["donor_same"] and x["same_next_request"] for x in rows),
        switch=sum(x["donor"] != x["original"] for x in rows),
        over_10mm=sum(x["first_s_mm"] > 10 for x in rows),
        p50_shift_mm=float(np.median([x["first_s_mm"] for x in rows])),
        min_steps=min(x["end"] - x["at"] for x in rows),
        donor_in=sum(x["donor_in"] for x in rows),
        after=sum(x["correct"] for x in rows),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    rows = check(a.root)
    print(summarize(rows))
    (a.root / "causal_paths.json").write_text(json.dumps(rows, allow_nan=False))
