"""Recalculate the published LIBERO-Object random-effects summaries, without importing external code."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

DIGEST = "2336428ef7ac2e78d778f4723ab0a4343f28d9cc1c1c19921b5617ec540bd177"


def pooled(table, metric):
    values = {}
    for row in table:
        if row["statistic"] != metric or float(row["size"]) != 1:
            continue
        pair = (row["policy"], int(row["task"]))
        assert pair not in values and row["suite"] == "libero_object"
        err = float(row["se"])
        if err == 0:
            err = 0.5 / int(row["n_inits"])
        assert err > 0
        values[pair] = float(row["estimate"]), err**2
    assert len(values) == 60 and {k[1] for k in values} == set(range(10))

    def mean_and_precision(extra_variance):
        total = sum(1 / (v + extra_variance) for _, v in values.values())
        return sum(m / (v + extra_variance) for m, v in values.values()) / total, total

    avg, weight = mean_and_precision(0)
    q = sum((v - avg) ** 2 / s for v, s in values.values())
    adjust = weight - sum(1 / s**2 for _, s in values.values()) / weight
    variance = max(0, (q - len(values) + 1) / adjust)
    mean, prec = mean_and_precision(variance)
    half_width = 1.959963984540054 / math.sqrt(prec)
    return tuple(
        round(100 * x, 3) for x in (mean, mean - half_width, mean + half_width)
    ), sum(m > 0 for m, _ in values.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "file",
        type=Path,
        help="Original cells_libero_object.csv at the revision in coverage_literature.md",
    )
    args = p.parse_args()
    if hashlib.sha256(args.file.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("CSV differs from the file used in the audit")
    with args.file.open(newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    for key in ("approach|loss", "grasp|loss", "release|loss", "A-G"):
        est, pos = pooled(table, key)
        print(key, est, "pp, positive estimates", pos, "of 60")


if __name__ == "__main__":
    main()
