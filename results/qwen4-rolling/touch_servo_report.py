"""Validate paired immediate versus next-command changes in simulation."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from touch_branch_report import verify, win

HERE = Path(__file__).resolve().parent
DETAILS = ("i20", "i100", "i500", "until")


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def verify_servo(branch, servo):
    verify(branch)
    lookup = {(r["source"], r["trial"]): r for r in branch if "normal" in r}
    assert len(lookup) == len(servo) == 58
    for r in servo:
        assert set(r) == {"source", "trial", "wait", "now"}
        base = lookup.pop((r["source"], r["trial"]))
        w, n = r["wait"], r["now"]
        assert (w["first"], w["second"]) == (
            base["normal"]["first"],
            base["normal"]["second"],
        )
        assert w["wait"] == n["wait"] == (-base["alarm"]) % 100
        assert 0 <= w["offset_mm"] == n["offset_mm"] < 1000
        if not w["offset_mm"]:
            assert w == n
        for a in [w, n]:
            assert set(a) == {"first", "second", "wait", "offset_mm", *DETAILS}
            assert type(a["first"]) is bool and type(a["second"]) is bool
            assert all(type(a[k]) in (float, int) and 0 <= a[k] < 1e10 for k in DETAILS)
            assert a["i20"] <= a["i100"] <= a["i500"] and a["until"] <= a["i100"]
            if a["wait"] == 0:
                assert not a["offset_mm"] and not a["until"]
    assert not lookup


def passed(r, k):
    return int(r[k]["first"] and r[k]["second"])


def paired(rows, fn):
    d = np.array([fn(r) for r in rows], float)
    group = np.array([r["source"] for r in rows], int)
    sums = np.bincount(group, weights=d, minlength=13)
    sizes = np.bincount(group, minlength=13)
    rep = np.random.default_rng(7122026).integers(0, 13, (10000, 13))
    den = sizes[rep].sum(1)
    valid = den > 0
    est = sums[rep].sum(1)[valid] / den[valid]
    return {
        "n": len(rows),
        "mean": round(float(np.mean(d)), 7),
        "median": round(float(np.median(d)), 7),
        "up": int((d > 0).sum()),
        "down": int((d < 0).sum()),
        "lower_sources": int((sums < 0).sum()),
        "higher_sources": int((sums > 0).sum()),
        "interval": np.quantile(est, [0.025, 0.975]).round(7).tolist(),
        "effective": len(est),
    }


def summary(branch, servo):
    verify_servo(branch, servo)
    n = len(servo)
    unaffected = [r for r in branch if not r["excluded"] and "normal" not in r]
    fixed = sum(win(r) for r in unaffected)
    out = {
        "affected": n,
        "unaffected": len(unaffected),
        "fixed_success": fixed,
        "nonzero": sum(r["wait"]["offset_mm"] > 0 for r in servo),
        "waiting_ms": np.quantile(
            [r["wait"]["wait"] for r in servo], [0, 0.5, 0.95, 1]
        ).tolist(),
        "zero_wait": sum(r["wait"]["wait"] == 0 for r in servo),
    }
    expanded = servo + [
        {"source": r["source"], "wait": r["keep"], "now": r["keep"]} for r in unaffected
    ]
    out["diff_success_all"] = paired(
        expanded, lambda r: passed(r, "now") - passed(r, "wait")
    )
    for k in ("wait", "now"):
        v = sum(passed(r, k) for r in servo)
        out[k] = {
            "success": fixed + v,
            "triggers_success": v,
            "first_out": sum(r[k]["first"] for r in servo),
        }
    for metric in DETAILS:
        s = paired(servo, lambda r, m=metric: r["now"][m] - r["wait"][m])
        for method in ("wait", "now"):
            x = [r[method][metric] for r in servo]
            s[method] = np.quantile(x, [0.5, 0.95, 1]).round(7).tolist()
            s[method + "_mean"] = round(float(np.mean(x)), 7)
        out[metric] = s
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    rows = (
        [
            r
            for i in range(13)
            for r in json.loads((args.raw / f"{i:02d}.json").read_text())
        ]
        if args.raw
        else load(HERE / "touch_servo_scores.json.gz")
    )
    report = summary(load(HERE / "touch_branch_scores.json.gz"), rows)
    if args.export:
        args.export.write_bytes(
            gzip.compress(
                json.dumps(rows, sort_keys=True, allow_nan=False).encode(), mtime=0
            )
        )
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))
