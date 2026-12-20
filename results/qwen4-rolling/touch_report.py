"""Anonymous per-trial onset times and counts for a fixed-plan contact test."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENDPOINTS = (100, 300, 500, 700, 1000)
TIMES = np.arange(-520, 1022, 2)
METRICS = ("any", "rare", "present", "absent", "paired", "any100", "rare100")


def read(p):
    return json.loads(p.read_bytes())


def contact(r):
    x = np.array(r["contact"])
    assert (
        x.shape == TIMES.shape
        and x.dtype.kind in "iu"
        and np.isin(x, [0, 1, 2, 3]).all()
    )
    return x


def seen(x):
    """Per demonstration, a pattern can be seen once, not once per substep."""
    onehot = x[:, None] == np.arange(4)[None, :]
    return np.lib.stride_tricks.sliding_window_view(onehot, 21, axis=0).any(-1)


def first(signal, slow=False):
    assert signal.shape == (751,)
    if slow:
        k = np.flatnonzero(signal[::50])
        return int(k[0] * 100 - 500) if len(k) else None
    v = np.lib.stride_tricks.sliding_window_view(signal, 10).all(-1)
    k = np.flatnonzero(v)
    return int((k[0] + 9) * 2 - 500) if len(k) else None


def detect(x, counts, own):
    val = x[10:-10]
    idx = np.arange(len(val)), val
    rare = counts[idx] < 2
    any_touch = val != 0
    out = {
        "any": first(any_touch),
        "rare": first(rare),
        "present": first(rare & any_touch),
        "absent": first(rare & ~any_touch),
        "paired": first(~own[idx]),
        "any100": first(any_touch, True),
        "rare100": first(rare, True),
    }
    return out


def extract(raw, coverage):
    inp = read(coverage / "input/pairs.json")
    assert len(inp) == 32 and len({a["source"] for a in inp}) == 32
    data = []
    for row in inp:
        rid = f"{row['i']:03d}"
        item = read(raw / (rid + ".json"))
        assert row["i"] == item["i"] and row["division"] == item["split"]
        trials = item["runs"]
        assert len(trials) == 9 and trials[0]["xy"] == [0, 0]
        assert {tuple(r["xy"]) for r in trials} == {
            (0, 0),
            *((v, 0) for v in [-30, -15, 15, 30]),
            *((0, v) for v in [-30, -15, 15, 30]),
        }
        assert not trials[0]["excluded"]
        with np.load(
            coverage / "demos" / rid / "demogo" / "sim.npz", allow_pickle=False
        ) as demo:
            saved = np.ascontiguousarray(demo["motion"], dtype="<f8")
            assert hashlib.sha256(saved.tobytes()).hexdigest() == trials[0]["check"], (
                rid
            )
        data.append(item)
    calibration = [seen(contact(a["runs"][0])) for a in data if a["split"] == "train"]
    assert len(calibration) == 19
    counts = np.sum(calibration, axis=0)
    rows = []
    for group, item in enumerate(a for a in data if a["split"] != "train"):
        own = seen(contact(item["runs"][0]))
        for trial, r in enumerate(item["runs"]):
            d = sum(abs(c) for c in r["xy"])
            row = {
                "source": group,
                "test": item["split"] == "test",
                "trial": trial,
                "mm": d,
                "excluded": r["excluded"],
            }
            if not r["excluded"]:
                row.update(first_out=r["first_out"], second_in=r["second_in"])
                row.update(detect(contact(r), counts, own))
            rows.append(row)
    return rows


def verify(rows):
    assert len(rows) == 117
    assert sorted({r["source"] for r in rows}) == list(range(13))
    assert sum(r["test"] for r in rows) == 8 * 9
    for i in range(13):
        ss = [r for r in rows if r["source"] == i]
        assert len(ss) == 9 and len({r["test"] for r in ss}) == 1
        assert sorted(r["trial"] for r in ss) == list(range(9))
        assert sorted(r["mm"] for r in ss) == [0] + [15] * 4 + [30] * 4
        for r in ss:
            assert all(v is None or type(v) in (int, bool) for v in r.values())
            keys = {"source", "trial", "test", "mm", "excluded"}
            assert (r["mm"] == 0) == (r["trial"] == 0)
            if not r["excluded"]:
                keys.update({"first_out", "second_in", *METRICS})
                for k in METRICS:
                    if r[k] is not None:
                        assert (
                            -500 <= r[k] <= 1000
                            and r[k] % (100 if k.endswith("100") else 2) == 0
                        )
            else:
                assert r["mm"]
            assert set(r) == keys


def success(r):
    return r["first_out"] and r["second_in"]


def fired(r, k, cut):
    return r[k] is not None and r[k] <= cut


def counts(rows, cut=500):
    result = {
        "n": len(rows),
        "first_out": sum(r["first_out"] for r in rows),
        "second_in": sum(r["second_in"] for r in rows),
    }
    for v, label in [(False, "fail"), (True, "succeed")]:
        a = [r for r in rows if success(r) == v]
        item = {"n": len(a)}
        for key in METRICS:
            x = [r[key] for r in a if fired(r, key, cut)]
            item[key] = len(x)
        for k in ("rare", "any"):
            t = [r[k] for r in a if fired(r, k, cut)]
            item["median_" + k] = float(np.median(t)) if t else None
        item["both"] = sum(fired(r, "rare", cut) and fired(r, "any", cut) for r in a)
        item["rare_absent_no_any"] = sum(
            fired(r, "absent", cut) and not fired(r, "any", cut) for r in a
        )
        item["never_switch_on"] = sum(not fired(r, "any", 1000) for r in a)
        result[label] = item
    return result


def paired(rows):
    sample = np.random.default_rng(20261220).integers(0, 13, (10000, 13))
    out = {}
    for v, label in [(False, "fail"), (True, "succeed")]:
        ss = [
            [r for r in rows if r["source"] == i and success(r) == v] for i in range(13)
        ]
        den = np.array([len(s) for s in ss])
        sizes = den[sample].sum(1)
        out[label] = {"n": int(den.sum()), "sources": int(np.sum(den > 0))}
        if not den.sum():
            continue
        for a, b in [("rare", "any"), ("rare", "rare100"), ("paired", "rare")]:
            diff = np.array(
                [
                    sum(int(fired(r, a, 500)) - int(fired(r, b, 500)) for r in s)
                    for s in ss
                ]
            )
            m = sizes > 0
            draws = diff[sample].sum(1)[m] / sizes[m]
            out[label][a + "-" + b] = {
                "difference": float(diff.sum() / den.sum()),
                "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
                "effective": len(draws),
                "higher": int((diff > 0).sum()),
                "lower": int((diff < 0).sum()),
            }
    return out


def summary(rows):
    verify(rows)
    good = [r for r in rows if not r["excluded"]]
    shifted = [r for r in good if r["mm"] > 0]
    out = {
        "excluded": len(rows) - len(good),
        "shifted": counts(shifted),
        "paired": paired(shifted),
    }
    for d in (0, 15, 30):
        out[str(d)] = counts([r for r in good if r["mm"] == d])
    out["time"] = {str(t): counts(shifted, t) for t in ENDPOINTS}
    out["tasks"] = {
        k: counts([r for r in shifted if r["test"] == test])
        for k, test in [("same", True), ("new", False)]
    }
    out["per_source"] = [
        counts([r for r in shifted if r["source"] == k]) for k in range(13)
    ]
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--coverage", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.raw:
        assert args.coverage
        trials = extract(args.raw, args.coverage)
    else:
        trials = json.loads(
            gzip.decompress((HERE / "touch_scores.json.gz").read_bytes())
        )
    report = summary(trials)
    if args.export:
        args.export.write_bytes(
            gzip.compress(
                json.dumps(trials, allow_nan=False, sort_keys=True).encode(), mtime=0
            )
        )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
