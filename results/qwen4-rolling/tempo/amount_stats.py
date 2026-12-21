"""Digit-by-query interaction, clustering every counterfactual by physical layout."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from amount_tasks import TREATMENTS, make
from pulse_stats import site
from report import get, q
from reveal_effect import collect
from reveal_stats import loadprobe

from extract import save


def check(p, physical=None):
    assert p
    split = "test" if p[0]["layout"] >= 39700 else "dev"
    tasks = {(r["layout"], r["pair"]): r for r in make(split)}
    rows = {}
    for r in p:
        i, k, m = r["layout"], r["pair"], r["mode"]
        assert (i, k, m) not in rows and m in TREATMENTS
        t = tasks[i, k]
        assert all(t[key] == r[key] for key in ("case", "goal", "family"))
        info = r["begin"]
        v = info["valid"]
        assert v == (info["reason"] == "yes") == (info["position"] is not None)
        sign = (
            {"flip": 1, "placebo": -1, "same": 0, "repeat": 0}[m]
            * t["audit"]["relevant"]
            * v
        )
        assert r["sign"] == sign and r["prefix_changes"] == abs(sign)
        assert r["retained"] == r["common"] and r["delta"] == t["audit"]["delta"]
        assert r["effort"] == "high" and r["budget"] == 240 and r["limit"] == 768
        assert (r["state"] is None) == (r["pred"] is None) == (r["at"] is None)
        rows[i, k, m] = r.copy()
    if physical is not None:
        assert len(physical) == len(rows)
        for f in physical:
            x = rows[f["layout"], f["pair"], f["mode"]]
            assert "physical" not in x
            assert f["choice"] == x["pred"] and f["signal"] == x["state"]
            assert f["changes"] == x["prefix_changes"] and f["condition"] == x["family"]
            assert f["other"] == tasks[f["layout"], f["pair"] ^ 4]["goal"]
            assert f["at"] == 80 and all(
                f[key] == x[key] for key in ("goal", "prompt", "retained")
            )
            assert not (f["ok"] and f["correct_other"])
            x["physical"] = f
    for (i, k, m), r in rows.items():
        same = rows[i, k, "same"]
        assert all(
            r[j] == same[j] for j in ("photos", "goal", "begin", "prompt", "common")
        )
        if physical is not None:
            assert all(
                r["physical"][j] == same["physical"][j]
                for j in ("init", "reset", "pre_pose", "pre_action", "original")
            )
        if m == "repeat" or not r["begin"]["valid"]:
            assert r["work_id"] == same["work_id"]
        if m in ("flip", "placebo") and not r["begin"]["valid"]:
            assert same["state"] == r["state"]
            if physical is not None:
                assert r["physical"]["actions"] == same["physical"]["actions"]
        twin = {"flip": "placebo", "placebo": "flip"}.get(m, m)
        for bit, alt in [(1, m), (4, twin), (5, twin)]:
            s = rows[i, k ^ bit, alt]
            assert all(r[j] == s[j] for j in ("sign", "work_id", "begin"))
            assert (r["goal"] == s["goal"]) == (bit == 5)
        assert r["photos"][0] == rows[i, 0, "same"]["photos"][0]
        assert len({rows[i, k, y]["work_id"] for y in TREATMENTS}) == (
            3 if r["begin"]["valid"] else 1
        )
    layouts = sorted({i for i, k, m in rows})
    assert len(rows) == 32 * len(layouts)
    return [tuple(rows[i, k, m] for m in TREATMENTS) for i in layouts for k in range(8)]


def diff(y, idx, mask, absolute=False):
    numerator = (np.asarray(y).reshape(-1, 8) * mask).sum(1)
    count = mask.sum(1)
    z = count[idx].sum(1)
    scale = 1 if absolute else 100
    boot = scale * numerator[idx].sum(1)[z > 0] / z[z > 0]
    return {
        "delta": round(float(scale * numerator.sum() / count.sum()), 5),
        "ci": np.quantile(boot, [0.025, 0.975]).round(5).tolist()
        if len(count) >= 4
        else None,
        "empty": int(np.sum(z == 0)),
    }


def evaluate(tuples, physical):
    n = len(tuples) // 8
    draw = np.random.default_rng(869021).integers(n, size=(10000, n))
    groups = {k: [x[i] for x in tuples] for i, k in enumerate(TREATMENTS)}

    def metrics(r):
        d = {
            "read": r["pred"] == r["goal"],
            "answer": r["pred"] is not None,
            "word": r["first"] == site(r["goal"]),
        }
        if physical:
            a = r["physical"]
            d.update(
                ok=bool(a["ok"]),
                opposite=bool(a["correct_other"]),
                held=a["ok"] and a["held"] == 50,
            )
        return d

    keylist = list(metrics(tuples[0][0]))
    series = {
        m: {k: np.array([int(metrics(r)[k]) for r in rows]) for k in keylist}
        for m, rows in groups.items()
    }
    good = np.array([int(r["begin"]["valid"]) for r in groups["same"]])
    out = {
        "n": 8 * n,
        "layouts": n,
        "usable": int(good.sum()),
        "generated": 2 * n,
        "generated_valid": int(good.sum()) // 4,
        "reasons": dict(
            Counter(r["begin"]["reason"] for r in groups["same"] if r["pair"] in (0, 2))
        ),
        "site_words": sum(
            bool(r["begin"]["mentions"]) for r in groups["same"] if r["pair"] in (0, 2)
        ),
        "retained": q(r["retained"] for r in groups["same"]),
        "edits_at": q(
            r["begin"]["position"] for r in groups["same"] if r["begin"]["valid"]
        ),
    }
    for tag, fn in [
        ("all", lambda r: True),
        ("usable_only", lambda r: r["begin"]["valid"]),
        ("fee", lambda r: r["family"] == "fee"),
        ("discount", lambda r: r["family"] == "discount"),
        ("bottle", lambda r: r["goal"] >= 3),
        ("bowl", lambda r: r["goal"] < 3),
        ("higher", lambda r: r["sign"] > 0),
        ("lower", lambda r: r["sign"] < 0),
    ]:
        a = np.array([int(fn(r)) for r in groups["flip"]])
        if not a.sum():
            continue
        z = {"n": int(a.sum()), "modes": {}}
        for m in groups:
            z["modes"][m] = {k: int((a * series[m][k]).sum()) for k in keylist}
        for u, v in [
            ("placebo", "flip"),
            ("same", "flip"),
            ("same", "placebo"),
            ("same", "repeat"),
        ]:
            s, t = series[u], series[v]
            w = {k: diff(s[k] - t[k], draw, a.reshape(n, 8)) for k in keylist}
            if physical:
                w["go"] = int((s["ok"] * t["opposite"] * a).sum())
                w["back"] = int((t["ok"] * s["opposite"] * a).sum())
                w["identical"] = sum(
                    int(i)
                    for i, x, y in zip(a, groups[u], groups[v], strict=True)
                    if x["physical"]["actions"] == y["physical"]["actions"]
                )
            z[u + "-" + v] = w
        out[tag] = z
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("probe", type=Path)
    p.add_argument("--physics", type=Path)
    p.add_argument("--live", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    rows = loadprobe(a.probe)
    check(rows)
    if a.save:
        save(a.save, rows)
    if a.folder:
        save(a.physics, collect(a.folder, a.source, a.live, a.probe, 80, TREATMENTS))
    data = check(rows, get(a.physics) if a.physics else None)
    print(
        json.dumps(
            evaluate(data, bool(a.physics)), sort_keys=True, indent=1, allow_nan=False
        )
    )
