"""Aggregate additional streaming checks. No generated text is part of these files."""

import argparse
import json
from pathlib import Path

import numpy as np
from pulse_stats import indexed, primary, verify
from report import get, q


def probe(folder):
    result = {}
    for name in ("spOrd1", "spVerify4"):
        data = get(folder / (name + ".json"))
        result[name] = {
            "turns": len(data),
            "tokens": sum(r["n"] for r in data),
            "greedy_matches": sum(r["same_max"] for r in data),
            "start_matches": sum(r["same_first"] for r in data),
            "ack_ms": q(r["sent_ack_ms"] for r in data),
            "tail": q(r["extra"] for r in data),
            "worst": q((r["extra"] for r in data), 1.0),
        }
    for name in ("anchorX", "anchorD"):
        data = get(folder / (name + ".json"))
        result[name] = dict(
            n=len(data),
            **{
                k: sum(r[k] for r in data)
                for k in ("repeat", "cold_match", "join_match", "agree")
            },
            **{
                k: q(r[k] for r in data)
                for k in ("join_tv", "cold_tv", "between_tv", "cold_cos", "join_cos")
            },
        )
    joined = get(folder / "spJoin1.json")
    assert len(joined) == 48 and all(not r["ended"] for r in joined)
    for label, t in (
        ("joined", joined),
        ("text", [r for r in joined if not r["media0"] and not r["media1"]]),
        ("two_images", [r for r in joined if r["media0"] and r["media1"]]),
    ):
        result[label] = {
            "n": len(t),
            "top": sum(r["same_token"] for r in t),
            "tv": q(r["tv"] for r in t),
            "repeat": sum(r.get("repeat") == 1 for r in t),
            "n_repeat": sum("repeat" in r for r in t),
        }
    return result


def hold(folder, live):
    result = {}
    for path, rows in get(folder / "pulse-hold.gz").items():
        name = "mtp" if path.startswith("pulseX") else path.split("/")[1]
        d = indexed(live[name])
        valid = {(r["case"], r["pair"]) for r in live[name] if r["ok"]}
        assert len(valid) == len(rows) and valid == {
            (r["case"], r["pair"]) for r in rows
        }
        stats = {
            "n": len(rows),
            "still": 0,
            "retouch": 0,
            "changed": 0,
            "predicate": 0,
            "sector": {},
        }
        for x in rows:
            r = d[30800 + x["case"]][x["pair"]]
            assert all(x[k] == r[k] for k in ("case", "pair", "goal", "steps"))
            m = np.asarray(x["marks"])
            assert m.shape == (50, 5) and m[:, 0].sum() == r["held"]
            valid = m[:, 1].all()
            hit = m[:, 2].any()
            stats["predicate"] += int(valid)
            ok = r["held"] == 50
            stats["still"] += int(ok)
            stats["retouch"] += int(not ok and valid and hit)
            stats["changed"] += int(not ok and not valid)
            if not ok:
                z = stats["sector"].setdefault(
                    x["goal"],
                    {"n": 0, "touch": 0, "released": 0, "still_on": 0, "peak": 0.0},
                )
                z["n"] += 1
                z["touch"] += int(hit)
                z["released"] += int(not hit)
                z["still_on"] += int(valid)
                z["peak"] = max(z["peak"], float(m[:, 3].max()))
        result[name] = stats
    return result


def timecheck(rows, live):
    def by(x):
        return x["source"], x["layout"], x["pair"], x["kind"]

    allrows = {by(x): x for x in rows}
    assert len(allrows) == len(rows)
    results = {}
    counter = 0
    for method, other in (("stream", "mtp"), ("mtp", "stream")):
        r1 = indexed(live[method])
        r2 = indexed(live[other])
        groups = {}
        for k, r in r1.items():
            for j, x in r.items():
                y = r2[k][j]
                methods = {"identical": None}
                if "choice" in x:
                    if "choice" in y:
                        methods["borrow"] = y["choice_at"]
                    methods["immediate"] = 40
                for key, at in methods.items():
                    rec = allrows[method, k, j, key]
                    assert rec["delivered"] == at and rec["normal"] == x.get(
                        "choice_at"
                    )
                    assert rec["live"] == x["ok"] and rec["choice"] == x.get("choice")
                    assert rec["other"] == y.get("choice_at")
                    assert rec["unchanged"] >= 40
                    if key == "identical":
                        assert (
                            rec["actions"] == x["actions"]
                            and rec["steps"] == x["steps"]
                        )
                    groups.setdefault(key, []).append(
                        (allrows[method, k, j, "identical"], rec)
                    )
                    counter += 1
        for label, pairs in groups.items():

            def ok(d):
                return bool(d["success"] and d["steps"] < 240)

            def paid(d):
                return d["steps"] / 20 if ok(d) else 12.0

            def at(d):
                return d["delivered"] if d["delivered"] is not None else d["normal"]

            a = [x for x, y in pairs]
            b = [y for x, y in pairs]
            swap = [[int(ok(y)) - int(ok(x)), paid(y) - paid(x)] for x, y in pairs]
            g = np.asarray(swap)
            # Micro average among eligible trials. Keep full start clusters, including
            # those with no eligible trial in a particular comparison.
            sum_by = np.zeros((24, 3))
            for (x, _), v in zip(pairs, g, strict=True):
                sum_by[x["case"]] += np.r_[v, 1]
            sample = np.random.default_rng(60135).integers(24, size=(10000, 24))
            parts = sum_by[sample].sum(1)
            draw = parts[parts[:, 2] > 0]
            ci = np.quantile(draw[:, :2] / draw[:, 2:], [0.025, 0.975], axis=0)
            results[method + "_" + label] = {
                "eligible": len(a),
                "observed": sum(x["live"] for x in a),
                "before": sum(map(ok, a)),
                "after": sum(map(ok, b)),
                "before_durable": sum(ok(x) and x["held"] == 50 for x in a),
                "after_durable": sum(ok(x) and x["held"] == 50 for x in b),
                "earlier": sum(
                    at(y) is not None and at(y) < x["normal"] for x, y in pairs
                ),
                "source_tick": q(x["normal"] for x in a),
                "new_tick": q(at(y) for y in b),
                "restored": sum(len(x["restored"]) for x in b),
                "won": int((g[:, 0] > 0).sum()),
                "lost": int((g[:, 0] < 0).sum()),
                "pp": round(100 * float(g[:, 0].mean()), 4),
                "interval_pp": np.round(100 * ci[:, 0], 4).tolist(),
                "before_cost": round(float(np.mean([paid(x) for x in a])), 5),
                "after_cost": round(float(np.mean([paid(x) for x in b])), 5),
                "sec": round(float(g[:, 1].mean()), 5),
                "interval_s": np.round(ci[:, 1], 5).tolist(),
                "changed": sum(y["first"] is not None for y in b),
            }
    assert counter == len(rows)
    # Paired factorial contrast only for trials where both schedules exist.
    # First subscript selects the saved decision and its physical history.
    # Second subscript selects the time the hand receives that decision.
    factor = np.zeros((24, 4))
    for (method, layout, k, condition), r in allrows.items():
        if method != "stream" or condition != "borrow":
            continue

        def cell(name, variant, layout=layout, k=k):
            z = allrows[name, layout, k, variant]
            return int(z["success"] and z["steps"] < 240)

        a = cell("stream", "identical")
        b = cell("stream", "borrow")
        c = cell("mtp", "borrow")
        d = cell("mtp", "identical")
        factor[r["case"]] += [
            1,
            (b - a + d - c) / 2,
            (c - a + d - b) / 2,
            (d - c) - (b - a),
        ]
    draw = np.random.default_rng(450017).integers(24, size=(10000, 24))
    count = factor.sum(0)
    sample = factor[draw].sum(1)
    sample = sample[sample[:, 0] > 0]
    ci = np.quantile(100 * sample[:, 1:] / sample[:, :1], [0.025, 0.975], axis=0)
    results["crossed"] = {
        "eligible": int(count[0]),
        **{
            key: {
                "pp": round(float(100 * count[i + 1] / count[0]), 4),
                "ci": np.round(ci[:, i], 4).tolist(),
            }
            for i, key in enumerate(("schedule", "other_changes", "interaction"))
        },
    }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent)
    p.add_argument("--clock", action="store_true")
    a = p.parse_args()
    live = {}
    for key in ("pulse-A", "pulse-X", "pulse-Pi"):
        data = get(a.folder / (key + ".gz"))
        for k, g in data["runs"].items():
            verify(g, 10)
            live[k] = primary(g)
    results = {"probe": probe(a.folder), "hold": hold(a.folder, live)}
    if a.clock:
        results["time"] = timecheck(get(a.folder / "pulse-time.gz"), live)
    print(json.dumps(results, allow_nan=False, indent=1, sort_keys=True))
