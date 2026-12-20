"""Verify raw rollouts, export allowlisted anonymous records, and recompute the published numbers."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from revision_report import at, raw_check, read, targets

HERE = Path(__file__).resolve().parent
ARMS = ("clean", "mixed")
MODES = ("before", *ARMS, "clean_flip", "mixed_flip")
SEEDS = (20261220, 20261221, 20261222)


def same(a, b):
    np.testing.assert_array_equal(a, b)


def pack_teacher(root):
    records = []
    used = {}
    seen = {}
    for g in ["pilot", "midway", "axes"]:
        for i in range(19):
            for k in range(9):
                f = root / g / f"{i + 100:03d}/{k:03d}.json"
                x = read(f)
                assert (
                    x["k"] == k
                    and x["i"] == i + 100
                    and x["inject"] == (0 if g == "pilot" else 2)
                )
                assert x["when"] == ("4" if g == "axes" else "event") and x["lag"] == 0
                state = x["status"]
                assert state in ("success", "failed", "skip", "invalid")
                attempts = [q["pass"] for q in x.get("tries", [])]
                ok = state == "success"
                assert bool(attempts) == (state in ("failed", "success"))
                assert len(attempts) <= 3 and not any(attempts[:-1])
                assert ok == any(attempts) == f.with_suffix(".npz").exists()
                if attempts:
                    assert ok or len(attempts) == 3
                    assert x["take"] == (4 if g == "axes" else at(x["event"]))
                row = {
                    "group": g,
                    "i": i,
                    "k": k,
                    "status": state,
                    "attempts": attempts,
                    "take": x.get("take"),
                    "unchanged": x.get("demo", {}).get("pass"),
                }
                if g != "axes":
                    assert (row["unchanged"] is not None) == bool(attempts)
                records.append(row)
                if ok:
                    v = read(root / "verified" / f"{i + 100:03d}-{g}-{k:03d}.json")
                    assert v["accepted"] and all(v["result"].values())
                    assert v["group"] == g and v["i"] == i + 100 and v["k"] == k
                    key = (i, k, g == "axes")
                    if key in used:
                        assert g == "midway" and used[key]["group"] == "pilot"
                        with (
                            np.load(f.with_suffix(".npz")) as new,
                            np.load(seen[key]) as old,
                        ):
                            assert int(new["take"]) == int(old["take"])
                            np.testing.assert_allclose(
                                new["actions"], old["actions"], rtol=0, atol=1e-8
                            )
                    used[key] = row
                    seen[key] = f.with_suffix(".npz")
    for r in records:
        r["used"] = used.get((r["i"], r["k"], r["group"] == "axes")) is r
    packets = sorted((root / "packets").glob("*.json"))
    names = {f"{r['i'] + 100:03d}-{r['group']}-{r['k']:03d}" for r in used.values()}
    names.update(f"{100 + i:03d}-nominal-000" for i in range(19))
    assert names == {p.stem for p in packets}
    clean = []
    for f in packets:
        x = read(f)
        assert 100 <= x["i"] < 119
        if x["group"] == "nominal":
            if x["accepted"]:
                clean.append(x["i"] - 100)
        else:
            assert x == read(root / "verified" / f.name)
    logs = []
    for j, seed in enumerate(SEEDS, 1):
        for arm in ARMS:
            data = read(root / f"update{j}" / (arm + ".json"))
            assert data["mode"] == arm and data["seed"] == seed
            assert data["nominal"] == len(clean) and data["synthetic"] == len(used)
            assert (
                data["visits"] == 6 * (len(clean) + len(used))
                and data["params"] == 9490951
            )
            assert data["steps"] == 600 and data["batch"] == 64
            logs.append(
                {
                    k: data[k]
                    for k in [
                        "mode",
                        "seed",
                        "params",
                        "steps",
                        "batch",
                        "nominal",
                        "synthetic",
                        "visits",
                        "images_in_context",
                        "before",
                        "after",
                    ]
                }
            )
    return {"generation": records, "nominal": clean, "fit": logs}


def compact(x):
    return [bool(x[k]) for k in ("first", "second", "seen", "lift")]


def pack_main(root, prior, items):
    records = []
    for i, item in enumerate(items):
        stem = prior / f"{item['i']:03d}"
        with np.load(stem / "initial.npz", allow_pickle=False) as z:
            start = {k: z[k] for k in ("first", "pose", "h", "hash")}
            assert str(z["tag"]) == "w8"
        for k in range(9):
            path = stem / f"{k:02d}"
            info = read(path / "keep.json")
            row = {
                "i": i,
                "k": k,
                "target": item["target"].removesuffix("_1"),
                "blocked": info["blocked"],
            }
            assert row["target"] in (
                "butter",
                "cream_cheese",
                "alphabet_soup",
                "ketchup",
                "tomato_sauce",
            )
            records.append(row)
            if row["blocked"]:
                continue
            base, _, trigger = raw_check(path / "keep.npz", info, start)
            t = at(trigger)
            row.update(keep=compact(targets(info)), ms=trigger)
            if t is None:
                continue
            raw = raw_check(path / "fresh.npz", read(path / "fresh.json"), start, base)
            row["before"] = compact(raw)
            with np.load(path / "fresh.npz", allow_pickle=False) as f:
                extra = f["extra"]
            for arm in ARMS:
                row[arm] = []
                for j in range(1, 4):
                    rel = Path(arm) / stem.name / path.name / "fresh.json"
                    assert read(root / f"val{j}" / rel)["verified"]
                    src = root / f"test{j}" / rel
                    result = raw_check(src.with_suffix(".npz"), read(src), start, base)
                    assert result["t"] == t and result["lag"] == 0
                    with np.load(src.with_suffix(".npz"), allow_pickle=False) as f:
                        same(f["extra"], extra)
                    row[arm].append(compact(result))
    for j in range(1, 4):
        n = sum("before" in x for x in records) * len(ARMS)
        assert len(list((root / f"test{j}").glob("*/*/*/fresh.json"))) == n
        assert len(list((root / f"val{j}").glob("*/*/*/fresh.json"))) == n
    return records


def pack_pairs(root, prior, items):
    group = read(root / "matched.json")
    assert [(x["source"], x["axis"]) for x in group] == [
        (i, k) for i in range(13) for k in range(2)
    ]
    count = 0
    for r in group:
        assert set(r) == {"source", "axis", "status"} and all(
            s in {"ok", "blocked", "touch"} for s in r["status"]
        )
        i = r["source"]
        d = r["axis"]
        if r["status"] != ["ok", "ok"]:
            continue
        with np.load(
            prior / f"{items[i]['i']:03d}" / "initial.npz", allow_pickle=False
        ) as z:
            first = z["first"]
        k0 = 2 * d
        start = []
        for k in (k0, k0 + 1):
            arms = {}
            for arm in MODES:
                rel = Path(f"{i:02d}") / str(k) / (arm + ".json")
                res = read(root / "pair" / rel)
                assert read(root / "pair-audit" / rel) == {
                    "verified": True,
                    "score": res,
                }
                count += 1
                with np.load(
                    root / "pair" / rel.with_suffix(".npz"), allow_pickle=False
                ) as z:
                    cmd = z["actions"]
                    plans = z["plans"]
                    assert z["h"].shape == (6, 9, 2048) and np.isfinite(z["h"]).all()
                    assert np.isfinite(cmd).all() and np.abs(cmd).max() <= 1
                    same(
                        cmd,
                        np.vstack([first[:3], plans[0, :7], plans[1:].reshape(-1, 7)]),
                    )
                    arms[arm] = {
                        "pose": z["poses"][:4],
                        "h": z["h"][0],
                        "hash": str(z["hashes"][0]),
                        "start": cmd[:10],
                        "state": z["states"][:4],
                        "plan": plans[0],
                    }
                    r.setdefault(arm, []).append(
                        {
                            "result": compact(res),
                            "summed": round(float(cmd[3:10, d].astype(float).sum()), 9),
                        }
                    )
            start.append(arms)
        assert start[0]["before"]["hash"] != start[1]["before"]["hash"]
        assert not np.array_equal(start[0]["before"]["h"], start[1]["before"]["h"])
        for side, arms in enumerate(start):
            for arm, q in arms.items():
                same(start[0]["before"]["pose"], q["pose"])
                same(arms["before"]["state"], q["state"])
                assert q["hash"] == arms["before"]["hash"]
                alt = start[1 - side] if arm.endswith("_flip") else arms
                same(q["h"], alt["before"]["h"])
                same(q["start"], alt[arm.split("_")[0]]["start"])
                same(q["plan"], alt[arm.split("_")[0]]["plan"])
    assert len(list((root / "pair-audit").rglob("*.json"))) == count
    return group


def extract(root, prior, manifest):
    items = read(manifest)
    assert {r["i"] for r in items if r["division"] == "train"} == set(range(100, 119))
    check = [r for r in items if r["division"] != "train"]
    assert len(check) == 13 and len({x["id"] for x in items}) == len(items)
    assert [r["i"] for r in check] == [
        10,
        11,
        14,
        15,
        19,
        20,
        22,
        23,
        24,
        27,
        30,
        31,
        32,
    ]
    return dict(
        **pack_teacher(root),
        primary=pack_main(root, prior, check),
        paired=pack_pairs(root, prior, check),
    )


def passed(v):
    return int(v[0] and v[1])


def count(vals):
    return {
        "n": len(vals),
        "finish": sum(map(passed, vals)),
        "lift": sum(int(z[3]) for z in vals),
    }


def diff(a, b):
    assert len(a) == len(b)
    return {
        "gain": sum(int(y > x) for x, y in zip(a, b, strict=True)),
        "loss": sum(int(x > y) for x, y in zip(a, b, strict=True)),
    }


def cluster(ids, change):
    data = np.array(
        [
            (sum(y for i, y in zip(ids, change, strict=True) if i == k), ids.count(k))
            for k in sorted(set(ids))
        ],
        float,
    )
    rng = np.random.default_rng(20261220)
    m = len(data)
    sums = data[rng.integers(m, size=(50000, m))].sum(1)
    return {
        "sources": m,
        "mean": round(float(np.mean(change)), 5),
        "interval": np.round(
            np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975]), 5
        ).tolist(),
    }


def summary(pack):
    out = {}
    for g in ["pilot", "midway", "axes"]:
        v = [r for r in pack["generation"] if r["group"] == g and r["k"] != 8]
        work = [r for r in v if r["attempts"]]
        first = [x["attempts"][0] for x in work]
        s = {
            "states": Counter(x["status"] for x in v),
            "sources": len({x["i"] for x in work}),
            "tries": sum(len(x["attempts"]) for x in work),
            "first": sum(first),
            "retained": sum(int(x["used"]) for x in v),
        }
        if g != "axes":
            old = [r["unchanged"] for r in work]
            s.update(
                demo=sum(old),
                first_diff=diff(old, first),
                best_diff=diff(old, [any(x["attempts"]) for x in work]),
            )
        out[g] = s
    out["used"] = {
        "clean": len(pack["nominal"]),
        "corrections": Counter(x["group"] for x in pack["generation"] if x["used"]),
        "shifted": sum(x["used"] and x["k"] != 8 for x in pack["generation"]),
    }
    for shifted in (True, False):
        trials = [
            r for r in pack["primary"] if (r["k"] != 8) == shifted and not r["blocked"]
        ]
        a = [r for r in trials if "before" in r]
        u = [r for r in trials if "before" not in r]
        s = {
            "n": len(trials),
            "prefixes": len(a),
            "sources": sorted({r["i"] for r in a}),
            "unchanged": count([r["keep"] for r in u]),
            "before": count([r["before"] for r in a]),
        }
        for arm in ARMS:
            s[arm] = [count([x[arm][j] for x in a]) for j in range(3)]
            s[arm + "_all3"] = sum(all(map(passed, x[arm])) for x in a)
        s["paired"] = [
            diff([passed(x["clean"][j]) for x in a], [passed(x["mixed"][j]) for x in a])
            for j in range(3)
        ]
        s["increment"] = cluster(
            [x["i"] for x in a],
            [
                (sum(map(passed, x["mixed"])) - sum(map(passed, x["clean"]))) / 3
                for x in a
            ],
        )
        for arm in ARMS:
            s[arm + "_vs_before"] = cluster(
                [x["i"] for x in a],
                [sum(map(passed, x[arm])) / 3 - passed(x["before"]) for x in a],
            )
        if shifted:
            s["origins"] = []
            for i in s["sources"]:
                v = [x for x in a if x["i"] == i]
                s["origins"].append(
                    [
                        i,
                        v[0]["target"],
                        len(v),
                        sum(passed(x["before"]) for x in v),
                        *[
                            [sum(passed(x[name][j]) for x in v) for j in range(3)]
                            for name in ARMS
                        ],
                    ]
                )
            e = next(x for x in a if x["i"] == 11 and x["k"] == 7)
            s["example"] = {k: list(map(passed, e[k])) for k in ARMS}
        out["moved" if shifted else "still"] = s
    pairs = [x for x in pack["paired"] if "before" in x]
    s = {"n": len(pairs), "sources": len({r["source"] for r in pairs})}
    for arm in MODES:
        v = [x[arm] for x in pairs]
        y = [q["result"] for r in v for q in r]
        delta = [r[1]["summed"] - r[0]["summed"] for r in v]
        s[arm] = dict(
            **count(y),
            both=sum(passed(a["result"]) * passed(b["result"]) for a, b in v),
            positive=sum(d > 0 for d in delta),
            ties=delta.count(0),
            median=round(float(np.median(delta)), 6),
        )
        if arm in ARMS:
            bad = [passed(q["result"]) for x in pairs for q in x[arm + "_flip"]]
            good = [passed(r) for r in y]
            s[arm].update(
                **diff(bad, good),
                estimate=cluster(
                    [x["source"] for x in pairs for _ in range(2)],
                    [a - b for a, b in zip(good, bad, strict=True)],
                ),
            )
    out["swaps"] = s
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument(
        "--extract", nargs=3, type=Path, metavar=("ROOT", "PRIOR_CHECK", "PAIRS_JSON")
    )
    p.add_argument("--data", type=Path, default=HERE / "recover_scores.json.gz")
    a = p.parse_args()
    if a.extract:
        z = extract(*a.extract)
        a.data.write_bytes(
            gzip.compress(
                json.dumps(
                    z, sort_keys=True, allow_nan=False, separators=(",", ":")
                ).encode(),
                mtime=0,
            )
        )
    print(
        json.dumps(
            summary(json.loads(gzip.decompress(a.data.read_bytes()))),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
