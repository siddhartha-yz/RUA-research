"""Verify the actual predicted suffixes before releasing only anonymous derived measurements."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 60
H = 10
BRANCHES = ("keep", "fresh", "state", "yoked", "late2")


def read(p):
    return json.loads(p.read_bytes())


def at(ms):
    return None if ms is None else (ms + 99) // 100


def detected(plan, bits):
    # Independent of the online counter in revision_run.py.
    first_closed = np.flatnonzero(plan[:, 6] > 0)
    cut = int(first_closed[0]) if len(first_closed) else H
    observed = bits[: min(9, cut)].ravel() != 0
    if len(observed) < 10:
        return cut, None
    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(observed, 10).all(1))
    return cut, 2 * int(hits[0] + 10) if len(hits) else None


def targets(r):
    score = r["score"]
    return {k: bool(score[k]) for k in ("first", "second", "seen", "lift")}


def raw_check(dst, info, start, baseline=None):
    with np.load(dst, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    actions = data["actions"]
    stamps = data["stamps"]
    plans = data["plans"]
    bits = data["switches"]
    t = info["extra"]
    lag = info["lag"]
    expected = np.arange(0, 60, 10).tolist()
    if t is not None:
        expected.insert(1, t)
    assert actions.shape == (60, 7) and data["poses"].shape == (61, 9)
    assert bits.shape == (60, 50) and np.isin(bits, [0, 1, 2, 3]).all()
    assert data["states"].shape[0] == 61 and data["hashes"].shape == (61,)
    assert (
        plans.shape == (len(expected), 10, 7)
        and np.isfinite(plans).all()
        and np.max(np.abs(plans)) <= 1.0
    )
    assert expected == stamps.tolist() and expected[1:] == [
        x["t"] for x in info["calls"]
    ]
    np.testing.assert_array_equal(start["first"], plans[0])
    np.testing.assert_array_equal(data["poses"][0], start["pose"])
    for idx, u in enumerate(actions):
        base_tick = (idx // H) * H
        if t is not None and t + lag <= idx < H:
            base_tick = t
        np.testing.assert_array_equal(
            u, plans[expected.index(base_tick), idx - base_tick]
        )
    close, trigger = detected(plans[0], bits)
    assert info["event"] == trigger
    if t is None:
        assert not lag and baseline is None
        return data, close, trigger
    assert baseline is not None
    z = t + lag
    for k in ("poses", "states", "hashes"):
        np.testing.assert_array_equal(data[k][: z + 1], baseline[k][: z + 1])
    for k in ("switches", "actions"):
        np.testing.assert_array_equal(data[k][:z], baseline[k][:z])
    mode = dst.stem
    if mode != "yoked":
        assert t == at(trigger)
    extra = data["extra"]
    assert extra.shape == (9, 2048) and np.isfinite(extra).all()
    call = info["calls"][0]
    assert call["t"] == t and call["vision"] == (mode != "state")
    if mode == "state":
        np.testing.assert_array_equal(start["h"], extra)
    diff = actions[z:H].astype(float) - baseline["actions"][z:H]
    grip = (actions[z:H, 6] > 0) != (baseline["actions"][z:H, 6] > 0)
    hand = (data["poses"][H, :3] - baseline["poses"][H, :3]) * 1000.0
    return {
        "t": t,
        "lag": lag,
        "changed": int(np.any(diff != 0, axis=1).sum()),
        "grip": int(grip.sum()),
        "xyz": round(float(np.linalg.norm(diff[:, :3], axis=1).mean()), 7),
        "mm": round(float(np.linalg.norm(hand)), 5),
        "tail": int(np.any(actions[H:] != baseline["actions"][H:], axis=1).sum()),
        "new_picture": bool(data["hashes"][t] != start["hash"]),
        "new_features": not np.array_equal(extra, start["h"]),
        "read_ms": round(float(call["observe"]), 4),
        "act_ms": round(float(call["act"]), 4),
        **targets(info),
    }


def rotation(rows):
    paired = {}
    for trial in range(9):
        group = sorted(
            (r["source"], at(r["trigger"]))
            for r in rows
            if r["trial"] == trial and not r["blocked"]
        )
        assert len(group) >= 2
        for (j, _), (other, t) in zip(group, group[1:] + group[:1], strict=True):
            assert other != j
            paired[j, trial] = t
    return paired


def development(p):
    out = {}
    for tag in ["s8", "w8"]:
        cases = []
        for stem in sorted((p / tag).glob("[0-9][0-9][0-9]")):
            r = read(stem / "08/keep.json")
            if r["blocked"]:
                cases.append(None)
                continue
            with np.load(stem / "initial.npz", allow_pickle=False) as start:
                assert str(start["tag"]) == tag
                raw_check(stem / "08/keep.npz", r, start)
            cases.append({**targets(r), "trigger": r["event"]})
        assert len(cases) == 19
        out[tag] = cases
    return out


def select(dev):
    assert set(dev) == {"s8", "w8"}
    return max(
        dev,
        key=lambda k: (
            sum(x["first"] and x["second"] for x in dev[k] if x),
            sum(x["lift"] for x in dev[k] if x),
            k == "s8",
        ),
    )


def extract(root):
    dev = development(root / "dev")
    tag = select(dev)
    stems = sorted((root / "check").glob("[0-9][0-9][0-9]"))
    assert len(stems) == 13
    rows = []
    for j, stem in enumerate(stems):
        with np.load(stem / "initial.npz", allow_pickle=False) as start:
            assert str(start["tag"]) == tag
            for k in range(9):
                p = stem / f"{k:02d}"
                r = read(p / "keep.json")
                item = {
                    "source": j,
                    "trial": k,
                    "blocked": r["blocked"],
                    "origin_blocked": r["origin_blocked"],
                    "start_touch": r["start_touch"],
                }
                rows.append(item)
                if r["blocked"]:
                    assert not (p / "keep.npz").exists()
                    continue
                _, close, alarm = raw_check(p / "keep.npz", r, start)
                item.update(close=close, trigger=alarm, keep=targets(r))
    slots = rotation(rows)
    for item in rows:
        if item["blocked"]:
            continue
        j, k = item["source"], item["trial"]
        stem = stems[j]
        p = stem / f"{k:02d}"
        actual = at(item["trigger"])
        other = slots[j, k]
        item["assigned"] = other
        with np.load(stem / "initial.npz", allow_pickle=False) as start:
            base = raw_check(p / "keep.npz", read(p / "keep.json"), start)[0]
            for name in BRANCHES[1:]:
                t = other if name == "yoked" else actual
                lag = 2 if name == "late2" else 0
                if t is None or t + lag >= H:
                    continue
                if name == "yoked" and t == actual:
                    continue
                r = read(p / (name + ".json"))
                assert not r["blocked"] and r["extra"] == t and r["lag"] == lag
                item[name] = raw_check(p / (name + ".npz"), r, start, base)
                if name == "late2":
                    with (
                        np.load(p / "fresh.npz", allow_pickle=False) as f,
                        np.load(p / "late2.npz", allow_pickle=False) as delayed,
                    ):
                        np.testing.assert_array_equal(f["extra"], delayed["extra"])
                        np.testing.assert_array_equal(
                            f["plans"][1], delayed["plans"][1]
                        )
    for j, stem in enumerate(stems):
        for file in sorted(stem.glob("??/*.npz")):
            outcome = read(
                root
                / "check-audit"
                / stem.name
                / file.parent.name
                / file.with_suffix(".json").name
            )
            assert outcome["verified"]
            r = rows[9 * j + int(file.parent.name)]
            end = read(
                root
                / "endpoints"
                / stem.name
                / file.parent.name
                / file.with_suffix(".json").name
            )
            assert file.stem in BRANCHES and not r["blocked"]
            r[file.stem].update(end)
            if file.name == "keep.npz" and r["trigger"] is not None:
                r["contact"] = {
                    k: outcome[k]
                    for k in ("any_target", "all_target", "support", "other")
                }
    return {"dev": dev, "tag": tag, "rows": rows}


def pick(r, k):
    if k == "yoked" and r["assigned"] == at(r["trigger"]):
        k = "fresh"
    return r.get(k, r["keep"])


def objective(r, k, which):
    s = pick(r, k)
    return int(s["first"] and s["second"] if which == "success" else s[which])


def validate(d):
    assert d["tag"] == select(d["dev"])
    outcome = {"first", "second", "seen", "lift"}
    for group in d["dev"].values():
        assert len(group) == 19
        for q in group:
            if q is not None:
                assert set(q) == outcome | {"trigger"} and all(
                    type(q[x]) is bool for x in outcome
                )
    outcome.update({"snapshot", "last_three", "finger"})
    numeric = {"drift", "target_count"}
    rows = d["rows"]
    assert len(rows) == 117 and {(r["source"], r["trial"]) for r in rows} == {
        (i, j) for i in range(13) for j in range(9)
    }
    shifted = rotation(rows)
    for r in rows:
        keys = {"source", "trial", "origin_blocked", "blocked", "start_touch"}
        assert all(
            type(r[k]) is bool for k in ("origin_blocked", "blocked", "start_touch")
        )
        if r["blocked"]:
            assert set(r) == keys
            continue
        keys.update({"trigger", "assigned", "keep", "close"})
        assert not r["start_touch"] and not r["origin_blocked"]
        assert set(r["keep"]) == outcome | numeric and all(
            type(r["keep"][k]) is bool for k in outcome
        )
        for arm in BRANCHES:
            if arm not in r:
                continue
            end = r[arm]
            assert end["target_count"] in range(6) and 0 <= end["drift"] < 10000
            if end["second"]:
                assert (
                    end["target_count"] >= 4
                    and end["drift"] <= 10
                    and not end["finger"]
                )
            if end["last_three"]:
                assert (
                    end["snapshot"] and not end["finger"] and end["target_count"] >= 3
                )
        t = at(r["trigger"])
        assert 0 <= r["close"] <= H
        if t is not None:
            assert 1 <= t <= min(r["close"], 9) and r["trigger"] in range(20, 901, 2)
            keys.add("contact")
            c = r["contact"]
            assert set(c) == {"any_target", "all_target", "support", "other"}
            assert all(type(x) is bool for x in c.values()) and any(c.values())
            assert not c["all_target"] or c["any_target"]
        other = shifted[r["source"], r["trial"]]
        assert r["assigned"] == other
        for name in BRANCHES[1:]:
            v = other if name == "yoked" else t
            lag = 2 if name == "late2" else 0
            if v is None or v + lag >= H or (name == "yoked" and v == t):
                continue
            keys.add(name)
            m = r[name]
            assert set(m) == outcome | numeric | {
                "t",
                "lag",
                "mm",
                "xyz",
                "changed",
                "grip",
                "tail",
                "read_ms",
                "act_ms",
                "new_features",
                "new_picture",
            }
            assert all(
                type(m[k]) is bool for k in outcome | {"new_features", "new_picture"}
            )
            assert (
                m["t"] == v
                and m["lag"] == lag
                and 0 <= m["grip"] <= m["changed"] <= H - v - lag
            )
            assert 0 <= m["mm"] <= 1e4 and 0 <= m["xyz"] <= 3.5 and 0 <= m["tail"] <= 50
            assert 0 <= m["read_ms"] < 1e6 and 0 < m["act_ms"] < 1e6
            if name == "state":
                assert not m["new_features"]
        assert set(r) == keys
    for trial in range(9):
        sub = [r for r in rows if r["trial"] == trial and not r["blocked"]]
        assert Counter(at(r["trigger"]) for r in sub) == Counter(
            r["assigned"] for r in sub
        )


def quantiles(x):
    if not len(x):
        return []
    return np.quantile(x, [0, 0.5, 0.95, 1]).round(5).tolist()


def paired(rows, k, base, which, rep):
    d = np.array([objective(r, k, which) - objective(r, base, which) for r in rows])
    src = [r["source"] for r in rows]
    sizes = np.bincount(src, minlength=13)
    totals = np.bincount(src, weights=d, minlength=13)
    den = sizes[rep].sum(1)
    valid = den > 0
    boot = totals[rep].sum(1)[valid] / den[valid]
    return {
        "n": len(rows),
        "lost": int((d < 0).sum()),
        "saved": int((d > 0).sum()),
        "delta": round(float(d.mean()), 6),
        "down_sources": int((totals < 0).sum()),
        "up_sources": int((totals > 0).sum()),
        "ci": np.quantile(boot, [0.025, 0.975]).round(6).tolist(),
    }


def counts(rows):
    return {
        k: {
            which: sum(objective(r, k, which) for r in rows)
            for which in (
                "first",
                "seen",
                "lift",
                "success",
                "last_three",
                "snapshot",
                "finger",
            )
        }
        for k in BRANCHES
    }


def examples(rows):
    pool = [r for r in rows if r["trial"] != 8 and "fresh" in r]

    def match(item, metric):
        return objective(item, "fresh", metric) - objective(item, "keep", metric)

    chosen = []
    for sign in [1, -1]:
        group = [r for r in pool if match(r, "success") == sign]
        if not group:
            group = [
                r for r in pool if not match(r, "success") and match(r, "lift") == sign
            ]
        if not group:
            group = [
                r
                for r in pool
                if not match(r, "success") and not match(r, "lift") and r not in chosen
            ]
        if group:
            group.sort(key=lambda r: (r["fresh"]["mm"], r["source"], r["trial"]))
            chosen.append(group[(len(group) - 1) // 2])
    assert len(chosen) == 2
    return chosen


def choices(rows, replacement="fresh", which="success"):
    """Paired outcomes. Only two fixed continuations, no deployable selector."""
    both = np.zeros((2, 2), dtype=int)
    for r in rows:
        both[objective(r, "keep", which), objective(r, replacement, which)] += 1
    return {
        "neither": int(both[0, 0]),
        "keep_only": int(both[1, 0]),
        "new_only": int(both[0, 1]),
        "both": int(both[1, 1]),
        "either": int(len(rows) - both[0, 0]),
    }


def report(sub, rep):
    rows = [r for r in sub if not r["blocked"]]
    hits = [r for r in rows if "fresh" in r]
    ans = {
        "n": len(rows),
        "excluded": len(sub) - len(rows),
        "triggered": len(hits),
        "trigger_sources": len({r["source"] for r in hits}),
        "all": counts(rows),
        "on_trigger": counts(hits),
        "no_trigger": counts([r for r in rows if "fresh" not in r]),
        "paired_choices": {
            arm: {
                metric: choices(hits, arm, metric)
                for metric in ("success", "lift", "snapshot")
            }
            for arm in ("fresh", "late2")
        },
        "untreated_alerts": {
            "would_fail": sum(1 - objective(r, "keep", "success") for r in hits),
            "would_pass": sum(objective(r, "keep", "success") for r in hits),
        },
    }
    ans["timing"] = {
        "left": quantiles([10 - at(r["trigger"]) for r in hits]),
        "trigger": quantiles([r["trigger"] for r in hits]),
        "delay_to_boundary": quantiles(
            [at(r["trigger"]) * 100 - r["trigger"] for r in hits]
        ),
        "same_schedule": sum(
            at(r["trigger"]) == r["assigned"] and r["assigned"] is not None
            for r in rows
        ),
    }
    ans["contact"] = {
        key: sum(r["contact"][key] for r in hits)
        for key in ("any_target", "all_target", "support", "other")
    }
    ans["by_contact"] = {
        label: counts([r for r in hits if r["contact"]["any_target"] == flag])
        for flag, label in ((True, "target"), (False, "other"))
    }
    ans["changes"] = {}
    for name in BRANCHES[1:]:
        updates = [pick(r, name) for r in rows if "t" in pick(r, name)]
        if not updates:
            continue
        times = [u["read_ms"] + u["act_ms"] for u in updates]
        ans["changes"][name] = {
            "rewrites": len(updates),
            "n_steps": sum(10 - u["t"] - u["lag"] for u in updates),
            "affected": sum(u["changed"] > 0 for u in updates),
            "steps_changed": sum(u["changed"] for u in updates),
            "grip_changed": sum(u["grip"] > 0 for u in updates),
            "tail_changed": sum(u["tail"] > 0 for u in updates),
            "new_picture": sum(u["new_picture"] for u in updates),
            "new_features": sum(u["new_features"] for u in updates),
            "millimeters": quantiles([u["mm"] for u in updates]),
            "xyz": quantiles([u["xyz"] for u in updates]),
            "latency_ms": quantiles(times),
            "act_ms": quantiles([u["act_ms"] for u in updates]),
            "read_ms": quantiles([u["read_ms"] for u in updates]),
            "within100": sum(d <= 100 for d in times),
            "within200": sum(d <= 200 for d in times),
        }
    comparisons = [
        ("fresh", "keep"),
        ("state", "keep"),
        ("fresh", "state"),
        ("yoked", "keep"),
        ("fresh", "yoked"),
        ("late2", "keep"),
    ]
    if rows:
        ans["paired"] = {
            k + "-" + b: {w: paired(rows, k, b, w, rep) for w in ("success", "lift")}
            for k, b in comparisons
        }
    return ans


def generate(d):
    validate(d)
    rep = np.random.default_rng(121911).integers(0, 13, (10000, 13))
    shifted = [r for r in d["rows"] if r["trial"] < 8]
    plain = [r for r in d["rows"] if r["trial"] == 8]
    return {
        "selected": d["tag"],
        "dev": {
            k: {
                "n": sum(bool(v) for v in group),
                "success": sum(bool(v and v["first"] and v["second"]) for v in group),
                "lift": sum(bool(v and v["lift"]) for v in group),
            }
            for k, group in d["dev"].items()
        },
        "shift": report(shifted, rep),
        "nominal": report(plain, rep),
        "by_size": {
            str(mm): report([r for r in shifted if r["trial"] // 4 == (mm == 30)], rep)
            for mm in (15, 30)
        },
        "by_source": [
            counts([r for r in shifted if r["source"] == i and not r["blocked"]])
            for i in range(13)
        ],
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--examples", type=Path)
    args = p.parse_args()
    data = (
        extract(args.raw)
        if args.raw
        else json.loads(
            gzip.decompress((HERE / "revision_scores.json.gz").read_bytes())
        )
    )
    result = generate(data)
    if args.examples:
        args.examples.write_text(
            json.dumps(examples(data["rows"]), sort_keys=True, allow_nan=False)
        )
    if args.export:
        args.export.write_bytes(
            gzip.compress(
                json.dumps(data, sort_keys=True, allow_nan=False).encode(), mtime=0
            )
        )
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
