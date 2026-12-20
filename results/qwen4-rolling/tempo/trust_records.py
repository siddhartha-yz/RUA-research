"""Audit all query, issue, intervention and physical timelines before counting outcomes."""

import argparse
from pathlib import Path

import numpy as np
from scene import frozen
from trust_conditions import DEV, GROUPS, ITEMS, NAMES, TEST, N, P, conditions

from extract import read, save


def before(trial, key):
    return len([i for i in trial if i < key])


def first(hit):
    hits = np.flatnonzero(hit)
    return int(hits[0]) if len(hits) else None


def timings(r, z):
    """Verify a one-tick commitment frontier and exact replacement of every suffix."""
    c = z["calls"]
    u = z["actions"]
    owner = z["trace"]
    plans = z["plans"]
    decisions = z["proposals"]
    n = r["steps"]
    lag = r["lag"]
    period = r["period"]
    extras = r["extras"]
    regular = list(range(lag, n, period))
    assert extras == sorted(set(extras))
    assert all(lag < t < n and t not in regular for t in extras)
    assert len(extras) == len({(t - lag) // period for t in extras})
    assert c[:, 0].tolist() == sorted(regular + extras) == [a[0] for a in r["alpha"]]
    assert len(c) == r["queries"] and c.shape == (len(c), 4)
    assert c[0, 1] == 0 and np.all(c[1:, 1] == 1) and np.all(c[:, 3] > 0)
    assert c[c[:, 2].astype(bool), 0].tolist() == extras
    assert (
        r["input_ns"] > 0
        and r["score_ns"] >= 0
        and r["elapsed_ns"] >= r["input_ns"] + r["score_ns"] + c[:, 3].sum()
    )
    assert plans.shape == (len(c), 8, 7) and np.isfinite(plans).all()
    assert (
        owner.shape == (n, 2)
        and np.all(owner[: lag + 1] == -1)
        and not u[: lag + 1, :6].any()
    )
    ticks = np.arange(lag + 1, n)
    row = np.searchsorted(c[:, 0], ticks) - 1
    offsets = ticks - c[row, 0] - 1 + c[row, 1]
    assert offsets.min() == 0 and offsets.max() < 8
    np.testing.assert_array_equal(owner[lag + 1 :], np.c_[row, offsets])
    np.testing.assert_array_equal(u[lag + 1 :], plans[row, offsets])
    assert len(decisions) == r["sensors"] and np.isfinite(decisions).all()
    if r["mode"] in ("value", "gap", "blind"):
        grid = [
            t
            for t in range(lag + 1, n)
            if t not in regular
            and not any(t - a > 0 and (t - lag) // 7 == (a - lag) // 7 for a in extras)
        ]
        assert decisions[:, 0].tolist() == grid
        assert decisions[:, 1].tolist() == [(t - lag) % 7 for t in grid]
        assert (decisions[:, 2] >= r["cut"]).tolist() == decisions[:, 3].tolist()
        assert decisions[decisions[:, 3].astype(bool), 0].tolist() == extras
        assert decisions[:, 4].sum() <= r["score_ns"]
    else:
        assert not len(decisions) and r["score_ns"] == 0 and r["cut"] is None
        if r["mode"] != "yoke":
            assert not extras
    return {
        "q": len(c),
        "q80": before(c[:, 0], 80),
        "extras": extras,
        "gate": len(decisions),
        "query_ms": round(float(c[:, 3].sum()) / 1e6, 5),
        "med_query_ms": round(float(np.median(c[1:, 3])) / 1e6, 5),
        "pixels_ms": round(r["input_ns"] / 1e6, 5),
        "trigger_ms": round(r["score_ns"] / 1e6, 5),
        "med_trigger_ms": round(float(np.median(decisions[:, 4])) / 1e6, 5)
        if len(decisions)
        else None,
        "med_age": float(np.median(ticks - c[row, 0])),
        "start_query": int(c[0, 0]),
    }


def validate(root, path, layout, target, name, j, lag, setting, donors, baseline):
    from slip_world import xy

    r = read((root / path).with_suffix(".json"))
    a = read((root / "baudit" / path).with_suffix(".json"))
    e = r["event"]
    m, t, side, mm = setting
    assert (m, t, side, mm) == (e["item"], e["tick"], e["direction"], e["mm"])
    assert e == a["event"] and not r["changed_pixels"]
    np.testing.assert_allclose(
        np.subtract(e["after"], e["before"]), np.r_[xy(side), 0], atol=2e-7
    )
    assert (layout, target, name, GROUPS[j], lag, P.get(name, 7)) == tuple(
        r[k] for k in ("layout", "target", "mode", "group", "lag", "period")
    )
    assert (
        a["verified"]
        and not r["begin"]
        and not a["begin"]
        and a["targets"] == r["targets"] == [target]
    )
    assert a["success"] == r["success"] and a["steps"] == r["steps"]
    n = r["steps"]
    with np.load((root / path).with_suffix(".npz")) as z:
        u, b, s, c = z["actions"], z["checks"], z["states"], z["calls"]
        assert n == len(u) == len(b) == len(s) - 1
        assert r["limit"] == 200 and (n == 200 or (r["success"] and n <= 200))
        assert t + 2 < n and np.isfinite(u).all() and np.isfinite(s).all()
        assert frozen(z["init"]) == r["initial"] and frozen(s[0]) == r["start"]
        touch, lift, inside, done = np.hsplit(b.astype(bool), 4)
        ok = done[:, target] & (inside.sum(1) == 1)
        assert not ok[:-1].any() and ok[-1] == r["success"]
        assert not np.any(done & (~lift | ~inside | touch)) and not np.any(
            lift[:-1] & ~lift[1:]
        )
        assert touch.any(0).tolist() == r["contact"] and lift[-1].tolist() == r["lift"]
        assert (
            bool(np.any(np.delete(lift[-1], target))) == r["extra_lift"]
            and bool(lift[t - 1, m]) == e["lift"]
        )
        result = timings(r, z)
        fresh = int(c[c[:, 0] > t, 0][0])
        result.update(
            layout=layout,
            item=target,
            mode=name,
            group=GROUPS[j],
            lag=lag,
            moved=m,
            side=side,
            t=t,
            touch=bool(touch[:t, m].any() or e["contact"]),
            held=e["lift"],
            overlap=e["overlap"],
            net=r["motor"],
            head=r["head"],
            initial=r["initial"][:16],
            start=r["start"][:16],
            actions=frozen(u)[:16],
            ok=r["success"],
            still=a["still"],
            extra=r["extra_lift"],
            steps=n,
            first_query=fresh,
            latency=fresh + 1 - t,
            first_extra=fresh in r["extras"],
            first_lift=first(lift[:, target]),
            first_close=first(u[:, 6] > 0),
            cut=r["cut"],
            donor=r["donor"],
        )
        if name == "yoke":
            assert r["donor"] == GROUPS[donors[j]]
        else:
            assert r["donor"] is None
            if not j:
                baseline[name] = (s, u, c[:, 0])
            poses, command, queries = baseline[name]
            np.testing.assert_array_equal(s[: t + 1], poses[: t + 1])
            np.testing.assert_array_equal(u[: t + 2], command[: t + 2])
            assert queries[queries <= t].tolist() == c[c[:, 0] <= t, 0].tolist()
            k = min(len(u), len(command))
            change = first(np.any(u[:k] != command[:k], axis=1))
            assert (
                change is None or change >= min(fresh, int(queries[queries > t][0])) + 1
            )
            result["first_change"] = change
    return result


def collect(root, dest, start, count):
    records = []
    for i in range(start, start + count):
        for target in ITEMS:
            lag, settings, donors = conditions(i, target)
            baseline = {}
            rows = []
            for j, setting in enumerate(settings):
                for name in NAMES:
                    path = dest / str(i) / str(target) / GROUPS[j] / name
                    rows.append(
                        validate(
                            root,
                            path,
                            i,
                            target,
                            name,
                            j,
                            lag,
                            setting,
                            donors,
                            baseline,
                        )
                    )
            assert len({(r["initial"], r["start"]) for r in rows}) == 1
            time = {r["group"]: r["extras"] for r in rows if r["mode"] == "value"}
            for r in rows:
                if r["mode"] == "yoke":
                    expected = time[r["donor"]]
                    assert r["extras"] == [t for t in expected if t < r["steps"]]
                    r["skipped"] = len(expected) - len(r["extras"])
            records += rows
        print(i, len(records), flush=True)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--folder", type=Path, default=Path("trustGrid"))
    p.add_argument("--start", type=int, default=TEST)
    p.add_argument("--count", type=int, default=N)
    a = p.parse_args()
    assert a.start in (DEV, TEST)
    save(a.out, collect(a.root, a.folder, a.start, a.count))
