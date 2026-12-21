"""Fixed original LM timeline, variable lifetime for an unfinished early command."""

import argparse
import json
from pathlib import Path

import numpy as np
from contest_effect import difference, fixed_reference, seconds
from report import get
from scene import frozen

from extract import checked, read, save

LIMITS = (6, 12, 18, 24, 30, 36, 44, 52)


def key(x):
    return x["layout"], x["pair"]


def sel(rows):
    return {key(x): x for x in rows}


def simultaneous(conditions, original):
    """Single maximum error across the 8 deadlines, separately by endpoint."""
    layouts = sorted({k[0] for k in original})
    assert len(layouts) == 24

    def values(x):
        return [
            int(x["ok"]),
            int(x["wrong_lift"]),
            int(x["ok"] and not x["wrong_lift"]),
            seconds(x),
        ]

    def matrix(g):
        return np.array([[values(g[l, k]) for k in range(8)] for l in layouts]).mean(1)

    deltas = np.stack([matrix(g) for g in conditions]) - matrix(original)[None, :, :]
    draws = np.random.default_rng(206114).multinomial(
        len(layouts), [1 / len(layouts)] * len(layouts), size=20000
    )
    mean = deltas.mean(1)
    errors = np.einsum("bi,tid->btd", draws / 24, deltas) - mean
    radius = np.quantile(np.abs(errors).max(axis=1), 0.95, axis=0)
    return {
        name: {
            str(t): [round(z, 5) for z in (v - r, v, v + r)]
            for t, v in zip(LIMITS, row, strict=True)
        }
        for name, r, row in zip(
            ["success", "wrong_lift", "clean_success", "paid_s"],
            radius,
            mean.T,
            strict=True,
        )
    }


def collect(root, source, folder, live):
    result = {}
    for d in LIMITS:
        result[str(d)] = []
    for r in live["early"]:
        i, k = r["case"], r["pair"]
        if not r.get("pick_active"):
            continue
        stop = r.get("choice_at", r["steps"])
        a = r["pick_tick"]
        assert a <= stop
        path = root / source / r["family"] / f"{i:03d}" / str(k)
        original = read(path.with_suffix(".json"))
        with np.load(path.with_suffix(".npz")) as z:
            acts, states = z["actions"], z["states"]
        assert frozen(acts)[:16] == r["actions"]
        for life in LIMITS:
            t = a + life
            mode = f"cap{life}"
            path = folder / mode / f"{i:03d}" / str(k)
            if t >= stop:
                assert not (root / path).with_suffix(".json").exists()
                continue
            row = read((root / path).with_suffix(".json"))
            audit = read((root / "audit" / path).with_suffix(".json"))
            assert audit["verified"] and all(
                row[j] == audit[j] for j in ["goal", "steps", "success"]
            )
            assert (
                row["lifetime"] == life
                and row["pick"] == r["pick"]
                and row["pick_tick"] == a
            )
            assert row["method"] == mode and row["common"] == row["cut"] == t
            assert all(
                row[name] == original[name]
                for name in [
                    "layout",
                    "case",
                    "pair",
                    "goal",
                    "windows",
                    "colors",
                    "tint",
                    "init",
                    "start",
                ]
            )
            assert row["last"] == r.get("choice_at")
            if "choice_at" in r:
                (signal,) = [
                    s
                    for s in original["signals"]
                    if s["stage"] == "dest" and s["active"]
                ]
                np.testing.assert_array_equal(signal["value"], row["input"])
                assert signal["tick"] == stop
            else:
                assert row["input"] is None
            z, j = checked(root / path, row)
            with z:
                u, poses = z["actions"], z["states"]
                assert t <= len(u) <= 240 and (j["init"], j["reset"]) == (
                    r["init"],
                    r["reset"],
                )
                np.testing.assert_array_equal(acts[:t], u[:t])
                np.testing.assert_array_equal(states[: t + 1], poses[: t + 1])
                assert frozen(poses[: t + 1])[:16] == row["prefix"]
                end = min(stop, len(u))
                assert (u[t:end, :6] == 0).all() and (u[t:end, 6] == u[t - 1, 6]).all()
                n = min(len(u), len(acts))
                diff = np.flatnonzero((u[:n] != acts[:n]).any(1))
                at = int(diff[0]) if diff.size else (None if len(u) == len(acts) else n)
                assert row["changed"] == at and (at is None or at >= t)
                pos_prior = np.flatnonzero(acts[:t, 6] > 0)
                acquired = bool(z["checks"][:t, 2 + r["pick"]].any())
                wrong_lift = bool(z["checks"][:, 3 - int(r["goal"] >= 3)].any())
                post = bool(z["checks"][:end, 2 + r["pick"]].any())
            j.update(
                layout=r["layout"],
                pair=k,
                changed=at,
                common=t,
                prefix=row["prefix"],
                restored=len(row["restored"]),
                kept=audit["still"],
                positive=bool(len(pos_prior)),
                acquired=acquired,
                before_update=post,
                wrong_lift=wrong_lift,
            )
            result[str(life)].append(j)
    return result


def analyze(records, effect, live):
    initial = fixed_reference(effect)
    same = sel(initial)
    order = list(same)
    wait = sel(effect["wait"])
    trials = sel(live["early"])
    assert set(trials) == set(same) == set(wait) and len(trials) == 192
    for k, r in sel(effect["identical"]).items():
        assert (
            trials[k]["actions"] == r["actions"]
            and trials[k]["wrong_lift"] == r["wrong_lift"]
        )

    def subset(key, ok):
        if key == "issued":
            return ok.get("started") is not None
        if key == "all":
            return True
        sent = ok.get("started") is not None
        y = ok["goal"]
        correct = ok.get("pick") == int(y >= 3)
        if key == "wrong":
            return sent and not correct
        if key == "later_correct":
            return sent and not correct and ok.get("choice") == y
        if key == "pick_correct":
            return sent and correct
        if key == "both_correct":
            return sent and correct and ok.get("choice") == y
        raise KeyError(key)

    def scores(branch):
        out = {}
        for group in (
            "all",
            "issued",
            "pick_correct",
            "wrong",
            "later_correct",
            "both_correct",
        ):
            choose = [k for k in order if subset(group, trials[k])]
            current = [branch[k] for k in choose]
            vals = []
            for j in current:
                u = dict(j)
                u["alternate"] = u["goal"]
                vals.append(u)
            out[group] = {
                "n": len(choose),
                "success": sum(x["ok"] for x in vals),
                "steady": sum(x["ok"] and x["kept"] == 50 for x in vals),
                "wrong_lift": sum(x["wrong_lift"] for x in vals),
                "clean_success": sum(x["ok"] and not x["wrong_lift"] for x in vals),
                "paid_s": round(float(np.mean([seconds(x) for x in vals])), 4),
                "by_10": sum(x["ok"] and x["steps"] <= 200 for x in vals),
                "vs_original": difference(
                    [(x, same[k]) for k, x in zip(choose, vals, strict=True)]
                ),
                "vs_wait": difference(
                    [(x, wait[k]) for k, x in zip(choose, vals, strict=True)]
                ),
            }
        return out

    assert len(records) == len(LIMITS)
    out = {"unlimited": scores(same), "wait": scores(wait)}
    conditions = []
    for limit in LIMITS:
        batch = records[str(limit)]
        ids = sel(batch)
        assert len(batch) == len(ids)
        candidates = {
            k
            for k, t in trials.items()
            if t.get("pick_active")
            and t["pick_tick"] + limit < t.get("choice_at", t["steps"])
        }
        assert set(ids) == candidates
        for k, d in ids.items():
            assert d["common"] == trials[k]["pick_tick"] + limit
            assert all(d[h] == same[k][h] for h in ("layout", "goal", "reset", "init"))
        total = scores(same | ids)
        conditions.append(same | ids)
        total["experiment"] = {
            "replays": len(batch),
            "restored": sum(x["restored"] for x in batch),
            "started_closing": sum(x["positive"] for x in batch),
            "already_lifted": sum(x["acquired"] for x in batch),
            "lift_at_update": sum(x["before_update"] for x in batch),
        }
        out[str(limit)] = total
    out["simultaneous"] = simultaneous(conditions, same)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("live", type=Path)
    p.add_argument("effect", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--source", type=Path, default=Path("contestA/early"))
    p.add_argument("--root", type=Path, default=Path.cwd())
    a = p.parse_args()
    data = get(a.live)
    if a.folder:
        save(a.out, collect(a.root, a.source, a.folder, data))
    print(
        json.dumps(
            analyze(get(a.out), get(a.effect), data),
            sort_keys=True,
            indent=1,
            allow_nan=False,
        )
    )
