"""Calculate the value of a learned early start with identical LM runs.

The uniform alternative is the exact expectation over a random assignment
of the observed number of early starts, independent of scene and language.
The donor item intervention changes only a single 2048-dimensional vector.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from bag_records import history
from bag_stats import ci, contrast, cost, valid
from report import get
from scene import frozen

from extract import read, save


def hit(bits, code, start):
    ids = [int(x) for x in code]
    inside = bits[:, 14:21].astype(bool)
    stable = bits[:, 21:].astype(bool)
    a, b = [np.flatnonzero(inside[:, k]) for k in ids]
    if not len(a) or not len(b) or a[0] >= b[0]:
        return None
    joint = stable[:, ids].all(1) & (inside.sum(1) == 2)
    when = np.flatnonzero(joint)
    return int(when[0]) + 1 if len(when) and when[0] >= start else None


def collect(root, live, source, replay):
    selected = live["runs"]["select"]
    peers = {(r["layout"], r["pair"]): r for r in selected}
    assert len(selected) == len(peers)
    out = {name: [] for name in ("select", "always", "wait", "freeze", "swap")}
    for r in selected:
        k = r["pair"]
        peer = peers[r["layout"], k ^ 1]
        assert r["state"] == peer["state"] and r["reset"] == peer["reset"]
        pos = Path(str(r["layout"])) / str(k)
        with np.load((root / source / pos).with_suffix(".npz")) as z:
            base, states, checks = (z[t] for t in ("actions", "states", "checks"))
        assert r["commands"] == frozen(base)[:16]
        answer = r.get("cut", 520)
        for mode, dest in out.items():
            p = Path(replay) / mode / pos
            m = (root / p).with_suffix(".json")
            if mode == "swap" and ("cut" not in r or "cut" not in peer):
                assert not m.exists()
                continue
            a = read(m)
            assert (a["layout"], a["pair"], a["method"]) == (r["layout"], k, mode)
            assert a["code"] == r["code"] and a["donor"] == peer["code"]
            assert a["late"] == ("cut" in r)
            assert a["cut"] == answer and a["first_at"] == r["early_tick"]
            assert a["orig"] == r["commands"]
            use = mode == "always" or (mode != "wait" and r["released"])
            assert a["use"] == use
            switch = use != r["released"]
            control = (
                mode != "swap"
                and not switch
                and not (mode == "freeze" and use and "cut" in r)
            )
            shared = len(base) if control else (r["early_tick"] if switch else answer)
            assert shared == a["common"] and control == a["control"]
            assert a["changed_slot"] == (1 - k // 2 if mode == "swap" else None)
            with np.load((root / p).with_suffix(".npz")) as buf:
                v = history(root, p, buf, a)
                u, obs, flags = buf["actions"], buf["states"], buf["checks"]
                np.testing.assert_array_equal(u[:shared], base[:shared])
                np.testing.assert_array_equal(obs[: shared + 1], states[: shared + 1])
                np.testing.assert_array_equal(flags[:shared], checks[:shared])
                upto = min(len(u), len(base))
                diff = np.flatnonzero((u[:upto] != base[:upto]).any(1))
                changed = (
                    int(diff[0])
                    if len(diff)
                    else (upto if len(base) < len(u) else None)
                )
                assert a["changed"] == changed
                if control:
                    assert changed is None and v["commands"] == r["commands"]
                    assert a["steps"] == r["ticks"] and a["success"] == r["stable"]
                assert v["reset"] == r["reset"] and v["state"] == r["state"]
                v.update(
                    code=r["code"],
                    pair=k,
                    layout=r["layout"],
                    use=use,
                    first_at=r["early_tick"],
                    cut=answer,
                    common=shared,
                    changed=changed,
                    restored=a["pixel_restored"],
                    ok=bool(v["stable"] and len(u) < 520),
                    ms=50 * len(u),
                    other=peer["code"],
                    other_reached=hit(flags, peer["code"], answer),
                    initial_error=r["proposed"] != r["code"][0],
                )
            dest.append(v)
    chosen = []
    for x, now, later in zip(selected, out["always"], out["wait"], strict=True):
        picked = now if x["margin_permit"] else later
        chosen.append(picked)
    out["margin"] = chosen
    return out


def group(rows):
    return {(r["layout"], r["pair"]): r for r in rows}


def random_baseline(g):
    x, y, z = [g[k] for k in ("select", "always", "wait")]
    assert len(x) == len(y) == len(z)
    starts = defaultdict(list)
    for i, (a, b, c) in enumerate(zip(x, y, z, strict=True)):
        assert a["commands"] == (b if a["use"] else c)["commands"]
        starts[a["layout"]].append(i)
    starts = np.asarray(list(starts.values()))
    idx = starts[
        np.random.default_rng(384115).integers(len(starts), size=(10000, len(starts)))
    ].reshape(10000, -1)
    active = np.array([float(r["use"]) for r in x])
    result = {
        "n": len(x),
        "early": int(active.sum()),
        "initial_error": sum(r["initial_error"] for r in x),
        "early_error": sum(r["initial_error"] and r["use"] for r in x),
    }
    for key, fn in (
        ("rate_pp", lambda r: 100.0 * valid(r, True)),
        ("cost_s", lambda r: cost(r, True)),
    ):
        a, b, c = (np.array([fn(r) for r in rows]) for rows in (x, y, z))

        def effects(ids, a=a, b=b, c=c):
            fraction = active[ids].mean(-1)
            return (a[ids] - c[ids]).mean(-1) - fraction * (b[ids] - c[ids]).mean(-1)

        delta = effects(np.arange(len(x)))
        result[key] = {
            "learned": round(float(a.mean()), 4),
            "random": round(float(a.mean() - delta), 4),
            "delta": round(float(delta), 4),
            "interval": ci(effects(idx)),
        }
    return result


def analysis(raw):
    results = {}
    for title, code in (("all", None), ("given_first", 0), ("compute_first", 1)):
        g = {
            n: [r for r in rows if code is None or r["pair"] // 2 == code]
            for n, rows in raw.items()
        }
        ref = g["select"]
        ix = group(ref)
        assert len(ix) == len(ref)
        totals = {}
        for n, v in g.items():
            ok = [r for r in v if valid(r, True)]
            op = [ix[(r["layout"], r["pair"])] for r in v]
            totals[n] = {
                "n": len(v),
                "success": len(ok),
                "extra": sum(r["extra"] for r in v),
                "still": sum(r["still"] == 50 for r in ok),
                "restored": sum(len(r["restored"]) for r in v),
                "changed": sum(r["changed"] is not None for r in v),
                "mean_s": round(sum(cost(r, True) for r in v) / len(v), 5)
                if v
                else None,
                "wrong_start": sum(r["use"] and r["initial_error"] for r in v),
            }
            if n == "swap":
                assert all(r["common"] == r["cut"] for r in v)
                totals[n].update(
                    own_before=sum(valid(r, True) for r in op),
                    peer_before=sum(
                        bool(r["other_reached"] and r["other_reached"] < 520)
                        for r in op
                    ),
                    peer_after=sum(
                        bool(r["other_reached"] and r["other_reached"] < 520) for r in v
                    ),
                    transfer=sum(
                        valid(a, True)
                        and bool(b["other_reached"] and b["other_reached"] < 520)
                        for a, b in zip(op, v, strict=True)
                    ),
                )
            elif n != "select":
                totals[n].update(select_minus=contrast(ref, v, True))
        results[title] = {"methods": totals, "uniform": random_baseline(g)}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--live", type=Path)
    p.add_argument("--source", type=Path, default=Path("releaseMain/select"))
    p.add_argument("--replay", type=Path, default=Path("releaseFork"))
    a = p.parse_args()
    if a.root:
        save(a.out, collect(a.root, get(a.live), a.source, a.replay))
    else:
        print(
            json.dumps(analysis(get(a.out)), sort_keys=True, indent=2, allow_nan=False)
        )
