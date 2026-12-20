"""How much of a successful shifted grasp required updated commands?

Each case uses the same underlying episode four times in time and four times in
direction. Uncertainty is over complete layouts, never independent frames.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from amend_stats import interval
from report import get, q
from scene import frozen
from slip_world import xy

from extract import read, save


def first(x):
    match = np.flatnonzero(x)
    return int(match[0]) if len(match) else None


def core(root, path, blind=False):
    file = root / path
    audit = read((root / "baudit" / path).with_suffix(".json"))
    r = read(file.with_suffix(".json"))
    assert (
        r["targets"] == audit["targets"] == [6]
        and audit["verified"]
        and r["begin"] == 0
    )
    assert audit["success"] == r["success"] and audit["steps"] == r["steps"]
    assert audit["event"] == r["event"]
    with np.load(file.with_suffix(".npz")) as z:
        b, u, s = z["checks"], z["actions"], z["states"]
        assert frozen(z["init"]) == r["initial"] and frozen(s[0]) == r["start"]
        n = r["steps"]
        assert len(s) == n + 1 and len(b) == len(u) == n <= 200
        touch, up, inside, done = np.hsplit(b.astype(bool), 4)
        ok = done[:, 6] & (inside.sum(1) == 1)
        assert ok[-1] == r["success"] and not ok[:-1].any()
        assert not np.any(done & (~up | ~inside | touch))
        assert r["lift"] == up[-1].tolist() and r["contact"] == touch.any(0).tolist()
        if not blind:
            c, tr = z["calls"], z["trace"]
            assert (c[0] == [r["lag"], 0]).all() and u.shape == (n, 7)
            assert (c[1:, 1] == 1).all() and (np.diff(c[:, 0]) == r["chunk"]).all()
            sent = np.flatnonzero(tr[:, 0] >= 0)
            skipped = np.where(tr[sent, 0] == r["lag"], 0, 1)
            assert np.all(tr[sent, 0] + tr[sent, 1] + 1 - skipped == sent)
            assert (tr[sent, 1] >= skipped).all()
            assert np.all(np.isin(tr[sent, 0], c[:, 0]))
            assert not u[: min(sent), :6].any()
            assert c[:, 0].tolist() == [i for i, val in r["alpha"]]
            assert (tr[sent, 1] <= r["chunk"]).all()
            rec = root / "sblind" / "policy" / path
            with np.load(rec.with_suffix(".npz")) as p:
                np.testing.assert_array_equal(s, p["states"])
                np.testing.assert_array_equal(u, p["actions"])
                hand = p["position"]
            moments = (first(tr[:, 0] > r["when"]), c[:, 0].tolist())
        else:
            hand = z["position"]
            moments = None
        assert hand.shape == (n, 3)
    return (
        r,
        s,
        u,
        hand,
        moments,
        {
            "ok": r["success"],
            "held": audit["still"],
            "ticks": n,
            "close": first(u[:, 6] > 0),
            "lift": first(up[:, 6]),
            "contact": first(touch[:, 6]),
            "extra": r["extra_lift"],
            "commands": frozen(u)[:16],
        },
    )


def extract(root, table, layout):
    stem = Path(table) / str(layout)
    base, hist, before, p0, ref, diag = core(root, stem / "-1")
    event = base["when"]
    assert base["chunk"] == 4 and base["lag"] == 7 and base["mm"] == 30
    assert (
        base["event"]["direction"] == -1
        and base["event"]["before"] == base["event"]["after"]
    )
    output = []
    for angle in range(0, 8, 2):
        rel = stem / str(angle)
        r, s, u, p, info, d = core(root, rel)
        alt, v, a, other, _, b = core(root, Path("sblind/blind") / rel, True)
        assert r["layout"] == base["layout"] == alt["layout"] == layout
        assert r["initial"] == base["initial"] == alt["initial"]
        assert r["start"] == base["start"] == alt["start"]
        e = r["event"]
        assert (
            e == alt["event"]
            and e["direction"] == angle
            and e["tick"] == event == r["when"]
        )
        assert (
            not e["contact"]
            and not e["lift"]
            and e["before"] == base["event"]["before"]
        )
        axis = xy(angle, 30)
        np.testing.assert_allclose(
            np.subtract(e["after"], e["before"]), np.r_[axis, 0], atol=2e-7
        )
        assert alt["command_source"] == diag["commands"]
        assert info[0] == ref[0] and info[0] > event
        new = info[0]
        np.testing.assert_array_equal(s[: event + 1], hist[: event + 1])
        np.testing.assert_array_equal(u[:new], before[:new])
        np.testing.assert_array_equal(v[: new + 1], s[: new + 1])
        n = min(len(a), len(before))
        np.testing.assert_array_equal(a[:n], before[:n])
        if len(a) > n:
            assert not a[n:, :6].any() and (a[n:, 6] == before[-1, 6]).all()
        compared = min(len(u), len(before))
        changed = first(np.any(u[:compared] != before[:compared], 1))
        assert changed is None or changed >= new
        close = diag["close"]

        def travel(pos, close=close, p0=p0, axis=axis):
            if close is None or close >= len(pos):
                return None
            return round(
                float((pos[close, :2] - p0[close, :2]) @ (axis / 0.030) * 1000), 5
            )

        output.append(
            {
                "layout": layout,
                "tick": event,
                "direction": angle,
                "initial": r["initial"][:16],
                "reset": r["start"][:16],
                "prefix": frozen(hist[: event + 1])[:16],
                "fresh": new,
                "change": changed,
                "overlap": e["overlap"],
                "policy": d,
                "stationary": diag,
                "blind": b,
                "along_mm": travel(p),
                "blind_along_mm": travel(other),
                "calls": len(info[1]),
            }
        )
    return output


def collect(root):
    d = []
    for folder, ticks in [("slipD", (24, 32)), ("slipC", (39, 43))]:
        for when in ticks:
            for j in range(27000, 27024):
                d.extend(extract(root, f"{folder}/read-n4-t{when}", j))
    return d


def by_layout(rows, f):
    group = defaultdict(list)
    for v in rows:
        group[v["layout"]].append(f(v))
    assert len(group) == 24 and len({len(v) for v in group.values()}) == 1
    return np.asarray([np.mean(g) for g in group.values()])


def describe(g):
    p = [x["policy"] for x in g]
    b = [x["blind"] for x in g]
    clear = [x for x in g if not x["overlap"]]
    out = {
        "n": len(g),
        "overlap": sum(bool(x["overlap"]) for x in g),
        "no_contact": len(clear),
        "clean_correct": sum(x["policy"]["ok"] for x in clear),
        "clean_blind": sum(x["blind"]["ok"] for x in clear),
        "hand_mm": q(x["along_mm"] for x in g),
        "blind_hand_mm": q(x["blind_along_mm"] for x in g),
        "positions": sum(x["along_mm"] is not None for x in g),
        "refreshed_step": q(x["fresh"] - x["tick"] for x in g),
        "action_change_step": q(
            x["change"] - x["tick"] for x in g if x["change"] is not None
        ),
        "gained": sum(i["ok"] and not j["ok"] for i, j in zip(p, b, strict=True)),
        "lost": sum(j["ok"] and not i["ok"] for i, j in zip(p, b, strict=True)),
        "effect": interval(
            by_layout(g, lambda r: int(r["policy"]["ok"]) - int(r["blind"]["ok"]))
        ),
    }
    for name in ("policy", "blind", "stationary"):
        vals = (
            [r[name] for r in g]
            if name != "stationary"
            else list({r["layout"]: r[name] for r in g}.values())
        )
        out[name] = {
            "n": len(vals),
            "success": sum(r["ok"] for r in vals),
            "held": sum(r["held"] == 50 and r["ok"] for r in vals),
            "lifted": sum(r["lift"] is not None for r in vals),
            "charged_sec": round(
                float(np.mean([r["ticks"] if r["ok"] else 200 for r in vals])) * 0.05, 4
            ),
            "median_sec": q(r["ticks"] * 0.05 for r in vals if r["ok"]),
            "extra": sum(r["extra"] for r in vals),
        }
        if name != "stationary":
            cluster = defaultdict(list)
            for x in g:
                cluster[x["layout"]].append(x[name]["ok"])
            out[name]["all_directions"] = sum(all(v) for v in cluster.values())
    return out


def stats(rows):
    assert len(rows) == 384
    index = {(r["layout"], r["direction"], r["tick"]): r for r in rows}
    starts = {}
    result = {}
    for tick in (24, 32, 39, 43):
        here = []
        for j in range(27000, 27024):
            z = [index[j, a, tick] for a in (0, 2, 4, 6)]
            ref = z[0]
            assert all(
                x["stationary"] == ref["stationary"] and x["prefix"] == ref["prefix"]
                for x in z
            )
            for x in z:
                assert starts.setdefault(j, (x["initial"], x["reset"])) == (
                    x["initial"],
                    x["reset"],
                )
            here += z
        result[str(tick)] = {"all": describe(here)}
        for name, d in (
            ("x", [0, 4]),
            ("y", [2, 6]),
            ("positive_y", [2]),
            ("negative_y", [6]),
        ):
            result[str(tick)][name] = describe([x for x in here if x["direction"] in d])
    assert len(set(starts.values())) == 24
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    a = p.parse_args()
    if a.root is not None:
        out = collect(a.root)
        stats(out)
        save(a.file, out)
    else:
        print(json.dumps(stats(get(a.file)), sort_keys=True, indent=1, allow_nan=False))
