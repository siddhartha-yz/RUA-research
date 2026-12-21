"""Compact verified controls from a fixed LIBERO-PRO scenario and camera."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from pro_live import CARDS, ENC, LM, Axis
from pro_world import OBJECT_ID, SITE_ID, records
from pulse_records import physics
from report import get
from scene import frozen


def signals(row, z, r, head):
    assert row["readout"] == LM[row["who"]]
    if r["mode"] in CARDS:
        assert (
            row["device"]["encoder"] == ENC
            and row["device"]["digest"] == CARDS[r["mode"]]
        )
    elif row["device"].get("method") == "site":
        from site_live import check

        check(r["mode"], row["device"])
        r["device"] = row["device"]
    else:
        from reach_link import check

        check(r["mode"], row["device"])
        r["device"] = row["device"]
    assert row["device"]["variant"] == r["mode"]
    assert z["motor_rgb"].shape == (r["calls"], 2, 128, 128, 3)
    active = np.full(row["steps"], -1)
    track = []
    for j, (h, s) in enumerate(zip(z["activations"], row["signals"], strict=True)):
        kind = s["stage"]
        vec, score = head(kind, h)
        np.testing.assert_allclose(vec, s["value"], atol=1.0e-6)
        assert abs(score - s["score"]) < 1.0e-4
        assert kind in ("pick", "dest")
        assert kind != "pick" or s["token"] == 16
        t = s["tick"]
        assert t <= row["steps"] and 0 <= s["ms"] <= s["received"] + 0.001
        assert s["active"] == (
            t < row["steps"] and (kind == "dest" or abs(score) >= 0.15)
        )
        choice = [
            int(vec[:2].argmax()),
            int(vec[2:6].argmax()) if kind == "dest" else -1,
        ]
        track.append({k: v for k, v in s.items() if k != "value"} | {"choice": choice})
        if s["active"]:
            active[t:] = j
            if kind == "dest":
                r["choice"] = choice
                r["arrived"] = s["received"]
            else:
                r["early"] = choice[0]
    c = z["calls"]
    used = z["trace"][:, 0]
    valid = used >= 0
    np.testing.assert_array_equal(c[:, 2], active[c[:, 0]])
    np.testing.assert_array_equal(c[used[valid], 2], active[valid])
    curve = z["curve"]
    assert len(curve) == len(c)
    for step, g in zip(curve, c[:, 2], strict=True):
        assert track[g]["choice"] == step[:2].tolist() and g >= 0
    if curve.size and curve[:, 3].any():
        r["transfer_tick"] = int(c[np.flatnonzero(curve[:, 3])[0], 0])
    r.update(signals=track, model=row["language"])


def one(path, audit, heads, book):
    row = get(path)
    a = get(audit / path)
    assert a["verified"] and all(row[k] == a[k] for k in ("steps", "success", "goal"))
    f = row["family"]
    group = row["split"]
    goal = row["goal"]
    first = row["first"][goal]
    assert row["success"] == (row["stable"][goal] > 0 and row["elapsed_ms"] <= 12000)
    if group != "pilot":
        assert (
            f.split("/")[0] == group
            and book[f]["meta"]["instruction"] == row["question"]
        )
    r = {
        "group": group,
        "family": f,
        "case": row["case"],
        "pair": row["pair"],
        "goal": goal,
        "item": int(OBJECT_ID[goal]),
        "site": int(SITE_ID[goal]),
        "who": row["who"],
        "mode": row["mode"],
        "first": first,
        "first_ms": row["first_predicate_ms"],
        "ok": row["success"],
        "held": a["still"],
        "steps": row["steps"],
        "init": row["init"][:16],
        "reset": row["start"][:16],
        "contact": row["contact"],
        "lift": row["lift"],
        "stable": row["stable"],
    }
    with np.load(path.with_suffix(".npz")) as z:
        physics(row, z, r)
        assert (
            frozen(z["initial"]) == row["init"]
            and frozen(z["states"][0]) == row["start"]
        )
        assert (row["first_predicate_ms"] is None) == (first < 0)
        assert not row["success"] or first > 0
        assert first < 0 or abs(z["trace"][first - 1, 5] / 1e6 - r["first_ms"]) <= 0.001
        if row["who"] != "pi":
            signals(row, z, r, heads[row["who"]])
        else:
            assert row["mode"] == "pi" and row["chunk"] == 5
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--audit", type=Path, default=Path("audit"))
    p.add_argument("--q", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--ora", type=Path, default=Path("ora_plain/smooth.npz"))
    a = p.parse_args()
    heads = {"qwen": Axis(a.q), "ora": Axis(a.ora)}
    book = records()
    rows = [
        one(f, a.audit, heads, book)
        for src in a.sources
        for f in sorted(src.rglob("*.json"))
    ]
    assert rows and len(rows) == len(
        {(r["who"], r["mode"], r["family"], r["case"]) for r in rows}
    )
    a.out.write_bytes(
        gzip.compress(
            json.dumps(
                rows, allow_nan=False, sort_keys=True, separators=(",", ":")
            ).encode(),
            mtime=0,
        )
    )
    print(len(rows), a.out)
