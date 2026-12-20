"""Inspect frozen-model rollouts and a separate, non-deployable set of post-grasp edits."""

import argparse
from pathlib import Path

import numpy as np
from bag_records import history
from bag_tasks import problems
from scene import frozen

from extract import read, save

PHYSICAL = ("id", "se", "nw", "ne", "sw", "e", "s", "wide")
ATTENTION = ("watch", "carry", "leak")


def phase(r, b, u):
    a, k = r["targets"]
    if r["end"][a] <= 0:
        return "first", 0, 0
    where = np.flatnonzero(b[:, 7 + k])
    if not len(where) or where[0] + 1 <= r["end"][a]:
        return "second", 0, 0
    start = int(where[0]) + 1
    opens = np.flatnonzero(u[start:, 6] <= 0)
    if not len(opens) or opens[0] < 10:
        return "open", 0, 0
    return "ready", start, start + int(opens[0])


def gait(d, r, z):
    raw = z["marks"]
    assert np.isfinite(raw).all()
    assert (np.diff(raw[:, 0]) > 0).all() and raw[0, 0] == 0
    assert np.max(raw[:, 0]) < d["ticks"]
    np.testing.assert_allclose(raw, r["alpha"], atol=0.0000006)
    mode = r["progress"]
    assert mode in ATTENTION
    a = b = 0.0
    changes = []
    for tick, weight, p in raw:
        if mode != "watch":
            v = min(p, b)
            a = max(a * (0.965 if mode == "leak" else 1.0), v if v >= 0.95 else 0.0)
            b = p
        assert 0 <= p <= weight <= 1 and abs(weight - max(a, p)) < 0.000004
        if weight > p:
            changes.append(int(tick))
    assert r["altered"] == (changes[0] if changes else None)
    d.update(affected=len(changes), mismatch=len(r["mismatch"]), onset=r["altered"])
    reason, start, stop = phase(r, z["checks"], z["actions"])
    d.update(eligible=reason, raised=start, opened=stop)
    if not stop:
        return
    mask = raw[:, 0] < stop
    t = raw[mask]
    score = t[-1]
    g = r["targets"][-1]

    def delta(j):
        p = z["states"][j, 10:66].reshape(-1, 7)
        return ((p[g, :3] - p[-1, :3]) * 1000).round(3).tolist()

    d.update(
        when=int(score[0]),
        weight=round(float(score[1]), 6),
        raw=round(float(score[2]), 6),
        prior=bool(np.any(np.minimum(t[:-1, 2], t[1:, 2]) >= 0.95)),
        opening_mm=delta(stop),
        final_mm=delta(-1),
    )


def branch(root, q, kind, src):
    base = "clear" if kind in PHYSICAL else "pCarry"
    rel = Path(base) / kind / str(q["layout"]) / str(q["pair"])
    r = read((root / rel).with_suffix(".json"))
    assert r["label"] == q["code"] == "".join(map(str, r["targets"]))
    assert r["pair"] == q["pair"]
    original, poses = src
    with np.load((root / rel).with_suffix(".npz")) as z:
        d = history(root, rel, z, r)
        u = z["actions"]
        s = z["states"]
        n = min(len(u), len(original))
        changes = np.flatnonzero(np.any(u[:n] != original[:n], axis=1))
        at = int(changes[0]) if len(changes) else None
        assert at == r["changed"]
        assert at is not None or len(u) == len(original)
        np.testing.assert_array_equal(
            poses[: (at if at is not None else n) + 1],
            s[: (at if at is not None else n) + 1],
        )
        d.update(
            id=q["layout"],
            layout=q["layout"],
            pair=q["pair"],
            code=q["code"],
            changed=at,
        )
        if at is None:
            np.testing.assert_array_equal(u, original)
            np.testing.assert_array_equal(s, poses)
        if kind in PHYSICAL:
            assert r["case"] == q["layout"] and r["variant"] == kind
            assert d["still"] == r["held"]
            reason, start, stop = phase(r, z["checks"], u)
            if kind == "id":
                assert (
                    r["eligible"] == reason
                    and r["edit"] == start
                    and r["opening"] == stop
                )
            else:
                assert r["eligible"] == "ready" and at == r["edit"]
            assert frozen(poses[: r["edit"] + 1])[:16] == r["common"]
            d.update(
                {
                    k: r[k]
                    for k in (
                        "edit",
                        "opening",
                        "eligible",
                        "hand_delta",
                        "clearance_open",
                        "clearance_final",
                        "contact_end",
                        "touched_partner",
                    )
                }
            )
        else:
            assert r["progress"] == kind and r["layout"] == q["layout"]
            gait(d, r, z)
            assert at is None or r["altered"] is not None and at > r["altered"]
            assert (
                frozen(poses[: (at if at is not None else n) + 1])[:16] == r["prefix"]
            )
        return d


def collect(root):
    results = {k: [] for k in (*PHYSICAL, *ATTENTION)}
    for request in problems("test", 8):
        rel = Path("bagideal/target") / str(request["layout"]) / str(request["pair"])
        r = read((root / rel).with_suffix(".json"))
        with np.load((root / rel).with_suffix(".npz")) as z:
            live = history(root, rel, z, r)
            src = z["actions"], z["states"]
        eligible = False
        for k, lst in results.items():
            if k in PHYSICAL and k != "id" and not eligible:
                continue
            out = branch(root, request, k, src)
            if k == "id":
                eligible = out["eligible"] == "ready"
            assert out["reset"] == live["reset"] and out["state"] == live["state"]
            if k in ("id", "watch"):
                assert all(out[x] == v for x, v in live.items())
            lst.append(out)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    args = p.parse_args()
    save(args.dest, collect(args.root))
