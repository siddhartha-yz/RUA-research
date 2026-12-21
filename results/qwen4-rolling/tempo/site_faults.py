"""Post-hoc physical diagnostics of the first 50 layouts. Zero control access."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from pro_world import OBJECT_ID, SITE_ID, Pro, records
from scene import PLATE
from site_views import indices

from extract import read


def measure(t, folder):
    r = read(folder.with_suffix(".json"))
    site = int(SITE_ID[r["goal"]])
    obj = int(OBJECT_ID[r["goal"]])
    handoff = r["handoff"]
    with np.load(folder.with_suffix(".npz")) as z:
        init, x, u, flags = z["initial"], z["states"], z["actions"], z["checks"]
    obs = t.reset(init)
    _bodies, sites = indices(t)
    d = t.sim.data
    table = d.site_xpos[sites].copy()
    orient = d.site_xmat[sites].reshape(3, 3, 3)
    target = table[site - 1] if site > 0 else t.snapshot()[t.joints[PLATE]]
    name = t.moving[obj] + "_main"

    def point(p):
        return np.round(np.asarray(p) * 1000, 1).tolist()

    info = {
        "target": point(target),
        "correct": int(np.argmax(r["signals"][-1]["value"][2:6])) == site,
        "at": handoff,
        "layout": r["case"],
        "success": r["success"],
        "axes": orient[site - 1].round(3).tolist() if site else None,
    }
    first = Counter()
    fingers = Counter()
    record = []
    for i, v in enumerate(u):
        np.testing.assert_array_equal(t.snapshot(), x[i])
        obs, b = t.step(v)
        np.testing.assert_array_equal(b, flags[i])
        if handoff is None or i < handoff:
            continue
        touches = set()
        digit = set()
        for c in d.contact:
            a, b = t.geoms[c.geom1], t.geoms[c.geom2]
            for f, g in ((a, b), (b, a)):
                gr = "finger" in g or "gripper" in g
                if f == name and not gr:
                    touches.add(str(g))
                if ("finger" in f or "gripper" in f) and g != name and not gr:
                    digit.add(str(g))
        first.update(sorted(touches))
        fingers.update(sorted(digit))
        record.append(
            (i, obs["robot0_eef_pos"].copy(), t.xyz()[obj], v.copy(), touches)
        )
    if record:
        i, h, o, a, c = zip(*record, strict=True)
        h, o, a = np.stack(h), np.stack(o), np.stack(a)
        delta = o[:, :2] - target[:2]
        closest = np.linalg.norm(delta, axis=-1)
        hit = next((k for k, z in enumerate(c) if z), None)
        release = next((k for k, z in enumerate(a[:, 6]) if z < 0), None)

        def at(k):
            if k is None:
                return None
            return [
                i[k],
                point(o[k]),
                point(h[k]),
                a[k].round(3).tolist(),
                sorted(c[k]),
            ]

        info.update(
            max_z=round(float(o[:, 2].max() * 1000), 1),
            first_contact=at(hit),
            closest=round(float(closest.min() * 1000), 1),
            release=at(release),
            end=at(-1),
            contacts=first,
            fingers=fingers,
            close=int(np.sum(a[:, 6] > 0)),
        )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--modes", nargs="+", default=["tracked", "world"])
    p.add_argument("--out", type=Path, default=Path("siteFaults"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    for j, k in enumerate([1, 2, 4, 8, 9]):
        if j % a.workers != a.rank:
            continue
        t = Pro(records()[f"swap/{k}"], render=False)
        try:
            data = {}
            for mode in a.modes:
                data[mode] = [
                    measure(t, a.src / mode / f"swap/{k}" / f"{i:03d}")
                    for i in range(10)
                ]
                print(k, mode, len(data[mode]), flush=True)
            (a.out / f"{k}.json").write_text(
                json.dumps(data, sort_keys=True, allow_nan=False) + "\n"
            )
        finally:
            t.close()
