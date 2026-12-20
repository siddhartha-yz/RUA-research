"""Post-hoc mechanical study. Replay the actual second grasp before perturbing only its carry.

The onset and release are identified from a completed trace. These branches use
future information. They are diagnostic, never test actions or training data.
"""

import argparse
from pathlib import Path

import numpy as np
from bag_eval import outcome
from bag_link import read
from bag_world import BASKET, Basket
from demos import store
from scene import NEUTRAL, frozen

# End-effector displacements in mm, relative to the original hand path.
POINTS = {
    "id": (0, 0),
    "se": (18, -18),
    "nw": (-18, 18),
    "ne": (18, 18),
    "sw": (-18, -18),
    "e": (25, 0),
    "s": (0, -25),
    "wide": (30, -30),
}


def support(t, a, b):
    k = t.moving[b] + "_main"
    earlier = t.moving[a] + "_main"
    pair = bottom = finger = False
    for c in t.sim.data.contact:
        if c.efc_address < 0:
            continue
        ja, jb = t.geoms[c.geom1], t.geoms[c.geom2]
        if k not in (ja, jb):
            continue
        other = ja if jb == k else jb
        pair |= other == earlier
        bottom |= other == "basket_1_main"
        finger |= "finger" in other or "gripper" in other
    return pair, bottom, finger


def check_position(t, j):
    env = t.environment.env
    region = env.object_sites_dict[BASKET]
    center = t.sim.data.get_site_xpos(BASKET)
    side = np.abs(t.sim.data.get_site_xmat(BASKET) @ region.size)
    low = center - side
    low[2] -= 0.010
    x = t.sim.data.body_xpos[env.obj_body_id[t.moving[j]]]
    delta = np.minimum(x - low, center + side - x)
    assert bool((delta > 0).all()) == bool(t.hits[j])
    return (delta * 1000).round(3).tolist()


def phase(row, check, u):
    a, b = row["targets"]
    p = row["end"][a]
    if p <= 0:
        return "first", 0, 0
    lifted = np.flatnonzero(check[:, 7 + b])
    if not len(lifted) or lifted[0] + 1 <= p:
        return "second", 0, 0
    start = int(lifted[0] + 1)
    after = np.flatnonzero(u[start:, 6] <= 0)
    if not len(after) or after[0] < 10:
        return "open", 0, 0
    return "ready", start, int(after[0]) + start


def run_branch(t, c, src, hand, off):
    z = src
    a, b = c["targets"]
    u = z["actions"]
    reason, start, drop = phase(c, z["checks"], u)
    if off != "id" and reason != "ready":
        return None, None
    shift = np.array([*POINTS[off], 0.0]) / 1000.0
    obs = t.reset(z["init"])
    assert frozen(t.snapshot()) == c["start"]
    poses = [t.snapshot()]
    cmds, checks = [], []
    contact = []
    action_at_open = None
    first_change = None
    before = []
    for i, base in enumerate(u):
        x = np.asarray(obs["robot0_eef_pos"], dtype=float).copy()
        if off == "id":
            hand.append(x)
        if i == drop and reason == "ready":
            action_at_open = (x - hand[i]) * 1000
        edit = off != "id" and start <= i < drop + 18
        v = base.astype(float).copy()
        if edit:
            tau = np.clip((i + 1 - start) / max(10, drop - start - 7), 0, 1)
            target = hand[i] + shift * tau * tau * (3 - 2 * tau)
            v[:3] = np.clip(v[:3] + 35 * (target - x), -1, 1)
        if first_change is None and not np.array_equal(v, base):
            first_change = i
        if i < start or off == "id":
            np.testing.assert_array_equal(poses[-1], z["states"][i])
            np.testing.assert_array_equal(v, base)
        obs, flags = t.step(v)
        poses.append(t.snapshot())
        if off == "id" or i < start:
            np.testing.assert_array_equal(poses[-1], z["states"][i + 1])
            np.testing.assert_array_equal(flags, z["checks"][i])
        if reason == "ready" and i >= start:
            contact.append(support(t, a, b))
        if reason == "ready" and i == drop - 1:
            before = [check_position(t, k) for k in (a, b)]
        cmds.append(v)
        checks.append(flags)
        if t.done([a, b]):
            break
    r = outcome(t, [a, b])
    n = t.n
    if off == "id":
        assert n == len(u) and first_change is None
        for k in ("success", "end", "first", "lift", "ordered"):
            assert c[k] == r[k]
    else:
        assert first_change == start and n >= start
        np.testing.assert_array_equal(np.stack(cmds)[:start], u[:start])
        np.testing.assert_array_equal(poses[: start + 1], z["states"][: start + 1])
    signed = check_position(t, b)
    last = support(t, a, b)
    stable = []
    if r["success"]:
        v = NEUTRAL.copy()
        v[-1] = cmds[-1][6]
        for _ in range(50):
            t.step(v)
            stable.append(t.done([a, b]))
    r.update(
        variant=off,
        case=c["layout"],
        label=c["label"],
        pair=c["pair"],
        initial=c["initial"],
        start=c["start"],
        begin=0,
        alpha=[],
        eligible=reason,
        edit=start,
        opening=drop,
        original_steps=len(u),
        changed=first_change,
        common=frozen(poses[: start + 1])[:16],
        hand_delta=action_at_open.round(3).tolist()
        if action_at_open is not None
        else None,
        clearance_open=before,
        clearance_final=signed,
        contact_end=last,
        touched_partner=sum(v[0] for v in contact),
        held=sum(stable),
    )
    return r, {"init": z["init"], "states": poses, "actions": cmds, "checks": checks}


def go(a):
    table = Basket(False)
    try:
        for j, f in enumerate(sorted(a.source.glob("*/*.json"))):
            if j % a.workers != a.rank or not a.start <= int(f.parent.name) < a.end:
                continue
            c = read(f)
            ref = read(Path("baudit") / f)
            assert (
                c["mode"] == "target"
                and ref["verified"]
                and ref["success"] == c["success"]
            )
            name = Path(f.parent.name) / f.stem
            with np.load(f.with_suffix(".npz")) as z:
                raw = {k: z[k] for k in ("actions", "states", "checks", "init")}
            hand = []
            for m in POINTS:
                dst = a.out / m / name
                if m != "id" and dst.with_suffix(".json").exists():
                    continue
                r, d = run_branch(table, c, raw, hand, m)
                if r is not None:
                    if dst.with_suffix(".json").exists():
                        assert read(dst) == r
                    else:
                        store(dst, r, d)
                    print(
                        j,
                        c["label"],
                        m,
                        r["eligible"],
                        r["success"],
                        r["clearance_final"],
                        flush=True,
                    )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=24000)
    p.add_argument("--end", type=int, default=24048)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    go(p.parse_args())
