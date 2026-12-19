"""Read only completed episodes. Do not send contact predicates to the policy."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from contact import free_joints
from tail_goals import finger_contact, restore, touches
from world import make_env

NAMES = ("keep", "baseline", "read_10_old", "read_10")

WORD_NAMES = ("back", "backthen", "floor", "floorthen")
UNIFORM = ("inside", "outside", "compact")


def read(path):
    return json.loads(path.read_text())


def physical(env, obj, path):
    # Last five samples at 100 ms intervals, across the final 0.4 seconds.
    assert len(path) in (61, 111, 121, 131, 141)
    q = free_joints(env)[obj + "_joint0"]
    pos = path[-5:, q]
    drift = float(1000 * np.linalg.norm(pos - pos[-1], axis=1).max())
    held = []
    inside = []
    basket = []
    ground = []
    for p in path[-5:]:
        restore(env, p)
        contact = touches(env, obj)
        held.append(bool(finger_contact(contact)))
        inside.append(
            bool(env.env._eval_predicate(["in", obj, "basket_1_contain_region"]))
        )
        basket.append("basket_1_main" in contact)
        ground.append("floor" in contact)
    safe = max(held) == 0 and drift <= 10
    nin = sum(a and b for a, b in zip(inside, basket, strict=True))
    nout = sum(not a and b for a, b in zip(inside, ground, strict=True))
    label = "in" if safe and nin >= 4 else "out" if safe and nout >= 4 else "other"
    return {
        "outcome": label,
        "touch": sum(held),
        "on_basket_inside": nin,
        "on_floor_outside": nout,
        "drift_mm": round(drift, 6),
        "moved_mm": round(
            1000 * float(np.linalg.norm((path[-1, q] - path[0, q])[:2])), 3
        ),
    }


def case(env, row, folder, names=NAMES):
    result = {}
    start = None
    bytext = {}
    for idx, name in enumerate(names):
        d = folder / name
        record = read(d / "complete.json")
        assert record["n"] == 60 and record["name"] == name
        with np.load(d / "sim.npz", allow_pickle=False) as q:
            traj = q["motion"]
            assert len(traj) == 301 and np.isclose(float(q["dt"]), 0.02)
            if start is None:
                start = traj[0].copy()
            assert np.array_equal(start, traj[0])
            restore(env, traj[0])
            assert finger_contact(touches(env, row["object"]))
            label = physical(env, row["object"], traj[::5])
        with np.load(d / "policy.npz", allow_pickle=False) as z:
            cmd = z["actions"]
            assert cmd.shape == (60, 7) and np.array_equal(cmd, z["predictions"])
            assert np.isfinite(cmd).all()
            # There is no substituted command at the first tick. Pixels and
            # poses must still be identical immediately after executing it.
            proof = [cmd[0], z["states"][:2], z["digests"][:2], z["last"][:2], traj[:6]]
            if names != NAMES:
                # All four texts differ. Compare only observations before acting.
                initial = [z["states"][0], z["digests"][0]]
                if not idx:
                    bytext[0] = initial
                assert all(
                    np.array_equal(a, b)
                    for a, b in zip(initial, bytext[0], strict=True)
                )
            elif idx < 2:
                bytext[idx] = proof
            else:
                assert all(
                    np.array_equal(a, b)
                    for a, b in zip(proof, bytext[idx - 2], strict=True)
                )
            times = z["ticks"]
            assert times.shape == (60, 3) and np.all(np.diff(times.ravel()) >= 0)
            lat = np.round((times[:, 2] - times[:, 0]) * 1e-3).astype(int)
            assert (
                abs((int(z["finish"]) - times[0, 0]) * 1e-9 - record["seconds"]) < 1e-6
            )
            ix = np.flatnonzero(cmd[:, 6] < 0)
            assert (int(ix[0]) if len(ix) else None) == record["first_open"]
            result[name] = {
                **label,
                "first_open": record["first_open"],
                "elapsed_ms": round(record["seconds"] * 1000, 3),
                "send_us": lat.tolist(),
            }
    return result


def second_object(env, row, root):
    """After control, check the object named in the second part of each request."""
    matches = re.findall(
        r"\b(?:butter|cream cheese|ketchup|soup can|tomato sauce)\b", row["new"].lower()
    )
    name = matches[-1]
    target = ("alphabet_soup" if name == "soup can" else name.replace(" ", "_")) + "_1"
    assert target != row["object"] and target + "_joint0" in free_joints(env)
    start = None
    entries = {}
    for group, arm in [
        ("grid", "baseline"),
        ("words", "backthen"),
        ("words", "floorthen"),
        ("uniform", "compact"),
        ("variant", "shortthen"),
    ]:
        d = root / group / f"{row['i']:03d}" / arm
        record = read(d / "complete.json")
        assert record["n"] == 60 and record["name"] == arm
        with np.load(d / "sim.npz", allow_pickle=False) as q:
            traj = q["motion"]
            assert len(traj) == 301 and np.isclose(float(q["dt"]), 0.02)
        if start is None:
            start = traj[0].copy()
        assert np.array_equal(start, traj[0])
        hits = []
        on_floor = 0
        off_floor = 0
        first_held = None
        q = free_joints(env)[target + "_joint0"]
        for tick, state in enumerate(traj):
            restore(env, state)
            if not tick:
                assert finger_contact(touches(env, row["object"]))
                assert not env.env._eval_predicate(
                    ["in", target, "basket_1_contain_region"]
                )
            near = touches(env, target)
            on_floor += int("floor" in near)
            if finger_contact(near):
                if not hits:
                    first_held = bool(finger_contact(touches(env, row["object"])))
                hits.append(20 * tick)
                off_floor += int("floor" not in near)
        assert 0 not in hits
        stable = physical(env, target, traj[::5])["outcome"] == "in"
        entries[arm] = {
            "first_ms": hits[0] if hits else None,
            "count": len(hits),
            "original_contact_at_first": first_held,
            "on_floor": on_floor,
            "contact_off_floor": off_floor,
            "peak_mm": round(float((traj[:, q][:, 2] - traj[0, q][2]).max() * 1000), 3),
            "in_basket": stable,
        }
    return {"target": target, "entries": entries}


def main(a):
    rows = [v for v in read(a.inp / "pairs.json") if v["suite"] == "libero_object"]
    assert len(rows) == 23
    names = NAMES
    if a.words or a.second:
        rows = [
            r for r in rows if re.search(r"\b(back|return)\b", r["new"], re.IGNORECASE)
        ]
        assert len(rows) == 13
        names = WORD_NAMES
    elif a.uniform:
        names = UNIFORM
    env = None
    task = None
    out = {}
    try:
        for r in sorted(rows, key=lambda x: (x["task"], x["i"])):
            if a.variants:
                names = ("shortin", "plainfloor")
                if re.search(r"\b(back|return)\b", r["new"], re.IGNORECASE):
                    names += ("shortthen",)
            folder = a.grid / f"{r['i']:03d}"
            if not a.second and not all(
                (folder / n / "complete.json").is_file() for n in names
            ):
                if a.partial:
                    continue
                raise ValueError("Missing episode at index " + str(r["i"]))
            if task != r["task"]:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, False)
            if a.second:
                out[str(r["i"])] = second_object(env, r, a.grid)
                continue
            result = case(env, r, folder, names)
            print(r["i"], [x["outcome"] for x in result.values()], flush=True)
            out[str(r["i"])] = result
    finally:
        if env is not None:
            env.close()
    assert out and (a.partial or len(out) == len(rows))
    with a.out.open("x") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "grid", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    tasks = p.add_mutually_exclusive_group()
    tasks.add_argument("--words", action="store_true")
    tasks.add_argument("--uniform", action="store_true")
    tasks.add_argument("--variants", action="store_true")
    tasks.add_argument(
        "--second", action="store_true", help="use the step directory as --grid"
    )
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
