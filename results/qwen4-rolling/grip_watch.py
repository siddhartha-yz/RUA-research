"""Reproduce the exact camera input at the policy's first opening and ask independent
questions. The language probe never sees future state, control values or event labels.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from grip_grid import NAMES


def read(p):
    return json.loads(p.read_text())


def snap(env, row, folder, prefix, stem, out):
    from tail_goals import finger_contact, restore, touches
    from world import initialize, state, views

    f = read(folder / "complete.json")
    t = f["first_open"]
    if t is None:
        return {"open": None}
    with np.load(folder / "policy.npz", allow_pickle=False) as z:
        poses, digests, cmd = z["states"], z["digests"], z["actions"]
    with np.load(folder / "sim.npz", allow_pickle=False) as z:
        motion = z["motion"]
    env.seed(2026)
    env.reset()
    with np.load(folder.parent / "init.npz", allow_pickle=False) as z:
        obs = initialize(env, z["sim"][-1], z["pre_actions"][-10:])
    assert np.flatnonzero(cmd[:, 6] < 0)[0] == t
    for k in range(t + 1):
        image = views(obs)[::-1].copy()
        assert np.array_equal(state(obs), poses[k]), (stem, k, "pose")
        assert hashlib.sha256(image.tobytes()).hexdigest() == digests[k], (
            stem,
            k,
            "RGB",
        )
        assert np.array_equal(env.get_sim_state(), motion[k * 5]), (stem, k, "state")
        if k < t:
            obs, *_ = env.step(cmd[k].astype(float).copy())
    obj = row["object"]
    held = bool(finger_contact(touches(env, obj)))
    Image.fromarray(image).save(out / (stem + ".png"), compress_level=1)
    h = np.load(prefix, allow_pickle=False)
    assert h.shape == (9, 2048)
    with np.load(folder / "policy.npz", allow_pickle=False) as z:
        assert np.array_equal(z["last"][t], h[0])
    np.save(out / (stem + ".npy"), h, allow_pickle=False)
    # Future contact checks are retained only for scoring, never passed to the model.
    loc = []
    contacts = []
    for k, p in enumerate(motion[5 * t : 5 * t + 51]):
        restore(env, p)
        near = touches(env, obj)
        hand = finger_contact(near)
        if hand:
            contacts.append(k * 20)
        if k in [40, 45, 50]:
            inside = bool(
                env.env._eval_predicate(["in", obj, "basket_1_contain_region"])
            )
            loc.append(
                "other"
                if hand
                else "in"
                if inside and "basket_1_main" in near
                else "out"
                if not inside and "floor" in near
                else "other"
            )
    label = loc[0] if len(loc) == 3 and len(set(loc)) == 1 else "other"
    return {
        "open": t,
        "held": held,
        "land": label,
        "samples": loc,
        "last_touch_ms": max(contacts, default=None),
        "reclosed": bool((cmd[t + 1 : t + 11, 6] > 0).any()),
    }


def render(a):
    from world import make_env

    rows = [q for q in read(a.inp / "pairs.json") if q["suite"] == "libero_object"]
    a.samples.mkdir(parents=True, exist_ok=True)
    env = None
    task = None
    try:
        for r in sorted(rows, key=lambda r: (r["task"], r["i"])):
            i = r["i"]
            folder = a.grid / f"{i:03d}"
            if not all((folder / k / "complete.json").exists() for k in NAMES):
                assert a.partial
                continue
            if all((a.samples / f"w{i:03d}_{b}.json").exists() for b in range(4)):
                continue
            if r["task"] != task:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, True)
            for b, k in enumerate(NAMES):
                tag = f"w{i:03d}_{b}"
                record = a.samples / (tag + ".json")
                if record.exists():
                    continue
                d = folder / k
                t = read(d / "complete.json")["first_open"]
                prefix = a.capture / f"grid{i:03d}_{k}_{t or 0:03d}.npy"
                result = snap(env, r, d, prefix, tag, a.samples)
                with record.open("x") as f:
                    json.dump(result, f, allow_nan=False)
                print(
                    tag,
                    result["open"],
                    result.get("held"),
                    result.get("land"),
                    flush=True,
                )
    finally:
        if env is not None:
            env.close()


def ask(a):
    from grip_query import ASK, Client, picture
    from grip_study import unit

    start = time.monotonic()
    client = Client(a)
    try:
        for row in read(a.inp / "pairs.json"):
            if row["suite"] != "libero_object":
                continue
            i = row["i"]
            for b in range(4):
                tag = f"w{i:03d}_{b}"
                if not a.first <= i <= a.last:
                    continue
                path = a.samples / (tag + ".png")
                if not path.is_file():
                    assert read(a.samples / (tag + ".json"))["open"] is None
                    continue
                text = row["new"] if b % 2 else ""
                unit(client, tag, picture(path), row["initial"], text, ASK)
                assert np.array_equal(
                    np.load(a.samples / (tag + ".npy"), allow_pickle=False),
                    np.load(a.capture / (tag + "_raw.npy"), allow_pickle=False),
                )
                print(
                    tag,
                    len(client.seen),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    finally:
        client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["render", "ask"])
    for k in ("inp", "samples", "capture", "model", "out", "grid"):
        p.add_argument("--" + k, type=Path, required=k in ("inp", "samples", "capture"))
    p.add_argument("--partial", action="store_true")
    p.add_argument("--first", type=int, default=10)
    p.add_argument("--last", type=int, default=32)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    (render if a.job == "render" else ask)(a)
