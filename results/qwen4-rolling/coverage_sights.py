"""Isolate the effects of the depicted arm, the target objects, and remaining objects.
No change to the actual start or actions from before the branch.
"""

import argparse
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_swap import directory, modified
from coverage_words import matched, move, predict

TAGS = (
    "held",
    "others",
    "targets",
    "all_objects",
    "arm",
    "arm_others",
    "arm_targets",
    "all",
    "external",
    "wrist",
    "last",
    "tiles",
)


def pictures(c):
    from PIL import Image

    from contact import free_joints
    from coverage_colors import linear
    from tail_goals import finger_contact, restore, touches
    from world import initialize, make_env, state, views

    linear()
    env = task = None
    root = c / "sights"
    root.mkdir(exist_ok=True)
    try:
        for r, ref in sorted(matched(c), key=lambda pair: pair[0]["task"]):
            folder = root / r["tag"]
            if (folder / "scene.json").exists():
                continue
            folder.mkdir(exist_ok=True)
            if r["task"] != task:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, True)
            pics = []
            for job in (r, ref):
                with np.load(
                    c / f"place_in/{job['i']:03d}.npz", allow_pickle=False
                ) as z:
                    pics.append(z["image"])
            joints = free_joints(env)
            locs = [joints[x + "_joint0"] for x in r["names"]]
            assert sorted(q.start for q in joints.values()) == list(range(10, 59, 7))
            assert env.sim.model.nq == 58
            initial = {}
            for role, sl in joints.items():
                initial[role] = 2 if sl.start in [k.start for k in locs] else 1
            info = []
            pose = []
            full = {}
            for k in range(8):
                base = pics[0].copy()
                if k & 4:
                    base[1:10] = pics[1][1:10]
                for role, flag in initial.items():
                    start = joints[role].start
                    if k & flag:
                        base[start : start + 7] = pics[1][start : start + 7]
                if k == 7:
                    assert np.array_equal(base[1:59], pics[1][1:59])
                both = []
                for f in (0, 1):
                    pic = modified(base, locs, f)
                    obs = initialize(env, pic)
                    hand = state(obs)
                    rgb = views(obs)[::-1].copy()
                    if k in (0, 7):
                        src = directory(c, r if k == 0 else ref)
                        with Image.open(src / f"{f}.png") as im:
                            assert np.array_equal(rgb, np.asarray(im)), (r["tag"], k, f)
                        full[k, f] = rgb
                        if not f:
                            pose.append(hand)
                    Image.fromarray(rgb).save(folder / f"{k}_{f}.png")
                    restore(env, pic)
                    contacts = {
                        x.removesuffix("_joint0"): touches(
                            env, x.removesuffix("_joint0")
                        )
                        for x in joints
                    }
                    both.append(
                        {
                            "target_contact": any(
                                contacts[name] - {"floor"} for name in r["names"]
                            ),
                            "hand_contact": any(
                                finger_contact(g) for g in contacts.values()
                            ),
                            "object_pairs": sum(
                                len([m for m in adj if m.endswith("_main")])
                                for adj in contacts.values()
                            )
                            // 2,
                        }
                    )
                info.append(both)
            for f in (0, 1):
                a, b = full[0, f], full[7, f]
                for k, imgs in enumerate(((b, a), (a, b)), start=8):
                    rgb = np.concatenate((imgs[0][:, :200], imgs[1][:, 200:]), axis=1)
                    Image.fromarray(rgb).save(folder / f"{k}_{f}.png")
            gap = round(float(np.linalg.norm((pose[0] - pose[1])[:3]) * 1000), 5)
            save(folder / "scene.json", {"contacts": info, "hand_mm": gap})
            print(r["tag"], gap, flush=True)
    finally:
        if env is not None:
            env.close()


def encode(a):
    import hashlib

    from grip_query import Observe, picture

    c = a.root
    session = Observe(a.model, a.capture)
    items = read(c / "names_in/items.json")
    try:
        cache = {}
        for r, ref in matched(c):
            tag = r["tag"]
            q = c / "sights"
            dest = q / (tag + ".npy")
            if dest.exists():
                continue
            holder = np.empty((len(TAGS), 2, 2, 9, 2048), dtype=np.float32)
            models = np.load(c / f"words/{tag}.npy", allow_pickle=False)[[3, 5]]
            words = items[ref["i"]]
            for k in (0, 7, 1, 2, 3, 4, 5, 6, 8, 9):
                for f, b in np.ndindex(2, 2):
                    old = words["initial"]
                    new = words["original"][ref["ids"][b]]
                    pic = q / tag / f"{k}_{f}.png"
                    ident = (hashlib.sha256(pic.read_bytes()).digest(), old, new)
                    if ident not in cache:
                        key = f"sight{tag}_{k}{f}{b}"
                        path = a.capture / (key + ".npy")
                        if not path.exists():
                            session.request(key, picture(pic), old, new)
                        cache[ident] = np.load(path, allow_pickle=False)
                    holder[k, f, b] = cache[ident]
            assert np.array_equal(holder[[0, 7]], models)
            holder[10] = holder[0]
            holder[10, :, :, 0] = holder[7, :, :, 0]
            holder[11] = holder[7]
            holder[11, :, :, 0] = holder[0, :, :, 0]
            assert np.isfinite(holder).all()
            with dest.open("xb") as fd:
                np.save(fd, holder, allow_pickle=False)
            print(tag, len(cache), flush=True)
    finally:
        session.s.close()


def compact(c):
    out = []
    for r, ref in matched(c):
        tag = r["tag"]
        q = c / "sights"
        z = np.load(q / (tag + ".npy"), allow_pickle=False)
        assert np.array_equal(
            z[[0, 7]], np.load(c / f"words/{tag}.npy", allow_pickle=False)[[3, 5]]
        )
        assert np.array_equal(z[[0, 7], :, :, 0], z[[11, 10], :, :, 0])
        assert np.array_equal(z[[0, 7], :, :, 1:], z[[10, 11], :, :, 1:])
        matches = (z[:10] == z[7:8]).all(axis=(1, 2, 3, 4))
        result = read(q / (tag + ".json"))
        out.append(
            {
                "i": r["i"],
                "slot": r["m"],
                "equal": matches.tolist(),
                **read(q / tag / "scene.json"),
                **result,
            }
        )
    return {"tags": TAGS, "rows": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pictures", "encode", "predict", "move"))
    for k in ("root", "model", "capture"):
        p.add_argument("--" + k, type=Path, required=k == "root")
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.count:
        raise ValueError("Invalid run")
    if a.mode == "pictures":
        pictures(a.root)
    elif a.mode == "encode":
        encode(a)
    elif a.mode == "predict":
        predict(a.root, TAGS, "sights")
    else:
        move(a, TAGS, "sights")
