"""Trace the photographed instant of each multibranch fork. Simulator metadata is evaluation-only."""

import argparse
import hashlib
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from coverage_cases import read, save
from coverage_names import PAIRS

ALIASES = {
    "barbecue sauce": "bbq_sauce",
    "soup can": "alphabet_soup",
    "pudding": "chocolate_pudding",
}


def lookup(word):
    return ALIASES.get(word, word.replace(" ", "_")) + "_1"


def collect(a):
    import io
    import json

    import h5py

    from coverage_prompt import original
    from extract import STEP, get_frame, load, pairs, utterances
    from selection import split

    s = a.session
    index = pairs.load_index("manifest.json", pairs.MANIFEST_HASH, s / "changed")
    shards = pairs.load_index("shards.json", pairs.SHARDS_HASH, s / "changed")["shards"]
    names = read(a.root / "names_in/items.json")
    with np.load(a.root / "names_in/data.npz", allow_pickle=False) as f:
        xx, yy, age = [f[k] for k in ("local", "y", "age")]
    ref = {}
    for p in (s / "prepared").glob("train-*/targets/*.npz"):
        with np.load(p, allow_pickle=False) as f:
            key = (str(f["task"]), int(f["demo"]))
            ref[key] = split(*key)
    groups = defaultdict(list)
    for q in index["pairs"]:
        if q["paradigm"] == "multibranch_switch":
            groups[hashlib.sha256(q["family_id"].encode()).hexdigest()[:24]].append(q)
    d = a.root / "place_in"
    aux = a.root / "before_turn"
    (aux if a.history else d).mkdir(exist_ok=True)
    records = []
    for shard in shards[6:12]:
        available = shard["episode_ids"]
        path = a.shards / Path(shard["path"]).name
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == shard["sha256"]
        with tarfile.open(path, mode="r:") as tf:
            for src in sorted(
                (s / "changed" / shard["id"] / "targets").glob("*_01.npz")
            ):
                with np.load(src, allow_pickle=False) as f:
                    key = (str(f["task"]), int(f["demo"]))
                    if not key[0].startswith("libero_object/") or ref.get(key) == "dev":
                        continue
                    dis = int(f["offset"])
                family = groups[src.stem.split("_")[0]]
                assert len(family) == 3 and all(
                    q["branches"]["intervention"] in available for q in family
                )
                i = len(records)
                name = names[i]
                assert name["offset"] == dis and name["source_type"] == ref.get(
                    key, "absent"
                )
                item = {
                    "i": i,
                    "task": key[0],
                    "objects": [lookup(z[0]) for z in name["goals"]],
                    "initial": lookup(original(name)),
                    "checks": [],
                }
                sim = {}
                actual = {}
                for k, p in enumerate(family):
                    obj = load(tf, p["branches"]["intervention"])
                    j = p["fork"]["physics_fork_tick"] + dis
                    outcome = obj["meta"]["outcome"]
                    labels = [r["predicate"][1] for r in outcome["goal_predicates"]]
                    file = (
                        "episodes/" + p["branches"]["intervention"] + "/trajectory.h5"
                    )
                    with h5py.File(io.BytesIO(tf.extractfile(file).read()), "r") as h:
                        held = [
                            json.loads(x)
                            for x in h["ground_truth/held_objects_json"][:]
                        ]
                    before = {o for x in held[:j] for o in x}
                    after = {o for x in held[j:] for o in x}
                    item["checks"].append(
                        {
                            "first_only": before == {item["initial"]},
                            "new_only": after == {item["objects"][k]},
                            "basket": name["goals"][k][1] == "in the basket",
                            "original_goal": labels == [item["initial"]],
                            "native": bool(outcome["task_complete"]),
                        }
                    )
                    assert (
                        obj["meta"]["task_key"],
                        obj["meta"]["scene"]["demo_id"],
                    ) == key
                    stamp, im = get_frame(obj, j)
                    assert np.isclose(age[i], (j - stamp) / 10)
                    assert utterances(obj["meta"], j * STEP) == [
                        name["initial"],
                        name["original"][k],
                    ]
                    with Image.open(a.root / f"names_in/{i:03d}.png") as saved:
                        assert np.array_equal(np.hstack(im), np.asarray(saved))
                    assert np.array_equal(
                        obj["a"][j : j + 10].astype("float32"), yy[i, k]
                    )
                    assert np.array_equal(obj["state"][j].astype("float32"), xx[i, :9])
                    if k == 0:
                        sim["image"] = obj["sim"][stamp]
                        sim["start"] = obj["sim"][j]
                        item["age"] = j - stamp
                    assert np.array_equal(
                        sim["image"], obj["sim"][stamp]
                    ) and np.array_equal(sim["start"], obj["sim"][j])
                    # Audit only. No later position or command can be used to construct auxiliary input.
                    sim[f"audit{k}"] = obj["sim"][j:]
                    if a.history:
                        if not k:
                            actual["pre"] = obj["past"][j - 10 : j]
                            assert actual["pre"].shape == (10, 7)
                        assert np.array_equal(actual["pre"], obj["past"][j - 10 : j])
                        actual[f"actual{k}"] = obj["past"][j : j + 10]
                        assert actual[f"actual{k}"].shape == (10, 7)
                if a.history:
                    with np.load(d / f"{i:03d}.npz", allow_pickle=False) as old:
                        assert all(np.array_equal(old[k], v) for k, v in sim.items())
                    with (aux / f"{i:03d}.npz").open("xb") as dst:
                        np.savez_compressed(dst, **actual)
                else:
                    np.savez_compressed(d / f"{i:03d}.npz", **sim)
                records.append(item)
        print(shard["id"], len(records), flush=True)
    assert len(records) == 30
    if a.history:
        assert read(d / "index.json") == records
    else:
        save(d / "index.json", records)


def audit(a):
    from contact import free_joints
    from tail_goals import finger_contact, restore, touches
    from world import make_env

    c = a.root
    rows = read(c / "place_in/index.json")
    env = current = None
    try:
        for row in sorted(rows, key=lambda v: v["task"]):
            if row["task"] != current:
                if env is not None:
                    env.close()
                current = row["task"]
                env = make_env(current, 10, False)
            with np.load(c / f"place_in/{row['i']:03d}.npz", allow_pickle=False) as f:
                for b, ch in enumerate(row["checks"]):
                    obj = row["objects"][b]
                    path = f[f"audit{b}"][-5:]
                    joint = free_joints(env)[obj + "_joint0"]
                    mm = np.linalg.norm(path[:, joint] - path[-1, joint], axis=1)
                    support = 0
                    touching = False
                    for state in path:
                        restore(env, state)
                        near = touches(env, obj)
                        touching |= bool(finger_contact(near))
                        inside = bool(
                            env.env._eval_predicate(
                                ["in", obj, "basket_1_contain_region"]
                            )
                        )
                        support += int(
                            (inside and "basket_1_main" in near)
                            if ch["basket"]
                            else (not inside and "floor" in near)
                        )
                    ch["end_region"] = bool(
                        not touching and mm.max() <= 0.01 and support >= 4
                    )
    finally:
        if env is not None:
            env.close()
    save(c / "places/goals.json", [v["checks"] for v in rows])


def project(a):
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix,
        project_points_from_world_to_camera,
    )

    from contact import free_joints
    from coverage_colors import linear
    from tail_goals import restore
    from world import initialize, make_env, views

    linear()
    c = a.root
    dest = c / "places"
    dest.mkdir(exist_ok=True)
    entries = read(c / "place_in/index.json")
    result = {}
    current = env = None
    try:
        for item in sorted(entries, key=lambda x: x["task"]):
            i = item["i"]
            if item["task"] != current:
                if env is not None:
                    env.close()
                current = item["task"]
                env = make_env(current, 10, True)
            with np.load(c / f"place_in/{i:03d}.npz", allow_pickle=False) as z:
                obs = initialize(env, z["image"])
                img = views(obs)[::-1]
                with Image.open(c / f"names_in/{i:03d}.png") as saved:
                    mae = float(np.abs(img.astype(float) - np.asarray(saved)).mean())
                targets = item["objects"]
                joints = free_joints(env)

                def positions(state, targets=targets, joints=joints):
                    return np.stack([state[joints[obj + "_joint0"]] for obj in targets])

                xyz = positions(z["image"])
                now = positions(z["start"])
                cam = get_camera_transform_matrix(env.sim, "agentview", 200, 200)
                xy, at = [
                    project_points_from_world_to_camera(p, cam, 200, 200)[:, ::-1]
                    for p in (xyz, now)
                ]
                assert (xy > 0).all() and (xy < 199).all()
                raised = []
                for k, obj in enumerate(targets):
                    path = z[f"audit{k}"]
                    assert np.array_equal(path[0], z["start"])
                    loc = path[:, joints[obj + "_joint0"]]
                    raised.append(float(np.max(loc[:, 2]) - loc[0, 2]))
                restore(env, z["image"])
                seg = env.sim.render(
                    camera_name="agentview", width=200, height=200, segmentation=True
                )[::-1]
                model = env.sim.model
                geom = np.array([model.body_id2name(n) for n in model.geom_bodyid])
                pixels = []
                masks = []
                for obj in targets:
                    ids = np.flatnonzero(geom == obj + "_main")
                    assert len(ids)
                    mask = (seg[:, :, 0] == 5) & np.isin(seg[:, :, 1], ids)
                    pixels.append(int(mask.sum()))
                    masks.append(mask)
                diagnostic = img[:, :200].copy()
                for k, mask in enumerate(masks):
                    diagnostic[mask] = 0.5 * diagnostic[mask] + 0.5 * np.eye(3)[k] * 255
                Image.fromarray(diagnostic).save(dest / f"{i:03d}.png")
                result[i] = {
                    "i": i,
                    "xyz": xyz.tolist(),
                    "pixels": pixels,
                    "xy": xy.tolist(),
                    "at": at.tolist(),
                    "age": item["age"],
                    "mae": mae,
                    "drift_mm": float(1000 * np.max(np.linalg.norm(xyz - now, axis=1))),
                    "raised": raised,
                }
                print(i, round(mae, 2), pixels, np.round(raised, 3), flush=True)
    finally:
        if env is not None:
            env.close()
    rows = [result[i] for i in range(30)]
    for r in rows:
        for u, v in PAIRS:
            d = np.subtract(r["xy"][u], r["xy"][v])
            j = np.argmax(abs(d))
            diff = np.subtract(r["at"][u], r["at"][v])
            assert d[j] * diff[j] > 0
    save(dest / "points.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--session", type=Path)
    p.add_argument("--shards", type=Path)
    p.add_argument("--project", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--history", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    (audit if a.audit else project if a.project else collect)(a)
