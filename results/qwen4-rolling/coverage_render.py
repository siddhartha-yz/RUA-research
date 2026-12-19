"""Re-render the recorded simulation, with no policy calls or changes to object motion."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from contact import free_joints
from coverage_cases import read, save
from tail_goals import finger_contact, restore, touches
from world import make_env

SIZE = 640


def panel(env, a, row, arm):
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix,
        project_points_from_world_to_camera,
    )

    i = row["i"]
    stem = f"{i:03d}"
    assisted = any(word in arm for word in ("carry", "reach", "drop"))
    if arm in ("only8_past", "only8_pastserial", "only8_prefix"):
        folder, scores = "feedback", None
    elif arm in ("s2xyzreachgo", "s2otherreachgo"):
        folder, scores = "reach", "reached"
    elif arm == "fullviewgo":
        folder, scores = "route", "routed"
    elif arm == "moveticked0n2a0go":
        assert a.exchange and not a.origin and not a.wall
        folder, scores = "relocate", "relocate"
    elif arm in ("moveticked0n1a0go", "earlier0n1a1go"):
        assert a.prior and i == 24 and not a.origin and not a.wall and not a.exchange
        folder, scores = "prior", "prior"
    elif arm.startswith("check"):
        folder, scores = "confirm", "confirmed"
    elif arm in ("stopgo", "fixedgo", "secondsgo", "tickedgo"):
        folder, scores = "anchor", "anchored"
    elif arm == "renderedgo":
        folder, scores = "refresh", "refreshed"
    elif arm == "only8slowgo":
        folder, scores = "focus", "focused"
    elif arm == "demogo":
        folder, scores = "demos", "ref"
    elif assisted:
        folder, scores = "transfers", "helped"
    elif (
        arm == "s2go"
        and i < 100
        and (a.root / "archive" / stem / arm / "complete.json").exists()
    ):
        folder, scores = "archive", "old"
    else:
        folder, scores = "tracks", "checks"
    src = a.root / folder / stem / arm
    if a.exchange or a.prior:
        if a.prior:
            assert folder == "prior"
            root = a.root / (
                "relocate/024x1" if arm.startswith("move") else "history/024x1/keep"
            )
        else:
            assert arm in ("tickedgo", "moveticked0n2a0go")
            root = a.root / "relocate" / (stem + "x2")
        if folder in ("relocate", "prior"):
            src = root / arm
            raw = read(src / "position.json")
        else:
            raw = read(root / "repeatmoveticked0n2a0go/score.json")["original"]
        result = {
            "steps": 140,
            "first": {"outcome": raw["first"]},
            "second": {"outcome": "in" if raw["in"][0] else "out"},
            "success": raw["first"] == "out" and raw["in"][0],
            "contact_ms": [t for t in raw["touch_ms"][:1] if t is not None],
        }
    elif scores is not None:
        result = read(a.root / scores / f"{stem}_{arm}.json")
    else:
        assert not a.wall and not a.origin
        raw = read(src / "score.json")
        result = {
            "steps": raw["n"],
            "first": {"outcome": raw["first"]},
            "second": {"outcome": raw["second"]},
            "success": raw["success"],
            "contact_ms": [1] if raw["touch"] else [],
        }
    with np.load(src / "sim.npz", allow_pickle=False) as z:
        path = z["motion"]
        assert np.isclose(z["dt"], 0.02) and len(path) == 5 * result["steps"] + 1
    input_file = (
        root / "init.npz"
        if folder in ("relocate", "prior")
        else a.root / "input/pairs" / (stem + ".npz")
    )
    with np.load(input_file, allow_pickle=False) as z:
        assert np.array_equal(path[0], z["sim"][-1])
        if a.prior:
            past = z["sim"][:-1]
            assert len(past) == 10
    dest = a.out / f"{stem}_{arm}"
    dest.mkdir(exist_ok=True)
    info = {
        "id": i,
        "wall_frames": a.wall,
        "name": arm,
        "src": dest.name,
        "pair": [row["object"], row["target"]],
        "first": result["first"]["outcome"],
        "goal": result["second"]["outcome"],
        "success": result["success"],
        "forced": result.get("forced", 0),
        "full_steps": result.get("full_steps", result.get("forced", 0)),
        "partial": result.get("partial"),
        "ever": len(result["contact_ms"]) > 0,
        "wall": None,
    }
    if a.exchange:
        info["observed"] = raw
        info["pair"].append("chocolate_pudding_1")
    if a.prior:
        info["observed"] = raw
        info["pair"].append("orange_juice_1")
    if folder == "feedback":
        with (
            np.load(src / "sim.npz", allow_pickle=False) as q,
            np.load(a.root / f"demos/{stem}/demogo/sim.npz", allow_pickle=False) as z,
        ):
            delta = (
                np.linalg.norm(q["poses"][:, :3] - z["poses"][:, :3], axis=-1) * 1000
            )
        assert round(float(delta[10]), 5) == raw["at_1s_mm"]
        info["hand_mm"] = delta.round(5).tolist()
        info["exact_1s"] = raw["at_1s_mm"]
        info["target_raised"] = raw["raised"]
        info["gap_mm"] = raw["gap_mm"]
    elif folder != "demos":
        with np.load(src / "policy.npz", allow_pickle=False) as p:
            assert np.array_equal(
                p["actions"][info["forced"] :], p["predictions"][info["forced"] :]
            )
            t = p["ticks"]
            info["wall"] = (
                ((np.r_[t[:, 0], p["finish"]] - t[0, 0]) * 1e-9).round(9).tolist()
            )
            info["sent"] = ((t[:, 2] - t[0, 0]) * 1.0e-9).round(9).tolist()
            if not (a.exchange or a.prior):
                assert abs(info["wall"][-1] - result["wall_seconds"]) < 1.0e-6
    joints = [free_joints(env)[obj + "_joint0"] for obj in info["pair"]]
    if a.origin:
        with np.load(a.root / f"origins/{stem}.npz", allow_pickle=False) as z:
            assert np.allclose(path[0], z["state"][-1], rtol=0, atol=1e-9)
            home = z["state"][0, joints[0]]
        last = result["held_last_ms"] // 20
        info["separation_cm"] = round(
            float(100 * (path[last, joints[0]][2] - home[2])), 1
        )
    requested = None
    if folder == "confirm":
        from coverage_confirm import EXTRA

        w = int(arm[-3])
        assert 1 <= w <= 4
        requested = EXTRA[w - 1].replace(" ", "_") + "_1"
        alt = read(a.root / "alt_targets" / f"{stem}_{arm}.json")
        assert alt["inside"][0] == (info["goal"] == "in")
        info["requested"] = requested
        info["requested_hit"] = alt["hits"][w] > 0
        info["requested_in"] = alt["inside"][w]
        info["success"] = info["first"] == "out" and info["requested_in"]
    status = []
    frames = path[:: 5 if a.wall else 2]
    if a.prior:
        frames = np.concatenate((past, frames))
    for frame, state in enumerate(frames):
        restore(env, state)
        transform = get_camera_transform_matrix(env.sim, "agentview", SIZE, SIZE)
        points = np.array([state[k][:3] for k in joints])
        uv = project_points_from_world_to_camera(points, transform, SIZE, SIZE)
        flags = []
        for obj in info["pair"]:
            near = touches(env, obj)
            flags.append(
                {
                    "finger": bool(finger_contact(near)),
                    "floor": "floor" in near,
                    "inbasket": "basket_1_main" in near
                    and bool(
                        env.env._eval_predicate(["in", obj, "basket_1_contain_region"])
                    ),
                }
            )
        status.append({"xy": uv[:, ::-1].tolist(), "flags": flags})
        if requested is not None:
            loc = free_joints(env)[requested + "_joint0"]
            v = project_points_from_world_to_camera(
                state[loc][None, :], transform, SIZE, SIZE
            )
            status[-1]["requested_xy"] = v[0, ::-1].tolist()
        if a.origin:
            anchor = project_points_from_world_to_camera(
                home[None, :], transform, SIZE, SIZE
            )
            status[-1]["anchor"] = anchor[0, ::-1].tolist()
            status[-1]["gap_cm"] = round(
                float(np.linalg.norm(home[:2] - points[0, :2]) * 100), 1
            )
            assert status[-1]["anchor"] == status[0]["anchor"]
        file = dest / f"{frame:03d}.jpg"
        if not file.exists():
            pic = env.sim.render(width=SIZE, height=SIZE, camera_name="agentview")
            Image.fromarray(pic[::-1].copy()).save(file, quality=94, subsampling=0)
    info["state"] = status
    print(i, arm, len(status), info["success"], flush=True)
    return info


def main(a):
    if a.linear:
        from coverage_colors import linear

        linear()
    a.out.mkdir(exist_ok=True, parents=True)
    items = {r["i"]: r for r in read(a.root / "input/pairs.json")}
    manifest = []
    for i in a.ids:
        row = items[i]
        env = make_env(row["task"], 10, True)
        try:
            manifest.append([panel(env, a, row, arm) for arm in a.arms])
        finally:
            env.close()
    save(a.out / a.manifest, manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--ids", type=int, nargs="+", default=[114, 24])
    p.add_argument("--manifest", default="index.json")
    p.add_argument(
        "--prior",
        action="store_true",
        help="Include 10 history frames before the can and juice comparison",
    )
    p.add_argument(
        "--exchange",
        action="store_true",
        help="Compare tomato sauce and pudding before and after the exchange",
    )
    p.add_argument(
        "--linear", action="store_true", help="Replay with the linear PNG color setting"
    )
    p.add_argument(
        "--origin",
        action="store_true",
        help="Add distance to the object's original location. Requires coverage_return.py.",
    )
    p.add_argument(
        "--wall",
        action="store_true",
        help="Record all actual control ticks for 1x wall-time playback. Use a new directory.",
    )
    p.add_argument("--arms", nargs="+", default=["s2go", "repairgo", "demogo"])
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
