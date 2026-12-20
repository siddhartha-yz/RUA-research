"""Replay the commands from each log in a fresh simulator. Save optional video frames after verification."""

import argparse
import json
from pathlib import Path

import numpy as np
from scene import NEUTRAL, SUITE_IDS, Table, frozen


def observer(sim, size, front=False):
    """Temporary spectator camera. Never used to create policy observations."""
    j = sim.model.camera_name2id("agentview")
    xyz = sim.data.cam_xpos[j].copy()
    basis = sim.data.cam_xmat[j].copy()
    fov = sim.model.cam_fovy[j]
    try:
        eye = np.array([-0.08, 0.78, 1.67] if front else [0.62, -0.30, 1.78])
        z = eye - np.array([-0.087, -0.105, 1.105] if front else [-0.058, -0.15, 1.06])
        z /= np.linalg.norm(z)
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        sim.data.cam_xpos[j] = eye
        sim.data.cam_xmat[j] = np.stack((x, y, z), axis=1).reshape(-1)
        sim.model.cam_fovy[j] = 39.0 if front else 45.0
        return sim.render(width=size, height=size, camera_name="agentview")
    finally:
        sim.data.cam_xpos[j] = xyz
        sim.data.cam_xmat[j] = basis
        sim.model.cam_fovy[j] = fov


def play(t, stem, after, frames, size, record_pixels=False, overview=False):
    r = json.loads(stem.with_suffix(".json").read_bytes())
    if "palette" in r:
        t.schedule(r["when"], r["pair"], r["palette"])
    z = np.load(stem.with_suffix(".npz"))
    init = z["initial"] if "initial" in z else z["init"]
    poses = z["states"]
    actions = z["actions"]
    flags = z["checks"]
    framesig = z.get("images")
    delta = []
    inputs = []
    if frames and record_pixels:
        from demos import pixels

        live = {int(x[0]): k for k, x in enumerate(z["calls"])}
        original_rgb = z.get("motor_rgb")
        turn = z.get("seen")
        if "palette" in r:
            assert original_rgb is not None and turn is not None
    obs = t.reset(init)
    if "start" in r:
        assert frozen(t.snapshot()) == r["start"]
    g = r.get("goal", r.get("y", r.get("request", 3)))
    assert len(poses) == len(actions) + 1 and len(actions) == r["steps"]
    if frames:
        frames.mkdir(parents=True, exist_ok=True)
        from PIL import Image
    for i in range(len(poses)):
        np.testing.assert_array_equal(t.snapshot(), poses[i])
        if framesig is not None and frames and i < len(actions):
            img = frozen(
                np.stack((obs["agentview_image"], obs["robot0_eye_in_hand_image"]))
            )
            if record_pixels:
                if i == 0:
                    assert img == framesig[i], (stem, i)
                if turn is not None and i in (0, r["when"]):
                    np.testing.assert_array_equal(
                        np.concatenate(pixels(obs), axis=1), turn[int(i > 0)]
                    )
                if img != framesig[i]:
                    delta.append(i)
                if i in live and original_rgb is not None:
                    diff = np.abs(
                        np.int16(pixels(obs)) - np.int16(original_rgb[live[i]])
                    )
                    if np.any(diff):
                        inputs.append([i, int((diff > 0).sum()), int(diff.max())])
            else:
                assert img == framesig[i], (stem, i)
        if frames:
            img = (
                observer(t.sim, size, front=overview == "front")
                if overview
                else t.sim.render(width=size, height=size, camera_name="agentview")
            )
            Image.fromarray(img[::-1].copy()).save(
                frames / f"{i:04d}.jpg", quality=94, subsampling=0
            )
        if i == len(actions):
            break
        obs, f = t.step(actions[i])
        np.testing.assert_array_equal(f, flags[i])
    assert t.end.tolist() == r["stable"]
    if "first" in r:
        assert t.first.tolist() == r["first"]
    pos = t.xyz()[int(g >= 3)]
    v = NEUTRAL.copy()
    v[-1] = actions[-1][-1]
    stable = []
    drift = []
    if r["success"]:
        for _ in range(after):
            _, bits = t.step(v)
            stable.append(int(bits[9 + g]))
            drift.append(np.linalg.norm(pos - t.xyz()[int(g >= 3)]))
    return {
        **(
            {
                "camera_differences": delta,
                "motor_differences": inputs if "motor_rgb" in z else None,
            }
            if record_pixels
            else {}
        ),
        "success": r["success"],
        "goal": g,
        "steps": len(actions),
        "verified": True,
        "more": len(stable),
        "still": sum(stable),
        "last": stable[-1] if stable else None,
        "max_drift_mm": round(max(drift) * 1000, 3) if drift else None,
    }


def run(a):
    rows = []
    for source in a.paths:
        if source.is_dir():
            rows.extend(
                sorted(
                    x.with_suffix("")
                    for x in source.rglob("*.json")
                    if x.with_suffix(".npz").exists()
                )
            )
        else:
            rows.append(source.with_suffix(""))
    if a.signal:
        from beacon import Signal

        t = Signal(a.movie)
    else:
        t = Table(a.movie)
    try:
        for i, stem in enumerate(rows):
            if i % a.workers != a.rank:
                continue
            assert not stem.is_absolute() and ".." not in stem.parts
            dest = a.out / stem
            rec = dest.with_suffix(".json")
            if rec.exists() and not a.redo:
                continue
            origin = json.loads(stem.with_suffix(".json").read_bytes()).get("origin", 8)
            if SUITE_IDS[t.origin] != origin:
                assert not a.signal
                t.close()
                t = Table(a.movie, origin)
            item = play(
                t,
                stem,
                a.after,
                dest if a.movie else None,
                a.size,
                a.record_pixels,
                a.overview,
            )
            rec.parent.mkdir(exist_ok=True, parents=True)
            rec.write_text(json.dumps(item, allow_nan=False))
            print(
                i,
                str(stem),
                item["success"],
                item["last"],
                item["max_drift_mm"],
                flush=True,
            )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--after", type=int, default=50)
    p.add_argument("--movie", action="store_true")
    p.add_argument(
        "--overview", action="store_true", help="Extra camera angle for the movie only."
    )
    p.add_argument("--signal", action="store_true")
    p.add_argument(
        "--record-pixels",
        action="store_true",
        help="Save rasterization differences on a streamed-camera movie. Both language model images and every physics step must still match.",
    )
    p.add_argument("--size", type=int, default=704)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
