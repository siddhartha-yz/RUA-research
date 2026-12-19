"""Post-hoc contact analysis of start 11. Only replay stored physics. No inference."""

import argparse
import json
from pathlib import Path

import numpy as np

from contact import free_joints
from reaction_measure import ALL
from tail_goals import BOWL, PLATE, evaluate, finger_contact, restore, touches
from world import make_env

VIEW = ("keep", "now", "two", "replay")


def run(a):
    out = {}
    if a.film:
        from PIL import Image

        a.film.mkdir(exist_ok=False, parents=True)
    env = make_env("libero_goal/t07", 10, bool(a.film))
    try:
        q = free_joints(env)[BOWL + "_joint0"]
        p = free_joints(env)[PLATE.removesuffix("_main") + "_joint0"]
        with np.load(a.folder / "011_keep.npz", allow_pickle=False) as z:
            initial = z["motion"][0].copy()
        for name in sorted(ALL | {"replay"}):
            render = a.film and name in a.views
            if render:
                folder = a.film / name
                folder.mkdir()
            src = (
                (a.replay / "011_replay_1.npz")
                if name == "replay"
                else a.folder / f"011_{name}.npz"
            )
            with np.load(src, allow_pickle=False) as f:
                motion = f["motion"]
                assert len(motion) == 501 and np.isclose(f["dt"], 0.02)
            assert np.allclose(motion[0], initial, atol=1e-9, rtol=0)
            label = evaluate(env, 11, motion[::5])
            results = []
            for j, state in enumerate(motion):
                restore(env, state)
                neighbors = touches(env, BOWL)
                d = float(np.linalg.norm((state[q] - state[p])[:2]) * 1000)
                results.append(
                    {
                        "ms": 20 * j,
                        "gap_xy_mm": round(d, 2),
                        "height_change_mm": round(
                            float(state[q][2] - motion[0, q][2]) * 1000, 2
                        ),
                        "hand": finger_contact(neighbors),
                        "plate": PLATE in neighbors,
                        "table": "table" in neighbors,
                        "original": bool(env.check_success()),
                    }
                )
                if render and not j % 2:
                    frame = env.sim.render(
                        width=612, height=612, camera_name="agentview"
                    )
                    Image.fromarray(frame[::-1]).save(
                        folder / f"{j // 2:04d}.jpg", quality=94, subsampling=0
                    )

            def active(key, samples=results):
                return [r["ms"] for r in samples if r[key]]

            grip, plate, old = (active(k) for k in ("hand", "plate", "original"))
            s = {
                "first_hand_ms": min(grip, default=None),
                "last_hand_ms": max(grip, default=None),
                "first_plate_ms": min(plate, default=None),
                "first_old_ms": min(old, default=None),
                "native": label["native"],
                "new": label["new"],
                "initial_gap_mm": results[0]["gap_xy_mm"],
                "end_gap_mm": results[-1]["gap_xy_mm"],
                "max_lift_mm": max(r["height_change_mm"] for r in results),
                "min_gap_mm": min(r["gap_xy_mm"] for r in results),
                "final_hand": results[-1]["hand"],
                "final_plate": results[-1]["plate"],
                "final_table": results[-1]["table"],
                "last_five_table": sum(r["table"] for r in results[::5][-5:]),
                "last_five_plate": sum(r["plate"] for r in results[::5][-5:]),
            }
            out[name] = s
            if render:
                (folder / "info.json").write_text(
                    json.dumps(results[::2], allow_nan=False)
                )
            print(
                "TRACE",
                name,
                s["first_hand_ms"],
                s["max_lift_mm"],
                s["first_plate_ms"],
                s["end_gap_mm"],
                s["new"],
                s["first_old_ms"],
                flush=True,
            )
    finally:
        env.close()
    a.out.write_text(json.dumps(out, allow_nan=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("reaction"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--film", type=Path)
    p.add_argument("--views", choices=VIEW, nargs="+", default=VIEW)
    p.add_argument("--replay", type=Path, default=Path("replay_tail"))
    run(p.parse_args())
