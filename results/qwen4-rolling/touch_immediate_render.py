"""Re-simulate the two cream-cheese outcome reversals, preserving the two-millisecond signal."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from contact import free_joints
from coverage_colors import linear
from tail_goals import restore
from touch_branch import placements, simulate
from touch_replay import digest, instruments
from touch_servo import Servo
from world import make_env


class Meter(Servo):
    def finish(self, readings, commands, issue, style, direction):
        super().finish(readings, commands, issue, style, direction)
        self.trace = np.cumsum(readings[self.sig + 1 : self.sig + 51]) * 0.002
        assert abs(self.trace[-1] - self.obs["i100"]) < 1e-8


def shot(env, row, pair, bits, d, name, expected, alarm):
    orig = env.sim.step
    states = []

    def capture(*args, **kwargs):
        ret = orig(*args, **kwargs)
        states.append(env.get_sim_state().copy())
        return ret

    env.sim.step = capture
    meter = Meter(name == "now")
    try:
        sig, result, key = simulate(env, row, pair, bits, d, "normal", meter)
    finally:
        env.sim.step = orig
    assert sig[0] == alarm
    assert expected[name] == {
        "first": result["first"],
        "second": result["second"],
        **meter.obs,
    }
    n = len(pair["a1"])
    initial = pair["sim"][-1].copy()
    q = free_joints(env)[row["target"] + "_joint0"]
    initial[q][:2] += np.array(d[1:]) * d[0] / (1000 * np.sqrt(2))
    path = np.vstack((initial, np.asarray(states[-50 * n :])))
    assert digest(path[::50]) == key
    return meter, path


def main(a):
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix,
        project_points_from_world_to_camera,
    )

    linear()
    rows = [
        r
        for r in json.loads((a.base / "pairs.json").read_text())
        if r["division"] != "train"
    ]
    found = []
    for j, row in enumerate(rows):
        seq = json.loads((a.servo / f"{j:02d}.json").read_text())
        for item in seq:
            if (
                row["target"] == "cream_cheese_1"
                and item["now"]["second"] != item["wait"]["second"]
            ):
                found.append((j, item["trial"], item))
    assert [(j, k) for j, k, _ in found] == [(2, 6), (12, 5)]
    for j, k, ref in found:
        arm = json.loads((a.diag / f"{j:02d}.json").read_text())[k]
        row = rows[j]
        out = a.dest / f"{j:02d}"
        out.mkdir(parents=True, exist_ok=True)
        env = make_env(row["task"], 10, False)
        try:
            c = {"alarm": arm["alarm"], "trial": k, "source": j}
            d = list(placements())[k]
            assert d[0] == 30
            bits = instruments(env)
            obs = {}
            paths = {}
            with np.load(
                a.base / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False
            ) as pair:
                for name in ("wait", "now"):
                    obs[name], paths[name] = shot(
                        env, row, pair, bits, d, name, ref, arm["alarm"]
                    )
            a0 = obs["wait"]
            a0.same(obs["now"])
            np.testing.assert_array_equal(
                paths["wait"][: a0.sig + 1], paths["now"][: a0.sig + 1]
            )
            c["delay"] = a0.obs["wait"]
            close = a0.sig - arm["alarm"] // 2
            assert close % 50 == 0
            c["close"] = close
            # 300 ms at one image every 2 ms for 0.05x. Full one-second lead at 1x.
            times = list(range(a0.sig - 50, a0.sig + 100)) + list(
                range(close - 500, len(paths["wait"]), 20)
            )
            if times[-1] != len(paths["wait"]) - 1:
                times.append(len(paths["wait"]) - 1)
            c["times"] = [(i - a0.sig) * 2 for i in times]
            size = 704
            model = env.sim.model._model
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, size)
            model.vis.global_.offheight = max(model.vis.global_.offheight, size)
            opt = mujoco.MjvOption()
            opt.geomgroup[0] = 0
            opt.geomgroup[1] = 1
            q = free_joints(env)[row["target"] + "_joint0"]
            with mujoco.Renderer(model, height=size, width=size) as renderer:
                for name, states in paths.items():
                    folder = out / name
                    folder.mkdir(exist_ok=True)
                    m = obs[name]
                    c[name] = {"impulse": m.trace.tolist(), "win": ref[name]["second"]}
                    xy = []
                    for i, t in enumerate(times):
                        restore(env, states[t])
                        transform = get_camera_transform_matrix(
                            env.sim, "agentview", size, size
                        )
                        xy.append(
                            project_points_from_world_to_camera(
                                states[t, q][None, :], transform, size, size
                            )[0, ::-1].tolist()
                        )
                        file = folder / f"{i:04d}.jpg"
                        if not file.exists():
                            renderer.update_scene(
                                env.sim.data._data, camera="agentview", scene_option=opt
                            )
                            Image.fromarray(renderer.render()).save(
                                file, quality=95, subsampling=0
                            )
                    c[name]["xy"] = xy
                    print(j, name, len(times), xy[50], xy[-1], flush=True)
            (out / "meta.json").write_text(json.dumps(c, allow_nan=False))
        finally:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for name in ("base", "diag", "servo", "dest"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
