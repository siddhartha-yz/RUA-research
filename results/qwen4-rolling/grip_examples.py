"""Render the three original language-only outside outcomes and one counterexample,
or three natural object switches, in which the first item still went inside.
No substitutions. Use recorded simulator states and monotonic camera arrival times.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from grip_grid import NAMES, physical, read
from tail_goals import finger_contact, restore, touches
from world import make_env


def run(a):
    rows = read(a.inp / "pairs.json")
    cases = read(a.labels)
    indices = [12, 17, 13, 21]
    arms = NAMES[:2]
    if a.phrases:
        indices = [22, 27, 10, 23]
        assert [rows[i]["object"] for i in indices] == [
            "milk_1",
            "butter_1",
            "tomato_sauce_1",
            "milk_1",
        ]
        arms = ("outside", "compact")
        for k, n in zip(arms, (1, 15), strict=True):
            assert (
                len(cases) == 23
                and sum(v[k]["outcome"] == "out" for v in cases.values()) == n
            )
    else:
        assert {
            int(k) for k, v in cases.items() if v["baseline"]["outcome"] == "out"
        } == set(indices[:3])
    assert rows[13]["new"] == rows[21]["new"] == rows[17]["new"]
    assert rows[21]["object"] == rows[13]["object"] == "milk_1"
    assert rows[17]["object"] == rows[12]["object"] == "chocolate_pudding_1"
    if a.monitor:
        indices = [23, 27, 10]
        expected = [
            ("milk", "cream cheese"),
            ("butter", "tomato sauce"),
            ("tomato sauce", "butter"),
        ]
        for i, (held, target) in zip(indices, expected, strict=True):
            assert rows[i]["object"] == held.replace(" ", "_") + "_1"
            assert target in rows[i]["new"].lower()
            assert cases[str(i)]["baseline"]["outcome"] == "in"
    env = None
    task = None
    meta = []
    try:
        for i in indices:
            r = rows[i]
            if r["task"] != task:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, True)
            base = a.grid / f"{i:03d}"
            for b, k in enumerate(arms):
                if a.monitor and b == 0:
                    continue
                directory = a.dest / f"{i:03d}_{b}"
                directory.mkdir(parents=True, exist_ok=True)
                with np.load(base / k / "sim.npz", allow_pickle=False) as z:
                    positions = z["motion"][::5]
                with np.load(base / k / "policy.npz", allow_pickle=False) as z:
                    assert np.array_equal(z["actions"], z["predictions"])
                    commands = z["actions"][:, 6]
                    t = z["ticks"]
                    times = (t[:, 0] - t[0, 0]) * 1e-6
                    sent = (t[:, 2] - t[0, 0]) * 1e-6
                    end = (int(z["finish"]) - t[0, 0]) * 1e-6
                outcome = physical(env, r["object"], positions)["outcome"]
                assert outcome == cases[str(i)][k]["outcome"]
                assert abs(end - cases[str(i)][k]["elapsed_ms"]) < 0.001
                assert (
                    times[0] == 0
                    and end > sent[-1]
                    and (sent >= times).all()
                    and (times[1:] > sent[:-1]).all()
                )
                state = []
                for j, x in enumerate(positions):
                    restore(env, x)
                    near = touches(env, r["object"])
                    held = finger_contact(near)
                    inside = env.env._eval_predicate(
                        ["in", r["object"], "basket_1_contain_region"]
                    )
                    label = (
                        "hold"
                        if held
                        else "in"
                        if inside and "basket_1_main" in near
                        else "out"
                        if not inside and "floor" in near
                        else "air"
                    )
                    state.append(label)
                    img = env.sim.render(width=448, height=448, camera_name="agentview")
                    Image.fromarray(img[::-1].copy()).save(
                        directory / f"{j:03d}.jpg", quality=94, subsampling=0
                    )
                assert len(state) == 61 and state[0] == "hold"
                meta.append(
                    {
                        "name": directory.name,
                        **(
                            {"open_step": int(np.flatnonzero(commands < 0)[0])}
                            if a.monitor
                            else {}
                        ),
                        "times": np.r_[times, end].round(4).tolist(),
                        "open_ms": round(
                            float(sent[np.flatnonzero(commands < 0)[0]]), 4
                        ),
                        "state": state,
                        "outcome": outcome,
                    }
                )
                print(i, b, outcome, end, flush=True)
    finally:
        if env is not None:
            env.close()
    with (a.dest / "index.json").open("x") as f:
        json.dump(meta, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--monitor", action="store_true")
    mode.add_argument("--phrases", action="store_true")
    for k in ("inp", "grid", "labels", "dest"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
