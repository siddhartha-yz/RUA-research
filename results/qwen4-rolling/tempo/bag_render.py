"""Render a logged basket episode, checking all simulator states, events and sensor hashes."""

import argparse
import json
from pathlib import Path

import numpy as np
from bag_audit import read
from clockwork import imagehash
from demos import pixels
from PIL import Image
from scene import frozen
from slip_world import Slip


def render(t, path, dest, res):
    d = dest / path
    d.mkdir(exist_ok=True, parents=True)
    r = read(path)
    t.event = None
    if "event" in r:
        e = r["event"]
        t.choose(e["item"], e["tick"], e["direction"], e["mm"])
    with np.load(path.with_suffix(".npz")) as z:
        init, u, states, flags = [z[k] for k in ("init", "actions", "states", "checks")]
        frames = z.get("images")
        rgb = z.get("motor_rgb")
        requests = {int(q[0]): j for j, q in enumerate(z.get("calls", []))}
    assert (
        frozen(init) == r["initial"]
        and frozen(states[0]) == r["start"]
        and len(u) == r["steps"]
    )
    obs = t.reset(init)
    bad, changed = [], []
    for i in range(len(u) + 1):
        np.testing.assert_array_equal(t.snapshot(), states[i])
        if i < len(u) and frames is not None:
            if len(frames) == len(u):
                if imagehash(obs) != frames[i]:
                    bad.append(i)
            elif i in requests and frozen(pixels(obs))[:16] != frames[requests[i]]:
                bad.append(i)
        if (
            rgb is not None
            and i in requests
            and not np.array_equal(pixels(obs), rgb[requests[i]])
        ):
            changed.append(i)
        frame = t.sim.render(width=res, height=res, camera_name="agentview")
        Image.fromarray(frame[::-1].copy()).save(
            d / f"{i:04d}.jpg", quality=94, subsampling=0
        )
        if i < len(u):
            obs, b = t.step(u[i])
            np.testing.assert_array_equal(b, flags[i])
    assert t.done(r["targets"]) == r["success"]
    if "event" in r:
        assert t.entry == r["event"]
    result = {
        "verified": True,
        "steps": t.n,
        "view_mismatch": bad,
        "motor_mismatch": changed,
        "success": r["success"],
    }
    d.with_suffix(".json").write_text(json.dumps(result) + "\n")
    print(path, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("cinema"))
    p.add_argument("--size", type=int, default=704)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    a = p.parse_args()
    t = Slip(True)
    try:
        for path in a.paths[a.rank :: a.workers]:
            render(t, path, a.out, a.size)
    finally:
        t.close()
