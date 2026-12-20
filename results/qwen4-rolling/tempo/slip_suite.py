"""Held physical trials. Time and direction are used by the simulator only."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from act import Infer
from demos import store
from scene import frozen
from slip_play import act
from slip_world import Slip, initial

MODELS = {
    "base": "bagfit3/read/18000.pt",
    "control": "calmFit/read/3600.pt",
    "shift": "moveFit/read/3600.pt",
}
JOBS = {
    "stay": (6, 32, [-1]),
    "main": (6, 32, [2, 6]),
    "late": (6, 36, [2, 6]),
    "along": (6, 32, [0, 4]),
    "diagonal": (6, 33, [1, 3, 5, 7]),
    "milk": (5, 32, [-1, 2, 6]),
}


def run(a, models=MODELS, jobs=JOBS):
    assert a.locked
    world = Slip()
    try:
        methods = {}
        for key in a.methods:
            file = Path(models[key])
            digest = hashlib.sha256(file.read_bytes()).hexdigest()[:16]
            methods[key] = Infer(file), digest
        for layout in range(a.start, a.start + a.count):
            if (layout - a.start) % a.workers != a.rank:
                continue
            init = initial(world, layout)
            for name, (model, checksum) in methods.items():
                base = {}
                groups = list(
                    dict.fromkeys(
                        (["stay"] if jobs is JOBS and set(a.groups) - {"milk"} else [])
                        + a.groups
                    )
                )
                for family in groups:
                    item, tick, sides = jobs[family]
                    for side in sides:
                        path = a.out / name / family / str(layout) / str(side)
                        if path.with_suffix(".json").is_file():
                            if side == -1:
                                with np.load(path.with_suffix(".npz")) as prior:
                                    base[item] = {
                                        k: prior[k] for k in ("states", "actions")
                                    }
                            continue
                        r, z = act(
                            world, model, init, [item], 7, side, tick, 4, 200, 30
                        )
                        if side == -1:
                            base[item] = z
                        # The first command chosen using the changed world is
                        # necessarily later than this physically identical prefix.
                        for k, n in (("states", tick + 1), ("actions", tick + 1)):
                            np.testing.assert_array_equal(
                                np.asarray(z[k][:n]), np.asarray(base[item][k][:n])
                            )
                        r.update(
                            layout=layout,
                            kind=name,
                            group=family,
                            direction=side,
                            when=tick,
                            mm=30,
                            hash=checksum,
                            prefix=frozen(np.array(z["states"][: tick + 1]))[:16],
                        )
                        store(path, r, z)
                        print(
                            name,
                            layout,
                            family,
                            side,
                            r["success"],
                            r["steps"],
                            r["event"]["overlap"],
                            flush=True,
                        )
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--methods", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--groups", nargs="+", default=list(JOBS), choices=list(JOBS))
    p.add_argument("--start", type=int, default=27100)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--locked", action="store_true")
    run(p.parse_args())
