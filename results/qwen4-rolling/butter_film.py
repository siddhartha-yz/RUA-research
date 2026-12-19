"""Render recorded states from three matched trials, without querying the policy."""

import argparse
import json
from pathlib import Path

import numpy as np

from tail_contacts import butter_camera, inspect
from world import make_env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fixed", type=Path, default=Path("butter_trials"))
    p.add_argument("--first", type=Path, default=Path("butter_first"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    env = make_env("libero_object/t06", 10, True)
    try:
        butter_camera(env)
        for name in ("fixed_change", "first_change", "first_floor"):
            src = a.first if name.startswith("first_") else a.fixed
            dest = a.out / name
            dest.mkdir()
            with np.load(src / ("0_" + name + ".npz"), allow_pickle=False) as z:
                assert z["motion"].shape[0] == 301 and np.isclose(z["dt"], 0.02)
                event = inspect(env, 15, z["motion"], dest)
            (dest / "info.json").write_text(json.dumps(event, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
