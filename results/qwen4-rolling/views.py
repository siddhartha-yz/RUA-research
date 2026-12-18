"""Re-render the actual recorded joint and object states. No learned pixel synthesis."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from world import make_env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, default=Path("plan.json"))
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--indices", nargs="+", required=True, type=int)
    ap.add_argument("--modes", nargs="+", default=["repair_retain"])
    ap.add_argument("--width", type=int, default=640)
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    args.dest.mkdir(exist_ok=True, parents=True)
    for i in args.indices:
        env = make_env(plan[i]["task"], 10, True)
        try:
            for mode in args.modes:
                for branch in (0, 1):
                    tag = f"{i:03d}_{mode}_{branch}"
                    folder = args.dest / tag
                    folder.mkdir(exist_ok=True)
                    with np.load(
                        args.traces / (tag + ".npz"), allow_pickle=False
                    ) as data:
                        motion = data["motion"]
                        assert len(motion) == 51 and np.isclose(data["dt"], 0.02)
                    for j, s in enumerate(motion):
                        env.set_state(s.copy())
                        env.sim.forward()
                        image = env.sim.render(
                            width=args.width, height=args.width, camera_name="agentview"
                        )
                        frame = Image.fromarray(image[::-1])
                        frame.save(folder / f"{j:03d}.jpg", quality=96, subsampling=0)
                    print("rendered", tag, len(motion), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
