"""Save the two first views for language readout supervision or development."""

import argparse
import json
from pathlib import Path

import numpy as np
from bag_world import Basket
from demos import pixels
from pose import varying

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("tasks", nargs="+", type=Path)
    p.add_argument("--source", default=Path("bag-singles"), type=Path)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    scene = None
    try:
        for f in a.tasks:
            records = json.loads(f.read_bytes())
            assert len({r["split"] for r in records}) == 1
            for j in sorted({r["layout"] for r in records}):
                path = a.dest / f"{j}.npz"
                if path.exists():
                    continue
                if records[0]["split"] == "train":
                    with np.load(a.source / "one" / str(j) / "0.npz") as z:
                        views = z["rgb"][0]
                else:
                    assert records[0]["split"] == "dev"
                    if scene is None:
                        scene = Basket()
                    views = pixels(
                        scene.reset(varying(scene.train_start(j), j, 0.020, 72981))
                    )
                pic = np.concatenate(views, axis=1)
                assert pic.dtype == np.uint8 and pic.shape == (128, 256, 3)
                np.savez(path, pic=pic)
            print(f, len(list(a.dest.glob("*.npz"))))
    finally:
        if scene is not None:
            scene.close()
