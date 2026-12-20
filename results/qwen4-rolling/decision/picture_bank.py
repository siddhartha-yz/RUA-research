"""Extract a new tensor per picture from the RGB-only visual translator."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from locate import restore, score, load, images


@torch.no_grad()
def run(a):
    model = restore(a.model)
    folder = a.root / "swap"
    sub = sorted(folder.glob("???_?"))
    assert len(sub) == 64
    rgb = np.stack(
        [
            np.asarray(Image.open(row / f"{s}.png").convert("RGB"))
            for row in sub
            for s in (0, 1)
        ]
    )
    frame = torch.as_tensor(images(rgb), device="cuda")
    xy, quality, px = [v.cpu().numpy() for v in model(frame)]
    a.out.mkdir(exist_ok=False)
    np.savez(
        a.out / "vision.npz",
        tags=[s.name for s in sub],
        xy=xy.reshape(64, 2, 10, 2),
        quality=quality.reshape(64, 2, 10),
        px=px.reshape(64, 2, 10, 2),
    )
    # Fresh random scene check. No task names or positions enter the model.
    test, tpx, truth = load(a.data, "test")
    stats, (x, s, p) = score(model, torch.as_tensor(test, device="cuda"), truth)
    np.savez(a.out / "random.npz", xy=x, quality=s, px=p)
    (a.out / "vision.json").write_text(json.dumps(stats))
    print("fresh", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("root", "model", "data", "out"):
        p.add_argument(f, type=Path)
    run(p.parse_args())
