"""Per-item static height calibration in millimetres from training renders."""

import argparse
import json
from pathlib import Path
import numpy as np


def heights(folder):
    parts = []
    for j in range(10):
        with np.load(folder / f"train{j:02d}.npz", allow_pickle=False) as x:
            z = x["xyz"][:, :, 2]
            assert z.shape[1] == 10 and (np.isfinite(z).sum(axis=1) == 6).all()
            parts.append(z)
    result = np.nanmedian(np.vstack(parts) * 1000, axis=0)
    assert np.isfinite(result).all()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(heights(args.data).tolist(), allow_nan=False) + "\n")
