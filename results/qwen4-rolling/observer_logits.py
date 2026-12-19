"""Optional check of the unmodified final position. No language generation."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from readonly_lm import read_head


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--features", type=Path, default=Path("embeddings"))
    ap.add_argument("--plan", type=Path, default=Path("plan.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ids = json.loads(a.plan.read_text())
    assert len(ids) == 24
    rows = []
    for item in ids:
        with np.load(a.features / (item["key"] + ".npz"), allow_pickle=False) as v:
            assert v["features"].shape == (3, 9, 2048)
            rows.append(v["features"][:, 0, :].copy())
    matrix = read_head(a.model)
    h = torch.tensor(np.stack(rows), dtype=matrix.dtype, device="cuda")
    p = linear(h, matrix).float().softmax(-1)
    result = {
        "argmax_counts": dict(sorted(Counter(p.argmax(-1).flatten().tolist()).items()))
    }
    for j, name in enumerate(["prior", "keep", "change"]):
        vals, indices = p[15, j].topk(3)
        result[name] = {
            "ids": indices.tolist(),
            "probs": [round(float(v), 7) for v in vals.tolist()],
        }
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("checked", sum(result["argmax_counts"].values()), "terminal representations")


if __name__ == "__main__":
    main()
