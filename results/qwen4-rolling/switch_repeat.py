"""Check separately requested features for equal RGB and verbatim inputs."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from selection import split


def match(pairs):
    if not pairs:
        return {"n": 0}
    left, right = (
        np.array(pairs, dtype=np.float64).reshape(len(pairs), 2, -1).transpose(1, 0, 2)
    )
    rel = np.linalg.norm(right - left, axis=1) / np.linalg.norm(left, axis=1)
    return {
        "n": len(pairs),
        "equal": int(np.all(left == right, axis=1).sum()),
        "relative_l2_p50_p95_max": np.quantile(rel, [0.5, 0.95, 1]).round(8).tolist(),
    }


def audit(root, clean):
    src = root / "prepared"
    seen = set()
    direct = defaultdict(list)
    for f in sorted(src.glob("train-*/targets/*.npz")):
        with np.load(f, allow_pickle=False) as z:
            key = str(z["task"]), int(z["demo"])
        who = split(*key)
        if who in ("train", "dev"):
            seen.add(key)
        else:
            with (
                np.load(root / "embeddings" / f.name, allow_pickle=False) as a,
                np.load(clean / "direct" / f.name, allow_pickle=False) as b,
            ):
                for i, k in enumerate(["past", "original", "switch"]):
                    direct[who + "_" + k].append((a["features"][i], b["features"][i]))
    files = sorted((root / "changed").glob("train-*/targets/*.npz"))
    assert len(files) == 378
    comparisons = defaultdict(list)
    same = defaultdict(list)
    covered = 0
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            key = str(z["task"]), int(z["demo"])
            offset = int(z["offset"])
            labels = z["target"]
        folder = f.parent.parent / "observations"
        text = json.loads((folder / (f.stem + ".json")).read_text())
        im = hashlib.sha256((folder / (f.stem + ".png")).read_bytes()).digest()
        with (
            np.load(root / "alternatives" / f.name, allow_pickle=False) as a,
            np.load(clean / "serial" / f.name, allow_pickle=False) as b,
        ):
            old, new, base = a["h"], b["h"], b["base"][0]
        parallel = clean / "concurrent" / f.name
        if parallel.exists():
            with np.load(parallel, allow_pickle=False) as q:
                comparisons["serial_vs_concurrent"].extend(
                    zip(new, q["h"], strict=True)
                )
        if key in seen:
            continue
        covered += 1
        family, ids = f.stem.split("_")
        for j, ident in enumerate(ids):
            tag = (family, ident, offset, im, text["initial"], text["new"][j])
            same[tag].append((old[j], new[j], base, labels[j]))
        comparisons["serial_vs_archive"].extend(zip(new, old, strict=True))
        comparisons["serial_other_request"].append(tuple(new))
    assert covered == 306
    for group in same.values():
        assert len(group) in [1, 2]
        if len(group) == 2:
            (old_a, new_a, base_a, y_a), (old_b, new_b, base_b, y_b) = group
            assert np.array_equal(y_a, y_b)
            comparisons["archive_repeats"].append((old_a, old_b))
            comparisons["serial_repeats"].append((new_a, new_b))
            comparisons["base_repeats"].append((base_a, base_b))
    return {k: match(v) for k, v in {**direct, **comparisons}.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=Path("."))
    parser.add_argument("--clean", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.session, args.clean), indent=2, allow_nan=False))
