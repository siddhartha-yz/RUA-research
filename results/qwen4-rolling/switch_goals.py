"""After the main diagnostic, classify the *two replacement requests* at each fork."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TYPES = ("object", "place", "both", "unclassified")
SUBSETS = ("triple", "without_sauces")
GROUPS = TYPES + tuple(sub + "_" + k for sub in SUBSETS for k in TYPES[:2])
TIMES = [0, 9, 10]
ITEMS = (
    "other bowl|black bowl|bowl|ramekin|cream cheese|wine bottle|bottle|red mug|"
    "red one|ketchup|tomato sauce|soup can|milk|butter|orange juice|"
    "salad dressing|pudding|barbecue sauce"
)
PLACES = (
    "on the (?:cookie box|plate|rack|stove|box|right plate)|in the (?:bowl|basket)|"
    "beside the (?:right plate|left plate|basket)|in it"
)


def parse(text):
    """Hand-coded suffixes for a fixed held-out diagnostic. Never feed these to the policy."""
    s = re.sub(r"[^a-z]+", " ", text.lower()).strip().removesuffix(" instead")
    if s.startswith(("open ", "push ")):
        return None
    if s.endswith("plate the other bowl"):
        return "other bowl", "on the plate"
    match = re.search(r"\b(" + ITEMS + ") (" + PLACES + ")$", s)
    assert match, "Unexpected instruction in this version"
    item, place = match.groups()
    if place == "in it":
        assert "bowl back" in s
        place = "in the bowl"
    item = {"red one": "red mug", "wine bottle": "bottle", "black bowl": "bowl"}.get(
        item, item
    )
    return item, place


def classify(pair):
    if None in pair:
        return "unclassified"
    (x, p), (y, q) = pair
    assert x != y or p != q
    if x == y:
        return "place"
    if p == q:
        return "object"
    return "both"


def inspect(session):
    from targets import source_map

    seen = source_map(session / "prepared")
    rows = []
    families = defaultdict(dict)
    files = sorted((session / "changed").glob("train-*/targets/*.npz"))
    assert len(files) == 378
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            src = str(z["task"]), int(z["demo"])
            offset = int(z["offset"])
        if seen.get(src) in ("train", "dev"):
            continue
        family, ix = f.stem.split("_")
        obs = f.parent.parent / "observations" / (f.stem + ".json")
        pair = [parse(s) for s in json.loads(obs.read_text())["new"]]
        for i, q in zip(ix, pair, strict=True):
            assert families[family].setdefault(i, q) == q
        rows.append((family, src, offset, classify(pair)))
    assert len(rows) == 306 and len(families) == 102
    assert Counter(x[0] for x in rows) == {k: 3 for k in families}
    types = {k: {v[3] for v in rows if v[0] == k} for k in families}
    triple = {k for k, v in types.items() if v == set(TYPES[:3])}
    sauces = {
        k
        for k, v in families.items()
        if {"tomato sauce", "ketchup"} <= {p[0] for p in v.values() if p}
    }
    out = defaultdict(list)
    for i, (f, src, offset, kind) in enumerate(rows):
        out[kind].append(i)
        if kind not in TYPES[:2]:
            continue
        if f in triple:
            out["triple_" + kind].append(i)
        if f not in sauces:
            out["without_sauces_" + kind].append(i)
    assert len(triple) == len(out["triple_object"]) == len(out["triple_place"])
    assert set(out) == set(GROUPS)
    assert len({v[1] for v in rows}) == 99
    return rows, out


def replay(clean, train, rows):
    import torch
    from evaluate import checkpoint
    from switch_probe import ARMS, examples, run_draw
    from tail_data import DRAWS, SEEDS

    torch.backends.cuda.matmul.allow_tf32 = False
    _, ids, z = next(examples(clean))
    assert ids == [v[1] for v in rows]
    paths = sorted((clean / "changed").glob("train-*/targets/*.npz"))
    paths = [p for p in paths if p.stem.split("_")[0] in {r[0] for r in rows}]
    assert len(paths) == 306
    base = []
    for p, row in zip(paths, rows, strict=True):
        assert row[0] == p.stem.split("_")[0]
        with np.load(clean / "serial" / p.name, allow_pickle=False) as f:
            base.append(f["base"][0])
    base = torch.as_tensor(np.stack(base), device="cuda")
    result = []
    with torch.inference_mode():
        for arm in ARMS:
            seeds = []
            for seed in SEEDS:
                model = checkpoint(train / arm / f"repair-{seed}" / "last.pt")
                prior = model.project(base)
                s = torch.stack(
                    [run_draw(model, z, d, d == DRAWS[0], prior) for d in DRAWS]
                ).mean(0)
                seeds.append(s.cpu().numpy()[:, TIMES])
            result.append(np.stack(seeds))
    return np.stack(result)


def publish(rows, masks, results, path):
    ids = sorted({r[1] for r in rows})
    src = np.array([ids.index(r[1]) for r in rows])
    offsets = np.array([r[2] for r in rows])
    assert results.shape == (2, 3, 2, 3, 306, 6)
    moments = results.mean(1)
    wins = (moments[..., 2] > 0) + 0.5 * (moments[..., 2] == 0)
    byseed = (results[..., 2] > 0) + 0.5 * (results[..., 2] == 0)
    data = {}
    for k in GROUPS:
        ix = masks[k]
        weight = np.eye(len(ids), dtype=int)[src[ix]]
        data[k] = {
            "n": weight.sum(0).tolist(),
            "offset_hist": sorted(Counter(offsets[ix].tolist()).items()),
            "byseed": byseed[:, :, :, :, ix].sum(-1).tolist(),
            "w": (wins[..., ix] @ weight).tolist(),
            "s": np.einsum("abctk,tn->abcnk", moments[..., ix, :], weight).tolist(),
        }
    path.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--clean", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows, masks = inspect(a.session)
    print({name: len(masks[name]) for name in GROUPS})
    if a.out:
        data = replay(a.clean, a.train, rows)
        publish(rows, masks, data, a.out)


if __name__ == "__main__":
    main()
