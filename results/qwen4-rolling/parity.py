"""Guard an experimental image prefill path with matched eager references on dev only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from encode import Encoder, records, sample
from selection import split
from timing import dist


def devset(root):
    for r, o in records(root):
        with np.load(
            o.parent / "targets" / (r["id"] + ".npz"), allow_pickle=False
        ) as z:
            if split(str(z["task"]), int(z["demo"])) == "dev":
                yield r, o


def rows(root):
    # Control memory, camera and text changes with the three views of each study family.
    for r, o in sorted(devset(root), key=lambda q: q[0]["id"]):
        for role in ("prior", "keep", "switch"):
            yield sample(r, o, role)


def compare(a, b):
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    dot = lambda u, v: (u * v).sum(-1)
    norms = lambda m: np.sqrt(dot(m, m))
    cos = dot(x, y) / np.maximum(norms(x) * norms(y), 1e-10)
    rel = norms(x - y) / np.maximum(norms(x), 1e-10)
    return {
        "cosine_min": round(float(cos.min()), 6),
        "cosine_median": round(float(np.median(cos)), 6),
        "maxabs": round(float(abs(x - y).max()), 6),
        "relative_error": dist(rel.reshape(-1)),
        "exact_rows": int((x == y).all(-1).sum()),
        "rows": int(cos.size),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--ref", type=Path)
    p.add_argument("--limit", type=int, default=174)
    args = p.parse_args()
    enc = Encoder(args.model)

    def digest_rgb(u):
        rng = hashlib.sha256()
        for z in (u[0].tobytes(), u[1].encode(), b"\0", u[2].encode()):
            rng.update(z)
        return rng.hexdigest()

    observations = list(rows(args.data))[: args.limit]
    x = []
    d = []
    tags = []
    nt = []
    for j, u in enumerate(observations):
        h, c = enc.get(*u)
        x.append(h)
        d.append(c["total"])
        nt.append(c["n"])
        tags.append(digest_rgb(u))
        if j % 36 == 0:
            print(j, nt[-1], round(d[-1], 2), flush=True)
    x = np.stack(x)
    meta = {
        "requests": len(d),
        "prompt_range": [min(nt), max(nt)],
        "total_ms": dist(d),
        "at_most_100ms": sum(y <= 100 for y in d),
    }
    if args.ref:
        with np.load(args.ref, allow_pickle=False) as z:
            assert np.array_equal(z["tags"][: len(x)], tags)
            meta["vs_eager"] = compare(z["x"][: len(x)], x)
            meta["vs_eager_last"] = compare(z["x"][: len(x), :1], x[:, :1])
    if len(x) % 3 == 0:
        meta["different_instruction"] = compare(x[1::3], x[2::3])
        meta["different_image"] = compare(x[::3], x[1::3])
    np.savez(args.dest.with_suffix(".npz"), x=x, tags=np.array(tags))
    args.dest.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
