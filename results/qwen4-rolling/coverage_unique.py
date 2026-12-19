"""Keep text, lengths, count and query fixed. Vary number and identities of distinct photos."""

import argparse
import os
from pathlib import Path

import numpy as np

from coverage_cases import read

PATTERNS = ("yxy", "zxz", "uxu", "yxz", "zxy", "uxv")


def measure(a):
    import requests

    from coverage_batch import request
    from encode import Encoder
    from grip_query import picture

    c = a.root
    dest = c / "distinct"
    dest.mkdir(exist_ok=True)
    folder = Path(os.environ["Q4_BATCH_AUDIT"])
    assert not (folder / "trace.json").exists()
    client = Encoder(a.model)
    cases = read(c / "input/pairs.json")
    with requests.Session() as s:
        s.trust_env = False
        s.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for pos, v in enumerate(cases):
            stem = f"{v['i']:03d}"
            pics = {
                k: picture(c / f"pictures/{cases[(pos + j) % len(cases)]['i']:03d}.png")
                for j, k in enumerate("xzuv")
            }
            pics["y"] = picture(c / f"colors/{stem}_linear.png")
            assert len(set(pics.values())) == len(pics)
            for b in ("stay", "go"):
                dst = dest / f"{stem}{b}.npz"
                if dst.exists():
                    continue
                with np.load(c / f"batches/{stem}{b}.npz", allow_pickle=False) as z:
                    ref = z["outer"]
                ids = client.ids(v["initial"], v["new"] if b == "go" else "")
                out = {}
                for pat in PATTERNS:
                    for _ in range(5):
                        values, layout = request(s, client, ids, pics, pat, folder)
                        if layout == (3,):
                            break
                    else:
                        raise RuntimeError("No triple")
                    if pat == "yxy":
                        assert np.array_equal(values, ref)
                    out[pat] = values[1]
                with dst.open("xb") as f:
                    np.savez_compressed(f, **out)
                print(
                    stem,
                    b,
                    [int(np.array_equal(out[p], out["yxy"])) for p in PATTERNS],
                    flush=True,
                )


def compact(c, rows, session):
    from coverage_batch import ARMS, cosine

    out = []
    for r in rows:
        i = r["i"]
        with np.load(
            session / "embeddings" / (r["id"] + ".npz"), allow_pickle=False
        ) as q:
            old = q["features"][1:]
            assert old.dtype == np.float16
        for b, arm in enumerate(ARMS):
            name = f"{i:03d}{arm}.npz"
            with np.load(c / "distinct" / name, allow_pickle=False) as z:
                assert set(z.files) == set(PATTERNS)
                x = {k: z[k] for k in PATTERNS}
            with np.load(c / "batches" / name, allow_pickle=False) as z:
                assert np.array_equal(z["outer"][1], x["yxy"])
                x["xxx"] = z["three"][1]
            assert all(
                v.shape == (9, 2048) and v.dtype == np.float32 and np.isfinite(v).all()
                for v in x.values()
            )

            def compare(a, b):
                return [
                    int(np.array_equal(a, b)),
                    int(np.array_equal(a.astype(np.float16), b.astype(np.float16))),
                    cosine(a[0], b[0]),
                    cosine(a[1:], b[1:]),
                ]

            out.append(
                {
                    "i": i,
                    "arm": arm,
                    "check": {
                        a + "_" + d: compare(x[a], x[d])
                        for a, d in (
                            ("yxy", "zxz"),
                            ("yxy", "uxu"),
                            ("yxz", "zxy"),
                            ("yxz", "uxv"),
                            ("xxx", "yxy"),
                            ("xxx", "yxz"),
                            ("yxy", "yxz"),
                        )
                    },
                    "archive_matches": [
                        k
                        for k, v in x.items()
                        if np.array_equal(v.astype(np.float16), old[b])
                    ],
                }
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    if not __debug__:
        raise ValueError("Enable assertions")
    measure(p.parse_args())
