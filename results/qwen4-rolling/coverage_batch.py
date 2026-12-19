"""Audit identical frozen Qwen4 inputs under actual eager batch layouts."""

import argparse
import os
import uuid
from pathlib import Path

import numpy as np

from coverage_cases import read

ARMS = ("stay", "go")
JOBS = (
    ("solo", "x"),
    ("pair", "xx"),
    ("three", "xxx"),
    ("outer", "yxy"),
    ("retry", "xxx"),
    ("end", "x"),
)


def request(s, client, ids, pics, pattern, folder, label=None):
    label = label or uuid.uuid4().hex
    active = folder / "active"
    batch = len(pattern)
    imgs = [[pics[x]] for x in pattern]
    with active.open("x") as f:
        f.write(label)
    try:
        res = s.post(
            client.url,
            json={
                "input_ids": ids if batch == 1 else [ids] * batch,
                "image_data": imgs[0] if batch == 1 else imgs,
            },
            timeout=(5, 90),
        )
        if not res.ok:
            raise RuntimeError(f"Local embedding service returned {res.status_code}")
        decoded = res.json()
    finally:
        active.unlink(missing_ok=True)
    values = np.stack(
        [
            np.asarray(v["embedding"], dtype=np.float32)
            for v in (decoded if isinstance(decoded, list) else [decoded])
        ]
    )
    assert values.shape == (batch, 18434) and np.isfinite(values).all()
    assert np.all(values[:, 0] == 1) and np.all(values[:, 1] == len(ids) + 71)
    runs = []
    for name in sorted(folder.glob(label + "_*.npz")):
        with np.load(name, allow_pickle=False) as file:
            v = file["values"]
            assert np.array_equal(v[:, 1], file["sizes"])
            runs.append(v)
    assert sum(map(len, runs)) == batch
    layout = tuple(map(len, runs))
    if len(runs) == 1:
        assert np.array_equal(values, runs[0])
    return values[:, 2:].reshape(batch, 9, 2048), layout


def collect(a):
    import requests

    from encode import Encoder
    from grip_query import picture

    c = a.root
    dest = c / "batches"
    dest.mkdir(exist_ok=True)
    client = Encoder(a.model)
    count = 0
    with requests.Session() as s:
        s.trust_env = False
        s.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for row in read(c / "input/pairs.json"):
            i = row["i"]
            stem = f"{i:03d}"
            pics = {
                "x": picture(c / f"pictures/{stem}.png"),
                "y": picture(c / f"colors/{stem}_linear.png"),
            }
            assert pics["x"] != pics["y"]
            for b, arm in enumerate(ARMS):
                dst = dest / (stem + arm + ".npz")
                if dst.exists():
                    continue
                ids = client.ids(row["initial"], row["new"] if b else "")
                out = {}
                for key, pattern in JOBS:
                    for take in range(4):
                        values, layout = request(
                            s,
                            client,
                            ids,
                            pics,
                            pattern,
                            Path(os.environ["Q4_BATCH_AUDIT"]),
                        )
                        print(i, arm, key, layout, flush=True)
                        if len(layout) == 1:
                            out[key] = values
                            out[key + "_retries"] = take
                            break
                    else:
                        raise RuntimeError(
                            "Could not obtain the requested one-forward layout"
                        )
                temp = dst.with_suffix(".part.npz")
                np.savez_compressed(temp, n=len(ids) + 71, **out)
                temp.rename(dst)
                print("complete", stem, arm, flush=True)
                count += 1
                if a.limit and count >= a.limit:
                    return


def cosine(u, v):
    x, y = u.astype(float).reshape(-1), v.astype(float).reshape(-1)
    return round(float((x @ y) / np.linalg.norm(x) / np.linalg.norm(y)), 8)


def compact(c, rows, session):
    out = []
    lengths = {z["i"]: z for z in read(c / "lengths.json")}
    for r in rows:
        i = r["i"]
        with np.load(
            session / "embeddings" / (r["id"] + ".npz"), allow_pickle=False
        ) as q:
            old = q["features"][1:]
        current = np.load(c / f"same/{i:03d}.npy", allow_pickle=False)
        for b, arm in enumerate(ARMS):
            with np.load(c / f"batches/{i:03d}{arm}.npz", allow_pickle=False) as f:
                assert int(f["n"]) == lengths[i][arm]
                runs = {k: f[k] for k, p in JOBS}
                repeats = [int(f[k + "_retries"]) for k, p in JOBS]
                assert all(
                    runs[k].shape == (len(p), 9, 2048) and np.isfinite(runs[k]).all()
                    for k, p in JOBS
                )
            variants = {
                "solo": runs["solo"][0],
                "pair0": runs["pair"][0],
                "pair1": runs["pair"][1],
                "first": runs["three"][0],
                "middle": runs["three"][1],
                "last": runs["three"][2],
                "other": runs["outer"][1],
            }
            assert old.dtype == np.float16 and current.dtype == np.float32
            same = lambda a, b: bool(np.array_equal(a, b))
            comparisons = {
                "repeat_solo": (runs["end"][0], variants["solo"]),
                "repeat_triple": (runs["retry"], runs["three"]),
                "solo_joint": (variants["solo"], current[b]),
                "solo_pair": (variants["solo"], variants["pair0"]),
                "pair_first_second": (variants["pair0"], variants["pair1"]),
                "solo_triple": (variants["solo"], variants["first"]),
                "pair_triple": (variants["pair0"], variants["first"]),
                "triple_first_middle": (variants["first"], variants["middle"]),
                "triple_middle_last": (variants["middle"], variants["last"]),
                "triple_first_last": (variants["first"], variants["last"]),
                "change_neighbors": (variants["middle"], variants["other"]),
            }
            out.append(
                {
                    "i": i,
                    "arm": arm,
                    "retries": repeats,
                    "archive_matches": [
                        key
                        for key, z in variants.items()
                        if same(z.astype(np.float16), old[b])
                    ],
                    "check": {
                        k: [
                            int(same(a, z)),
                            int(same(a.astype(np.float16), z.astype(np.float16))),
                            cosine(
                                a.reshape(-1, 9, 2048)[:, 0],
                                z.reshape(-1, 9, 2048)[:, 0],
                            ),
                            cosine(
                                a.reshape(-1, 9, 2048)[:, 1:],
                                z.reshape(-1, 9, 2048)[:, 1:],
                            ),
                        ]
                        for k, (a, z) in comparisons.items()
                    },
                }
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    if not __debug__:
        raise ValueError("Enable assertions")
    collect(p.parse_args())
