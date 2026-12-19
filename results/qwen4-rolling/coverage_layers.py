"""Observe Qwen4 under controlled, fixed-width eager batches. Requires the private layer service."""

import argparse
import os
import uuid
from pathlib import Path

import numpy as np

from coverage_batch import cosine, request
from coverage_cases import read, save

CHECKS = (
    ("baseline", "xxx", "three"),
    ("before", "yxx", None),
    ("after", "xxy", None),
    ("outer", "yxy", "outer"),
    ("copy", "yxy", "outer"),
    ("ff", "yxy", None),
    ("repeat", "xxx", "retry"),
    ("solo", "x", "solo"),
)


def select(rows):
    s = sorted(rows, key=lambda v: v["i"])
    return [
        q
        for tr in (True, False)
        for q in [r for r in s if (r["division"] == "train") == tr][:4]
    ]


def run(a):
    import requests

    from encode import Encoder
    from grip_query import picture

    c = a.root
    dest = c / "layers"
    dest.mkdir(exist_ok=True)
    folder = Path(os.environ["Q4_BATCH_AUDIT"])
    cfg = folder / "trace.json"
    client = Encoder(a.model)
    done = 0
    with requests.Session() as session:
        session.trust_env = False
        session.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for v in select(read(c / "input/pairs.json")):
            stem = f"{v['i']:03d}"
            dst = dest / (stem + ".json")
            if dst.exists():
                continue
            row = {"i": v["i"], "train": v["division"] == "train", "tests": {}}
            pics = {
                "x": picture(c / f"pictures/{stem}.png"),
                "y": picture(c / f"colors/{stem}_linear.png"),
            }
            ids = client.ids(v["initial"], v["new"])
            row["length"] = len(ids) + 71
            with np.load(c / f"batches/{stem}go.npz", allow_pickle=False) as b:
                for name, pattern, reference in CHECKS:
                    save(cfg, {"size": len(pattern), "mode": name})
                    try:
                        for _ in range(4):
                            token = uuid.uuid4().hex
                            values, sz = request(
                                session, client, ids, pics, pattern, folder, token
                            )
                            if len(sz) == 1:
                                break
                        else:
                            raise RuntimeError("Failed to obtain one forward")
                    finally:
                        cfg.unlink(missing_ok=True)
                    res = read(folder / (token + ".json"))
                    assert res["matched"] and res["diff"]
                    if reference:
                        assert np.array_equal(values, b[reference]), (
                            name,
                            "probe changed the measured output",
                        )
                    current = values[len(pattern) // 2]
                    base = b["three"][1]
                    record = {
                        "introduced": res["changed"],
                        "diff": res["diff"],
                        "identical": bool(np.array_equal(current, base)),
                        "same_as_original_outer": bool(
                            np.array_equal(current, b["outer"][1])
                        ),
                        "cos": [
                            cosine(x, y)
                            for x, y in zip(
                                (current[0], current[1:]),
                                (base[0], base[1:]),
                                strict=True,
                            )
                        ],
                    }
                    diffs = [(k, w[:2]) for k, w in res["diff"].items() if w[0]]
                    print(
                        stem,
                        name,
                        "ref",
                        record["identical"],
                        "edits",
                        res["changed"],
                        "hooks",
                        len(res["diff"]),
                        "first",
                        diffs[:3],
                        flush=True,
                    )
                    row["tests"][name] = record
            save(dst, row)
            done += 1
            if a.limit and done >= a.limit:
                break


def compact(c, rows):
    out = []
    for v in select(rows):
        r = read(c / f"layers/{v['i']:03d}.json")
        assert r["i"] == v["i"] and r["train"] == (v["division"] == "train")
        assert set(r["tests"]) == {k for k, _, _ in CHECKS}
        base = r["tests"]["baseline"]["diff"]
        assert len(base) >= 120
        for k, z in r["tests"].items():
            assert set(z["diff"]) == set(base)
            assert z["introduced"] == (40 if k in ("copy", "ff") else 0)
            for u in z["diff"].values():
                assert (
                    u[0] == sum(u[2:5])
                    and 0 <= u[0] <= r["length"]
                    and (u[0] == 0) == (u[1] < 0)
                )
            assert all(
                f"{j:02d}_ff" in z["diff"] and f"{j:02d}_after" in z["diff"]
                for j in range(40)
            )
        out.append(r)
    assert len(out) == 8
    return out


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    run(p.parse_args())
