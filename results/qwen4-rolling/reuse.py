"""Align old and fresh predictions for identical absolute control steps."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def stats(early, latest):
    a, b = early[..., :3], latest[..., :3]
    norm = np.linalg.norm
    prod = norm(a, axis=-1) * norm(b, axis=-1)
    valid = prod > 1e-8
    c = ((a * b).sum(-1)[valid] / prod[valid]).tolist()
    return {
        "ss": float(np.sum(b * b)),
        "err": float(np.sum((a - b) ** 2)),
        "cos": c,
        "n": int(prod.size),
        "disagree": int(((early[..., 6] > 0) != (latest[..., 6] > 0)).sum()),
        "norm_old": float(np.sum(a * a)),
    }


def extract(c):
    rows = []
    held = sorted(
        x.name
        for x in (c / "replan").iterdir()
        if x.is_dir() and x.name.isdigit() and int(x.name) < 100
    )
    assert len(held) == 13
    for i, key in enumerate(held):
        for model in ["s8", "s2"]:
            for mode, n in [("stay", 60), ("go", 140)]:
                row = {"source": i, "model": model, "request": mode}
                first = None
                for policy in ["first", "block"]:
                    name = model + policy + mode
                    folder = c / "replan" / key / name
                    info = json.loads(
                        (c / "replanned" / (key + "_" + name + ".json")).read_text()
                    )
                    plan = np.load(folder / "proposals.npy", allow_pickle=False)
                    assert np.isfinite(plan).all()
                    assert info["steps"] == n and plan.shape == (
                        n if policy == "first" else n // 10,
                        10,
                        7,
                    )
                    with (
                        np.load(folder / "policy.npz", allow_pickle=False) as f,
                        np.load(folder / "sim.npz", allow_pickle=False) as s,
                    ):
                        assert np.all(np.diff(f["ticks"].ravel()) > 0)
                        np.testing.assert_array_equal(
                            f["last"], np.repeat(f["last"][::10], 10, axis=0)
                        )
                        np.testing.assert_array_equal(f["states"], s["poses"][:-1])
                        np.testing.assert_array_equal(f["predictions"], f["actions"])
                        np.testing.assert_array_equal(
                            f["actions"],
                            plan[:, 0] if policy == "first" else plan.reshape(-1, 7),
                        )
                        timing = (f["ticks"][:, 2] - f["ticks"][:, 1]) / 1e6
                        row[policy] = {
                            "success": bool(info["success"]),
                            "head_ms_per_s": float(timing.sum() / (n // 10)),
                            "wall_s": float(info["wall_seconds"]),
                            "release_tick": info["switches"][0]
                            if info["switches"]
                            else None,
                        }
                        if policy == "first":
                            first = plan[0].copy()
                            state = s["poses"][:11, :3].copy()
                            feature = f["last"][0].copy()
                            p = plan.astype(np.float64)
                            row["planned"] = stats(p[0, 1:], p[1:10, 0])
                            row["constant"] = stats(
                                np.repeat(p[0, :1], 9, axis=0), p[1:10, 0]
                            )
                            row["lead"] = {
                                str(j): stats(p[::10, j], p[j::10, 0])
                                for j in (1, 5, 9)
                            }
                            row["initial"] = {
                                str(j): stats(p[0:1, j], p[j : j + 1, 0])
                                for j in (1, 5, 9)
                            }
                        else:
                            np.testing.assert_array_equal(plan[0], first)
                            np.testing.assert_array_equal(f["last"][0], feature)
                            np.testing.assert_array_equal(s["poses"][0, :3], state[0])
                            gap = (
                                np.linalg.norm(s["poses"][:11, :3] - state, axis=1)
                                * 1000
                            )
                            row["hand_mm"] = float(gap[-1])
                            row["peak_mm"] = float(gap.max())
                            row["issued_motion_mm"] = float(
                                np.linalg.norm(state[-1] - state[0]) * 1000
                            )
                rows.append(row)
    return rows


def med(x):
    x = list(x)
    return round(float(np.median(x)), 6) if x else None


def combine(items):
    def ratio(a):
        if a["ss"] < 1e-12:
            return None
        return float(np.sqrt(a["err"] / a["ss"]))

    ratios = [ratio(a) for a in items]
    return {
        "n": sum(a["n"] for a in items),
        "different_jaw": sum(a["disagree"] for a in items),
        "rel": med(x for x in ratios if x is not None),
        "pooled_rel": round(
            float(np.sqrt(sum(a["err"] for a in items) / sum(a["ss"] for a in items))),
            6,
        ),
        "cos": med(c for a in items for c in a["cos"]),
        "defined": sum(len(a["cos"]) for a in items),
    }


def summary(rows):
    assert len(rows) == 52
    out = {}
    for model in ["s8", "s2"]:
        for mode in ["stay", "go"]:
            x = [r for r in rows if r["model"] == model and r["request"] == mode]
            assert sorted(r["source"] for r in x) == list(range(13))
            a = {}
            for key in ["planned", "constant"]:
                a[key] = combine([r[key] for r in x])
            a["closer"] = sum(r["planned"]["err"] < r["constant"]["err"] for r in x)
            for kind in ["lead", "initial"]:
                a[kind] = {
                    str(j): combine([r[kind][str(j)] for r in x]) for j in (1, 5, 9)
                }
            for key in ["hand_mm", "peak_mm", "issued_motion_mm"]:
                a[key] = med(r[key] for r in x)
            for policy in ["first", "block"]:
                a[policy] = {
                    k: med(r[policy][k] for r in x) for k in ("head_ms_per_s", "wall_s")
                }
                a[policy]["success"] = sum(r[policy]["success"] for r in x)
            a["saved_ms_per_s"] = med(
                r["first"]["head_ms_per_s"] - r["block"]["head_ms_per_s"] for r in x
            )
            a["saved_wall_s"] = med(
                r["first"]["wall_s"] - r["block"]["wall_s"] for r in x
            )
            a["switch_mismatch"] = sum(
                r["first"]["release_tick"] != r["block"]["release_tick"] for r in x
            )
            out[model + "_" + mode] = a
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    rows = (
        extract(args.root)
        if args.root
        else json.loads(gzip.decompress((HERE / "reuse_scores.json.gz").read_bytes()))
    )
    report = summary(rows)
    if args.export:
        args.export.write_bytes(
            gzip.compress(
                json.dumps(rows, sort_keys=True, allow_nan=False).encode(), mtime=0
            )
        )
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
