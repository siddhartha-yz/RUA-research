"""Measure translation disagreement in 306 pre-existing LIBERO-OmniDuplex pairs.

Uses target labels offline only. Never feed the measured directions to a policy.
"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

EPS = 1e-12
HERE = Path(__file__).resolve().parent


def measure(target):
    a, b = np.asarray(target, dtype=np.float64)[:, :, :3]
    assert a.shape == b.shape == (10, 3)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    delta = a - b
    power = float((a[0] @ a[0] + b[0] @ b[0]) / 2)
    dd = float(delta[0] @ delta[0])
    out = {"energy": power, "delta_sq": dd}
    if min(dd, power) <= EPS:
        return out
    u = delta[0] / np.sqrt(dd)
    axis = np.argmax(np.abs(u))
    mean = (a[0] + b[0]) / 2
    shared = mean - (u @ mean) * u
    out.update(
        ratio=dd / (4 * power),
        common=float(shared @ shared) / power,
        off_axis=float(1 - u[axis] ** 2),
        vertical=float(u[2] ** 2),
        between=bool((u @ a[0]) * (u @ b[0]) <= 0),
    )
    # Use the first label difference only as a retrospective reference. Exclude
    # that tick from the following tests to avoid measuring an identity.
    for horizon in (1, 3, 9):
        gap = delta[1 : horizon + 1]
        total = float((gap**2).sum())
        if total > EPS:
            out[str(horizon)] = [
                float(((gap @ u) ** 2).sum()) / total,
                float((gap[:, axis] ** 2).sum()) / total,
                float((gap[:, 2] ** 2).sum()) / total,
            ]
    return out


def compare(rows, actions, prev, heads):
    # Compare unsigned lines. An exact sign reversal gets the same geometric
    # score and would be a very different control decision.
    targets = np.array(actions, dtype=np.float64)[:, :, :, :3]
    gap = targets[:, 0] - targets[:, 1]
    first = gap[:, 0]
    source = np.array([r["source"] for r in rows])
    assert (np.sum(first**2, axis=1) > EPS).all()
    if heads is not None:
        np.testing.assert_allclose(
            heads["first"], targets[:, :, 0], atol=1e-7, rtol=1e-6
        )
    u = first / np.linalg.norm(first, axis=-1, keepdims=True)
    # Every other-source pair gets equal weight. This computes the exact
    # expectation of drawing one of their labels without Monte Carlo noise.
    other = (source[:, None] != source[None, :]).astype(float)
    other /= other.sum(axis=1, keepdims=True)
    for h in (1, 3, 9):
        tail = gap[:, 1 : h + 1]
        mat = tail.transpose(0, 2, 1) @ tail
        total = np.trace(mat, axis1=-2, axis2=-1)
        assert (total > EPS).all()
        mat /= total[:, None, None]

        def score(q, mat=mat):
            norm = np.linalg.norm(q, axis=-1)
            proj = np.einsum("...ni,nij,...nj->...n", q, mat, q)
            return np.where(norm > 1e-6, proj / np.maximum(norm**2, EPS), 0.0)

        np.testing.assert_allclose(score(first), [r[str(h)][0] for r in rows])
        cross = np.einsum("ni,mij,nj->mn", u, mat, u)
        # An axis fitted on all other sources to maximize mean future coverage.
        _, axes = np.linalg.eigh(np.einsum("mn,nij->mij", other, mat))
        values = {
            "other": (cross * other).sum(1),
            "fixed": score(axes[:, :, -1]),
            "best_xyz": np.diagonal(mat, axis1=1, axis2=2).max(1),
            "previous": score(np.asarray(prev, dtype=float)),
        }
        if heads is not None:
            for key in ("early", "full"):
                a = heads[key]
                assert a.shape == (3, 4, len(rows), 3)
                values[key] = score(a).mean(axis=(0, 1))
                values[key + "_mean"] = score(a.mean(axis=(0, 1)))
        for i, r in enumerate(rows):
            r.setdefault("checks", {})[str(h)] = {
                k: float(v[i]) for k, v in values.items()
            }
            r["prev_defined"] = bool(np.linalg.norm(prev[i]) > 1e-6)


def extract(folder, heads=None):
    from switch_goals import classify, parse
    from targets import source_map

    seen = source_map(folder / "prepared")
    cases = {
        case["key"]: case
        for f in (folder / "changed").glob("train-*/cases.json")
        for case in json.loads(f.read_text())
    }
    assert len(cases) == 378
    files = sorted((folder / "changed").glob("train-*/targets/*.npz"))
    assert len(files) == 378 and {f.stem for f in files} == set(cases)
    sources, families, rows, actions, prev = {}, {}, [], [], []
    for f in files:
        c = cases[f.stem]
        assert all(
            c[k]
            for k in (
                "same_history",
                "same_state",
                "same_rgb",
                "different_words",
                "valid",
            )
        )
        with np.load(f, allow_pickle=False) as z:
            source = str(z["task"]), int(z["demo"])
            if seen.get(source) in ("train", "dev"):
                continue
            row = measure(z["target"])
            actions.append(z["target"])
            prev.append(z["prev"][:3])
        texts = json.loads(
            (f.parent.parent / "observations" / (f.stem + ".json")).read_text()
        )
        row["type"] = classify([parse(x) for x in texts["new"]])
        row["source"] = sources.setdefault(source, len(sources))
        row["family"] = families.setdefault(f.stem.split("_")[0], len(families))
        rows.append(row)
    compare(rows, actions, prev, heads)
    return rows


def quantile(values):
    return np.quantile(values, [0.25, 0.50, 0.75]).round(6).tolist() if values else None


def summary(rows):
    assert len(rows) == 306
    assert set(Counter(r["family"] for r in rows).values()) == {3}
    assert len({r["family"] for r in rows}) == 102
    out = {
        "pairs": len(rows),
        "sources": len({r["source"] for r in rows}),
        "no_xyz_contrast": sum("ratio" not in r for r in rows),
        "by_type": dict(Counter(r["type"] for r in rows)),
    }
    for threshold in (0, 0.01, 0.1, 0.25):
        subset = [r for r in rows if r.get("ratio", -1) >= threshold]
        group = {
            "pairs": len(subset),
            "sources": len({r["source"] for r in subset}),
            "between": sum(r["between"] for r in subset),
        }
        group["prev_defined"] = sum(r["prev_defined"] for r in subset)
        for k in ("ratio", "off_axis", "vertical", "common"):
            group[k] = quantile([r[k] for r in subset])
        group["directions"] = {}
        for h in ("1", "3", "9"):
            scores = [r[h] for r in subset if h in r]
            if not scores:
                continue
            u, axis, z = np.array(scores).T
            group["directions"][h] = {
                "n": len(scores),
                "projected": quantile(list(u)),
                "axis": quantile(list(axis)),
                "z": quantile(list(z)),
                "gain": quantile(list(u - axis)),
                "wins": int((u > axis + EPS).sum()),
            }
            checks = group["directions"][h]["other_lines"] = {}
            for k in subset[0]["checks"][h]:
                values = [r["checks"][h][k] for r in subset]
                assert all(-1e-7 <= x <= 1 + 1e-7 for x in values)
                checks[k] = quantile(values)
        out[str(threshold)] = group
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument(
        "--heads", type=Path, help="optional private replay from translation_heads.py"
    )
    args = parser.parse_args()
    if args.session:
        rows = extract(args.session, np.load(args.heads) if args.heads else None)
    else:
        assert args.heads is None
        rows = json.loads(
            gzip.decompress((HERE / "translation_pairs.json.gz").read_bytes())
        )
    result = summary(rows)
    if args.export:
        payload = json.dumps(
            rows, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        args.export.write_bytes(gzip.compress(payload.encode(), mtime=0))
    print(
        json.dumps(
            result, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False
        )
    )
