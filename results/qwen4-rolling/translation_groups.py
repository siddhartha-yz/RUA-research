"""Check label ambiguity, compare full groups, and fit signed displacements."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from translation_readout import HERE, HORIZONS, RIDGE


def read(folder):
    from targets import source_map

    seen = source_map(folder / "prepared")
    groups, same, sources = defaultdict(list), defaultdict(list), {}
    x, y, ids = [], [], []
    release = json.loads(
        gzip.decompress((HERE / "translation_readout.json.gz").read_bytes())
    )
    task = {}
    for f in sorted((folder / "changed").glob("train-*/targets/*.npz")):
        with (
            np.load(f, allow_pickle=False) as z,
            np.load(folder / "serial" / f.name, allow_pickle=False) as enc,
        ):
            source = str(z["task"]), int(z["demo"])
            if seen.get(source) in ("train", "dev"):
                continue
            family, pair = f.stem.split("_")
            t = int(z["offset"])
            src = sources.setdefault(source, len(sources))
            ids.append([src, task.setdefault(source[0], len(task))])
            a = z["target"][:, :, :3].astype(np.float64)
            h = enc["h"]
            x.append(h)
            y.append(a[:, 0])
            d = a[0, 0] - a[1, 0]
            d /= np.linalg.norm(d)
            state = (z["state"].tobytes(), z["prev"].tobytes(), int(z["age"]))
            meta = f.parent.parent / "observations" / (f.stem + ".json")
            q = json.loads(meta.read_text())
            rgb = meta.with_suffix(".png").read_bytes()
            for j, b in enumerate(pair):
                key = (h[j].tobytes(), state)
                check = (q["initial"], q["new"][j], rgb, t, family, b, a[j].tobytes())
                same[key].append((check, (-1) ** j * d))
                groups[family].append((t, int(b), src, a[j], state, rgb))
    assert release["groups"] == ids and len(groups) == 102
    dots = []
    for entries in same.values():
        assert 1 <= len(entries) <= 2
        if len(entries) == 2:
            (f1, u), (f2, v) = entries
            assert f1 == f2
            dots.append(float(np.clip(u @ v, -1, 1)))
    triples = []
    sig = []
    for group in groups.values():
        assert len(group) == 6
        first = min(a[0] for a in group)
        rows = [a for a in group if a[0] == first]
        assert len({(a[2], a[4], a[5]) for a in rows}) == 1
        arms = {}
        for _, b, src, label, _, _ in rows:
            if b in arms:
                np.testing.assert_array_equal(label, arms[b])
            arms[b] = label
        assert sorted(arms) == [0, 1, 2]
        triples.append([arms[i] for i in range(3)])
        sig.append(src)
    return (
        np.stack(triples),
        np.array(sig),
        dots,
        np.stack(x),
        np.stack(y),
        np.array(ids),
    )


def geometry(arms, sources):
    n = len(arms)
    assert arms.shape == (102, 3, 10, 3)
    distinct = np.array([len(np.unique(s[:, 0], axis=0)) for s in arms])
    assert np.all(distinct >= 2)
    diff = arms - arms.mean(1, keepdims=True)
    mat = np.einsum("nbti,nbtj->ntij", diff, diff)
    vals, vecs = np.linalg.eigh(mat[:, 0])
    top = vecs[:, :, -1]
    mean = arms[:, :, 0].mean(1)
    power = (arms[:, :, 0] ** 2).sum(2).mean(1)
    assert np.all(power > 1e-12)
    remainder = mean - (mean * top).sum(1, keepdims=True) * top
    along = (arms[:, :, 0] * top[:, None, :]).sum(2)
    axis = mat[:, 0].diagonal(axis1=-2, axis2=-1).argmax(-1)
    reference = (sources[None, :] != sources[:, None]).astype(np.float64)
    reference /= reference.sum(1, keepdims=True)
    rows = {
        "distinct": distinct.tolist(),
        "first": (vals[:, -1] / vals.sum(1)).tolist(),
        "common": ((remainder**2).sum(1) / power).tolist(),
        "spread": (vals.sum(1) / (3 * power)).tolist(),
        "same_side": ((along.min(1) > 0) | (along.max(1) < 0)).tolist(),
    }
    for horizon in HORIZONS:
        tail = mat[:, 1 : horizon + 1].sum(1)
        power = np.trace(tail, axis1=1, axis2=2)
        assert np.all(power > 1e-12)
        tail /= power[:, None, None]
        diag = tail.diagonal(axis1=-2, axis2=-1)
        trial = np.einsum("mi,nij,mj->nm", top, tail, top)
        rows[str(horizon)] = {
            "principal": trial.diagonal().tolist(),
            "xyz": diag[np.arange(n), axis].tolist(),
            "best_xyz": diag.max(1).tolist(),
            "other": (reference * trial).sum(1).tolist(),
        }
    return rows


def regression(x, y, ids, device):
    import torch

    def as_float(a):
        return torch.as_tensor(a, device=device, dtype=torch.float64)

    out = {}
    # One common linear map for both branches. Evaluate signed differences.
    a = as_float(y)
    delta = a[:, 0] - a[:, 1]
    short = as_float(x[:, :, 0, :])
    for key, H in [("new", short), ("new9", as_float(x).flatten(2))]:
        dx = H[:, 0] - H[:, 1]
        h = H.flatten(0, 1)
        k = dx @ dx.T
        for split, index in [("task", ids[:, 1]), ("source10", ids[:, 0] % 10)]:
            for mode in ["own", "paired"]:
                outputs = {lam: torch.full_like(delta, float("nan")) for lam in RIDGE}
                for test_id in np.unique(index):
                    left = index != test_id
                    train = torch.as_tensor(np.flatnonzero(left), device=device)
                    test = torch.as_tensor(np.flatnonzero(~left), device=device)
                    if mode == "own":
                        take = torch.as_tensor(
                            np.flatnonzero(np.repeat(left, 2)), device=device
                        )
                        feats = h[take]
                        feats = feats - feats.mean(0)
                        gram = feats @ feats.T
                        cross = dx[test] @ feats.T
                        target = a.flatten(0, 1)[take]
                        target = target - target.mean(0)
                    else:
                        gram = k[train][:, train]
                        cross = k[test][:, train]
                        target = delta[train]
                    eye = torch.eye(len(gram), device=device, dtype=gram.dtype)
                    scale = gram.diagonal().mean()
                    for lam in RIDGE:
                        outputs[lam][test] = cross @ torch.linalg.solve(
                            gram + lam * scale * eye, target
                        )
                for lam, hat in outputs.items():
                    assert torch.isfinite(hat).all()
                    dot = (hat * delta).sum(1)
                    cos = dot / (hat.norm(dim=1) * delta.norm(dim=1)).clamp_min(1e-30)
                    out[f"{split}/{key}/{mode}/{lam:g}"] = {
                        "sign": torch.where(dot.abs() < 1e-10, 0, dot.sign())
                        .int()
                        .cpu()
                        .tolist(),
                        "error": ((hat - delta) ** 2).sum(1).cpu().tolist(),
                        "cosine": cos.cpu().tolist(),
                    }
    return {
        "methods": out,
        "null": (delta**2).sum(1).cpu().tolist(),
        "task": ids[:, 1].tolist(),
    }


def summarize(data):
    out = {}
    dot = np.array(data["dots"])
    assert (abs(dot) <= 1).all()
    out["same"] = {
        "distinct": 612 - len(dot),
        "double": len(dot),
        "over_60": int((abs(dot) < 0.5).sum()),
        "median_acute_degrees": float(np.median(np.rad2deg(np.arccos(abs(dot))))),
    }
    g = data["geometry"]
    num = np.asarray(g["distinct"])
    assert num.shape == (102,) and np.isin(num, [2, 3]).all()
    for k, which in [("all", num >= 2), ("two", num == 2), ("three", num == 3)]:

        def median(a, which=which):
            v = np.array(a)[which]
            assert np.isfinite(v).all() and v.min() >= -1e-9 and v.max() <= 1 + 1e-9
            return round(float(np.median(v)), 6)

        out[k] = {
            "n": int(which.sum()),
            "first": median(g["first"]),
            "common": median(g["common"]),
            "spread": median(g["spread"]),
            "same_side": int(np.array(g["same_side"])[which].sum()),
        }
        for h in HORIZONS:
            group = g[str(h)]
            out[k][str(h)] = {j: median(a) for j, a in group.items()}
            out[k][str(h)]["wins_vs_xyz"] = int(
                (
                    (np.array(group["principal"]) > np.array(group["xyz"]) + 1e-12)
                    & which
                ).sum()
            )
    r = data["readout"]
    null, task = np.array(r["null"]), np.array(r["task"])
    assert null.shape == task.shape == (306,) and (null > 1e-12).all()
    for key, arm in r["methods"].items():
        sign = np.array(arm["sign"])
        err = np.array(arm["error"])
        assert err.shape == sign.shape == null.shape and np.isin(sign, [-1, 0, 1]).all()
        out[key] = {
            "correct": int((sign > 0).sum()),
            "ties": int((sign == 0).sum()),
            "signed_macro": round(
                float(
                    np.mean([(sign[task == j].mean() + 1) / 2 for j in np.unique(task)])
                ),
                6,
            ),
            "median_cos": round(float(np.median(arm["cosine"])), 6),
            "relative_error": round(float(err.sum() / null.sum()), 6),
        }
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.features:
        triple, src, dots, x, y, sig = read(args.features)
        result = {
            "dots": dots,
            "geometry": geometry(triple, src),
            "readout": regression(x, y, sig, args.device),
        }
    else:
        result = json.loads(
            gzip.decompress((HERE / "translation_groups.json.gz").read_bytes())
        )
    report = summarize(result)
    if args.export:
        payload = json.dumps(
            result, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        args.export.write_bytes(gzip.compress(payload.encode(), mtime=0))
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
