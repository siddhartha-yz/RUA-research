"""Extract anonymous, out-of-fold projection scores. No inference from clock labels."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RIDGE = (1.0, 0.1, 10.0)
HORIZONS = (1, 3, 9)


def features(root):
    from targets import inputs

    _, meta, data = inputs(
        argparse.Namespace(
            data=root / "prepared",
            source=root / "changed",
            features=root / "alternatives",
        )
    )
    files = sorted((root / "changed").glob("train-*/targets/*.npz"))
    idx = [i for i, r in enumerate(meta) if r["source_group"] not in ("train", "dev")]
    assert len(idx) == 306 and len(files) == len(meta)
    base, src, tasks, sig, raw = [], {}, {}, [], []
    for i in idx:
        # Keep label precision before forming a near-zero difference.
        with np.load(files[i], allow_pickle=False) as f:
            raw.append(f["target"].astype(np.float64))
            np.testing.assert_array_equal(raw[-1].astype(np.float32), data["y"][i])
        with np.load(root / "serial" / files[i].name, allow_pickle=False) as f:
            base.append(f["base"][0].astype(np.float64))
            np.testing.assert_array_equal(f["h"], data["h"][i])
        pair = meta[i]["source"]
        assert meta[i]["family"] == files[i].stem.split("_")[0]
        sig.append(
            [src.setdefault(pair, len(src)), tasks.setdefault(pair[0], len(tasks))]
        )
    assert (len(src), len(tasks)) == (99, 20)
    # Row order is pair, branch. No contrast across the two conditions at read time.
    old = np.repeat(np.stack(base), 2, axis=0)
    new = data["h"][idx].reshape(-1, 9, 2048)
    body = np.column_stack((data["local"][idx], data["age"][idx]))
    body = np.repeat(body, 2, axis=0)
    arrays = {
        "old": old[:, 0],
        "new": new[:, 0],
        "old9": old,
        "new9": new,
        "body": body,
    }
    target = np.stack(raw)
    gaps = target[:, 0, :, :3] - target[:, 1, :, :3]
    return arrays, gaps, np.array(sig)


def fit(arrays, gaps, sig, device):
    import torch

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    dots = {}
    for k, x in arrays.items():
        t = tensor(x.reshape(len(x), -1))
        dots[k] = t @ t.T
    modes = {k: [k] for k in dots}
    modes.update({f"body_{k}": ["body", k] for k in ("new", "old", "new9", "old9")})
    u = gaps[:, 0] / np.linalg.norm(gaps[:, 0], axis=-1, keepdims=True)
    labels = np.einsum("ni,nj->nij", u, u).reshape(len(u), 9)
    signed = np.stack([u, -u], axis=1).reshape(-1, 3)
    y = tensor(np.column_stack((np.repeat(labels, 2, axis=0), signed)))
    counts = {}
    output, signs, overlap = {}, {}, {}
    by = {"task": sig[:, 1], "source10": sig[:, 0] % 10}
    for name, index in by.items():
        preds = {"fixed": torch.full_like(y, float("nan"))}
        for mode in modes:
            for lam in RIDGE:
                preds[f"{mode}_{lam:g}"] = torch.full_like(y, float("nan"))
        seen = np.zeros(len(y), dtype=int)
        for split in np.unique(index):
            outside = np.repeat(index == split, 2)
            seen[outside] += 1
            keep, held = np.flatnonzero(~outside), np.flatnonzero(outside)
            assert not (set(sig[~(index == split), 0]) & set(sig[index == split, 0]))
            train = torch.tensor(keep, device=device)
            test = torch.tensor(held, device=device)
            avg = y[train].mean(0)
            preds["fixed"][test] = avg
            k = {}
            for key, raw in dots.items():
                mean = raw.index_select(1, train).mean(1)
                gram = raw - mean[:, None] - mean[None, :] + mean[train].mean()
                k[key] = gram / gram.diagonal()[train].mean().clamp_min(1e-12)
            for mode, names in modes.items():
                gram = sum(k[key] for key in names) / len(names)
                train_k = gram[train][:, train]
                eye = torch.eye(len(train), device=device, dtype=y.dtype)
                for lam in RIDGE:
                    weights = torch.linalg.solve(train_k + lam * eye, y[train] - avg)
                    preds[f"{mode}_{lam:g}"][test] = (
                        gram[test][:, train] @ weights + avg
                    )
        assert np.all(seen == 1)
        overlap[name] = {}
        for key in ("new9", "old9"):
            # Only retain the overlap count, not features or hashes.
            records = [row.tobytes() for row in arrays[key]]
            ids = np.repeat(index, 2)
            match = 0
            for held in np.unique(ids):
                other = {records[i] for i in np.flatnonzero(ids != held)}
                match += sum(records[i] in other for i in np.flatnonzero(ids == held))
            overlap[name][key] = int(match)
        counts[name] = len(np.unique(index))
        for mode, p in preds.items():
            matrix = p.cpu().numpy()
            axes = matrix[:, :9].reshape(-1, 3, 3)
            np.testing.assert_allclose(
                axes, axes.transpose(0, 2, 1), atol=1e-10, rtol=1e-8
            )
            axis = np.linalg.eigh(axes)[1][:, :, -1]
            s = matrix[:, 9:].reshape(-1, 2, 3)
            margin = np.einsum("ni,ni->n", s[:, 0] - s[:, 1], u)
            if "new" not in mode:
                assert np.max(abs(margin)) < 1e-8
            signs[f"{name}/{mode}"] = (
                np.where(abs(margin) < 1e-10, 0, np.sign(margin)).astype(int).tolist()
            )
            axis = axis.reshape(len(u), 2, 3)
            vals = []
            for h in HORIZONS:
                tail = gaps[:, 1 : h + 1]
                denom = (tail**2).sum(axis=(1, 2))
                num = (np.einsum("ntd,nsd->nts", tail, axis) ** 2).sum(1)
                vals.append(num.mean(axis=1) / denom)
            output[f"{name}/{mode}"] = np.stack(vals, axis=-1).round(9).tolist()
    assert counts == {"task": 20, "source10": 10}
    return {
        "groups": sig.tolist(),
        "scores": output,
        "signs": signs,
        "duplicates": overlap,
    }


def summarize(result):
    src, task = np.asarray(result["groups"]).T
    assert len(src) == 306 and len(set(src)) == 99 and len(set(task)) == 20
    assert len(set(zip(src, task))) == 99
    out = {"duplicates": result["duplicates"]}
    for key, data in result["scores"].items():
        x = np.asarray(data)
        assert x.shape == (306, 3) and np.isfinite(x).all()
        assert x.min() >= 0 and x.max() <= 1 + 1e-8
        means = np.array([x[task == t, 1].mean() for t in np.unique(task)])
        out[key] = {
            "median": np.median(x, axis=0).round(6).tolist(),
            "mean": x.mean(axis=0).round(6).tolist(),
            "by_task": float(means.mean().round(6)),
        }
        sign = np.asarray(result["signs"][key])
        assert sign.shape == (306,) and np.isin(sign, [-1, 0, 1]).all()
        rates = [(sign[task == i].mean() + 1) / 2 for i in np.unique(task)]
        out[key]["sign"] = {
            "correct": int((sign > 0).sum()),
            "tie": int((sign == 0).sum()),
            "macro": float(np.mean(rates).round(6)),
            "above_half": int(sum(x > 0.5 for x in rates)),
        }
    for split in ("task", "source10"):
        for name in ("new", "new9", "body_new", "body_new9"):
            a, b = (
                np.array(result["scores"][f"{split}/{k}_1"])[:, 1]
                for k in (name, name.replace("new", "old"))
            )
            diffs = np.array([(a - b)[task == t].mean() for t in np.unique(task)])
            out[f"{split}/difference_{name}"] = {
                "positive": int((diffs > 0).sum()),
                "mean": float(diffs.mean().round(6)),
                "median": float(np.median(diffs).round(6)),
                "values": diffs.round(6).tolist(),
            }
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.features:
        result = fit(*features(args.features), args.device)
    else:
        result = json.loads(
            gzip.decompress((HERE / "translation_readout.json.gz").read_bytes())
        )
    report = summarize(result)
    if args.export:
        payload = json.dumps(
            result, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        args.export.write_bytes(gzip.compress(payload.encode(), mtime=0))
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
