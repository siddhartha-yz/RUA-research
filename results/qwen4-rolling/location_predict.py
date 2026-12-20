"""Can an unmarked goal position be decoded from the SAME nine frozen Qwen4 vectors?"""

import argparse
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_swap import directory, records


def components(x, test):
    # The externally stored H equals one final prompt vector + eight image regions.
    a, b = [], []
    for part in (slice(0, 1), slice(1, 9)):
        train = x[:, part].reshape(len(x), -1).astype(float)
        obs = test[:, part].reshape(len(test), -1).astype(float)
        mu = train.mean(0)
        train -= mu
        obs -= mu
        scale = np.square(train).sum(-1).mean()
        assert scale > 0
        a.append((train @ train.T) / scale)
        b.append((obs @ train.T) / scale)
    return a, b


def regress(k, ktest, y, product, l2):
    def combine(grams):
        text, image = grams
        return text + image + (text * image if product else 0.0)

    mean = y.mean(0)
    weight = np.linalg.solve(combine(k) + l2 * np.eye(len(y)), y - mean)
    return mean + combine(ktest) @ weight


def fit_predict(x, xy, sources, test, weak=False):
    grid = [
        (p, v) for p in (False, True) for v in (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
    ]
    errors = []
    for group in np.unique(sources):
        tr = sources != group
        inputs = components(x[tr], x[~tr])
        errors.append(
            [
                np.linalg.norm(
                    regress(*inputs, xy[tr], p, reg) - xy[~tr], axis=-1
                ).mean()
                for p, reg in grid
            ]
        )
    cv = np.array(errors).mean(0)
    choice = grid.index((True, 0.0001)) if weak else int(np.argmin(cv))
    pred = regress(*components(x, test), xy, *grid[choice])
    return pred, {
        "selection": choice,
        "grid": grid,
        "cv_mean_mm": cv.tolist(),
        "cv_by_source_mm": np.array(errors).tolist(),
    }


def locate(c, work, weak=False):
    q = records(c)
    config = read(work / "config.json")
    assert [r["tag"] for r in q] == config["order"]
    tr = config["train"]
    ids = np.array([r["i"] for r in q])
    assert all(q[i]["train"] for i in tr)
    assert len(tr) == 14 and len(set(ids[tr])) == 7
    assert set(ids[tr]).isdisjoint(r["i"] for r in q if not r["train"])
    # Only training examples have labels. No evaluation geometry is read.
    target = np.array(
        [[v["xyz"] for v in read(directory(c, q[i]) / "view.json")] for i in tr]
    )
    target = (target[..., :2] * 1000).reshape(-1, 2)
    h = np.stack([np.load(directory(c, r) / "h.npy", allow_pickle=False) for r in q])
    x = h[tr].reshape(-1, 9, 2048)
    assert x.shape == (56, 9, 2048) and target.shape == (56, 2)
    pred, report = fit_predict(
        x, target, ids[tr].repeat(4), h.reshape(-1, 9, 2048), weak
    )
    with np.load(c / "names_in/data.npz", allow_pickle=False) as z:
        state, age = z["local"][ids], z["age"][ids]
    # This is the interface required online. No closest-object lookup, snap or clipping.
    delta = pred.reshape(64, 2, 2, 2) - state[:, None, None, :2].astype(float) * 1000
    assert np.isfinite(delta).all()
    return q, h, state, age, delta, report


def execute(c, work, weak=False):
    import torch

    from coverage_change import model
    from coverage_hint import Hint
    from experiment import noise_bank
    from tail_data import DRAWS, SEEDS

    rows, h, x, age, delta, report = locate(c, work, weak)
    idx = [r["i"] for r in rows]
    dest = work / ("weak" if weak else "estimated")
    dest.mkdir(exist_ok=False)
    save(dest / "fit.json", {**report, "dxy": delta.tolist()})
    norm = read(work / "xy_both.json")["norm"]
    assert norm == read(work / "followup/xy_hide_context.json")["norm"]
    features = np.zeros((64, 2, 2, 10), dtype=np.float32)
    features[..., :2] = (delta - norm["shift"]) / norm["scale"]
    added = (
        torch.as_tensor(features, device="cuda").unsqueeze(-2).expand(-1, -1, -1, 9, -1)
    )
    x, age = [
        torch.as_tensor(z, device="cuda").repeat_interleave(4, dim=0) for z in (x, age)
    ]
    torch.backends.cuda.matmul.allow_tf32 = False
    for tag, folder, arm in [
        ("estimate_both", work, "xy_both"),
        ("estimate_only", work / "followup", "xy_hide_context"),
    ]:
        cmd = np.empty((64, 3, 4, 2, 2, 10, 7), dtype=np.float32)
        for j, seed in enumerate(SEEDS):
            net = Hint(model(c / "fit", "repair", seed)).cuda()
            net.load_state_dict(
                torch.load(
                    folder / f"{arm}_{seed}.pt", weights_only=True, map_location="cuda"
                )
            )
            net.eval()
            with torch.inference_mode():
                base = torch.as_tensor(h, device="cuda")
                if tag == "estimate_only":
                    base = net.cm.expand_as(base)
                ctx = net.project(torch.cat((base, added), -1).flatten(0, 2))
                for k, draw in enumerate(DRAWS):
                    z = noise_bank(30, "cuda", draw)[idx, :10].repeat_interleave(
                        4, dim=0
                    )
                    cmd[:, j, k] = (
                        net.full(ctx, x, age, z).reshape(64, 2, 2, 10, 7).cpu().numpy()
                    )
        assert np.isfinite(cmd).all() and abs(cmd).max() <= 1
        if weak:
            tag = tag.replace("estimate_", "weak_")
        with (dest / (tag + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, cmd=cmd, tags=[r["tag"] for r in rows])
        print(
            tag,
            report["grid"][report["selection"]],
            report["cv_mean_mm"][report["selection"]],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--weak", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    execute(args.root, args.work, args.weak)
