"""The same prior A for two real requests B/C. Also repeat the original ten-step score."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import checkpoint
from experiment import noise_bank
from policy import K
from switch_probe import ARMS, cluster_stats, examples, run_draw
from switch_summary import LABELS, READOUTS, group_report
from tail_data import DRAWS, SEEDS
from targets import inputs, measurements


def read(root):
    a = argparse.Namespace(
        data=root / "prepared", source=root / "changed", features=root / "alternatives"
    )
    _, meta, fields = inputs(a)
    keep = [
        i for i, row in enumerate(meta) if row["source_group"] not in ("train", "dev")
    ]
    z = [torch.as_tensor(fields[k], device="cuda") for k in ("h", "local", "age", "y")]
    return keep, z


def cold(net, fields, keep):
    c, local, age, y = fields
    n = len(c)
    h = net.project(c.flatten(0, 1))
    row = []
    for draw in DRAWS:
        noise = noise_bank(n, "cuda", draw).repeat_interleave(2, dim=0)
        pred = net.full(
            h,
            local.repeat_interleave(2, dim=0),
            age.repeat_interleave(2, dim=0),
            noise[:, :K],
        )
        v = measurements(
            y.double().cpu().numpy(), pred.reshape(n, 2, K, 7).double().cpu().numpy()
        )
        row.append(v[keep].mean(-1))
    return np.mean(row, axis=0)


def compare(a, ids):
    u = a.mean(0)
    gap = u[:, 1] - u[:, 0]
    src = sorted(set(ids))
    s = len(src)
    w = np.random.default_rng(4049).multinomial(s, np.full(s, 1 / s), 5000)
    w = w[:, [src.index(i) for i in ids]]
    w = w / w.sum(1, keepdims=True)

    def calc(g):
        return {
            "value": g.mean(),
            "interval": np.quantile(w @ g, [0.025, 0.975]).tolist(),
        }

    wins = (gap > 0) + 0.5 * (gap == 0)
    return {
        "wins": int((gap > 0).sum()),
        "ties": int((gap == 0).sum()),
        "win": calc(wins),
        "dot": calc(gap),
        "S": 1 - u[:, 4].sum() / u[:, 2].sum(),
        "byseed": (a[:, :, 1] > a[:, :, 0]).mean(-1).tolist(),
    }


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=Path, default=Path("."))
    ap.add_argument("--clean", type=Path, required=True)
    ap.add_argument("--train", type=Path, default=Path("train_tail"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--moments", type=Path, required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    _, ids, z = next(examples(a.clean))
    keep, arch = read(a.session)
    compare_indices, serial = read(a.clean)
    assert keep == compare_indices and len(keep) == 306
    for x1, x2 in zip(arch[1:], serial[1:], strict=True):
        assert torch.equal(x1, x2)
    assert torch.equal(serial[0][keep], z[0])
    files = sorted((a.session / "changed").glob("train-*/targets/*.npz"))
    bases = []
    for i in keep:
        with np.load(a.clean / "serial" / files[i].name, allow_pickle=False) as f:
            assert f["base"].shape == (1, 9, 2048)
            bases.append(f["base"][0])
    base = torch.as_tensor(np.stack(bases), device="cuda")
    cold_report = {}
    rows = []
    for arm in ARMS:
        byseed = []
        classic = {"archived": [], "serial": []}
        for seed in SEEDS:
            net = checkpoint(a.train / arm / f"repair-{seed}" / "last.pt")
            prior = net.project(base)
            obs = torch.stack(
                [run_draw(net, z, draw, draw == DRAWS[0], prior) for draw in DRAWS]
            ).mean(0)
            byseed.append(obs.cpu().numpy())
            for name, request in [("archived", arch), ("serial", serial)]:
                classic[name].append(cold(net, request, keep))
            print(arm, seed, flush=True)
        cold_report[arm] = {k: compare(np.stack(v), ids) for k, v in classic.items()}
        rows.append(np.stack(byseed))
    data = {
        "two_requests_" + k: v for k, v in cluster_stats(np.stack(rows), ids).items()
    }
    np.savez_compressed(a.moments, **data)
    obj = {
        "columns": READOUTS,
        "rows": LABELS,
        "cold": cold_report,
        "shared": group_report(data, "two_requests"),
    }
    a.out.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
