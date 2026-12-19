"""At the same physical fork compare two different replacements, never keep vs change."""

import argparse
from pathlib import Path

import numpy as np
import torch

from coverage_cases import save
from coverage_change import TAGS, model
from coverage_run import CONFIG, get_model
from experiment import noise_bank
from policy import K
from switch_goals import TIMES, inspect
from switch_probe import examples, run_draw
from tail_data import DRAWS, SEEDS


def conditions(root, rows):
    _, ids, z = next(examples(root))
    assert ids == [q[1] for q in rows]
    families = {q[0] for q in rows}
    paths = [
        f
        for f in sorted((root / "changed").glob("train-*/targets/*.npz"))
        if f.stem.split("_")[0] in families
    ]
    assert len(paths) == len(rows) == 306
    old = []
    for path, row in zip(paths, rows, strict=True):
        assert row[0] == path.stem.split("_")[0]
        with np.load(root / "serial" / path.name, allow_pickle=False) as f:
            old.append(f["base"][0])
    return z, torch.as_tensor(np.stack(old), device="cuda")


def cold(net, z, draw):
    c, local, age, y = z
    n = len(c)
    h = net.project(c.flatten(0, 1))
    noise = noise_bank(n, "cuda", draw).repeat_interleave(2, dim=0)
    x = net.full(
        h,
        local.repeat_interleave(2, dim=0),
        age.repeat_interleave(2, dim=0),
        noise[:, :K],
    )
    pred = x.reshape(n, 2, K, 7).double()
    truth = y.double()
    delta = (pred[:, 1] - pred[:, 0]) * (truth[:, 1] - truth[:, 0])
    return delta.mean((1, 2))


@torch.inference_mode()
def main(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _ = inspect(a.root)
    z, base = conditions(a.root, rows)
    sources = sorted({r[1] for r in rows})
    a.out.mkdir(parents=True, exist_ok=True)
    if not (a.out / "items.json").exists():
        save(
            a.out / "items.json",
            [
                {
                    "source": sources.index(r[1]),
                    "offset": r[2],
                    "group": r[3],
                    "suite": r[1][0].split("/")[0],
                }
                for r in rows
            ],
        )
    values = {}
    for tag in a.tags:
        byseed = []
        for seed in SEEDS:
            net = (get_model if tag in CONFIG else model)(a.fit, tag, seed)
            prior = net.project(base)
            matched = []
            for draw in DRAWS:
                m = run_draw(net, z, draw, draw == DRAWS[0], prior)[0, TIMES, :, 2]
                matched.append(torch.cat([m, cold(net, z, draw)[None]]))
            byseed.append(torch.stack(matched).mean(0).cpu().numpy())
        values[tag] = np.stack(byseed)
        flag = values[tag].mean(0) > 0
        print(
            tag,
            flag.sum(-1),
            flag[:, [r[3] == "object" for r in rows]].sum(-1),
            flush=True,
        )
    np.savez_compressed(a.out / "compare.npz", **values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "fit", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--tags", nargs="+", default=[*CONFIG, *TAGS])
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
