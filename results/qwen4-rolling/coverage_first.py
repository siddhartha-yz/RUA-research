"""Restore the old ten updates, then exchange only the current nine hidden rows."""

import argparse
from pathlib import Path

import numpy as np
import torch

from corpus import examples, local_inputs
from coverage_cases import read
from coverage_change import TAGS, model
from coverage_run import CONFIG, get_model
from live import cuda
from reaction_run import init_buffer, noise_for, project
from replay_action import Captured
from tail_data import SEEDS


def inputs(root, row, serial=False):
    key = row["id"] + ".npz"
    stem = f"{row['i']:03d}.npz"
    data = examples(root / "trainroot/prepared" / row["base"] / "targets" / key)
    with np.load(root / "trainroot/embeddings" / key, allow_pickle=False) as f:
        bank = f["features"]
    with (
        np.load(root / "sources" / stem, allow_pickle=False) as f,
        np.load(root / "input/pairs" / stem, allow_pickle=False) as z,
    ):
        current = [bank[1:], f["now"]]
        if serial:
            current.append(
                np.load(root / "same" / f"{row['i']:03d}.npy", allow_pickle=False)
            )
        hist = [np.repeat(bank[:1], 10, axis=0), f["previous"]]
        l = [
            data["local"][1, 0],
            local_inputs(f["measured"], z["hist"][-2], z["pre"][-1]),
        ]
        loc = local_inputs(z["hist"][-11:-1], z["hist"][-12:-2], z["pre"][-11:-1])
        assert np.array_equal(loc, data["local"][0])
    return (
        [cuda(p)[None] for p in loc],
        hist,
        [[cuda([t]) for t in data["age"][0]], [cuda([0.0])] * 10],
        [cuda(q)[None] for q in l],
        current,
        noise_for(row["id"], 60),
        data["y"][1:, 0, 0],
    )


def step(net, case):
    loc, hist, times, now, current, noise, _y = case
    out = []
    zero = cuda([0.0])
    for past, ages in zip(hist, times, strict=True):
        buf, depth = init_buffer(net, [project(net, v) for v in past], loc, ages, noise)

        def value(x, h, buf=buf, depth=depth):
            return net.step(project(net, h), x, zero, buf, depth, noise[:, 20:21])[0][0]

        out.append(
            torch.stack([value(x, h) for x in now for pair in current for h in pair])
        )
    return torch.stack(out).reshape(2, 2, len(current), 2, 7).cpu().numpy()


@torch.inference_mode()
def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    rows = read(a.root / "input/pairs.json")
    files = read(a.root / "sources/compare.json")
    assert [r["i"] for r in rows] == [v["i"] for v in files]
    reference = np.array([[q["action"] for q in r["arms"]] for r in files])
    cases = [inputs(a.root, r, a.serial) for r in rows]
    a.out.mkdir(exist_ok=True, parents=True)
    out = {
        "target": np.stack([c[-1] for c in cases]),
        "ids": np.array([r["i"] for r in rows]),
    }
    for tag in a.tags:
        values = []
        for seed in SEEDS:
            raw = (get_model if tag in CONFIG else model)(a.root / "fit", tag, seed)
            net = Captured(raw)
            values.append(np.stack([step(net, case) for case in cases]))
            if tag == "s2" and seed == SEEDS[0]:
                before = values[-1][:, 1, 1, 1]
                print(
                    "max abs diff from first live predictions",
                    abs(before - reference).max(),
                    flush=True,
                )
                assert np.array_equal(before, reference)
            del net, raw
        out[tag] = np.stack(values)
        print(tag, flush=True)
    np.savez_compressed(
        a.out / ("with_serial.npz" if a.serial else "conditions.npz"), **out
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--tags", nargs="+", default=[*CONFIG, *TAGS])
    p.add_argument("--serial", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
