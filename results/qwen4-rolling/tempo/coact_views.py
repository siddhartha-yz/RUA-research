"""First exposure and an unannounced color change from training-only camera poses."""

import argparse
from pathlib import Path

import numpy as np
from beacon import Signal
from demos import pixels
from pose import varying
from scene import NEUTRAL, frozen


def capture(table, case):
    i = 49260 + case
    initial = varying(table.train_start(i, 0.019), i, 0.03, 635692)
    exposure = None
    alternatives = []
    for label in range(2):
        table.schedule(2, label, case % 2)
        obs = table.reset(initial)
        view = np.concatenate(pixels(obs), axis=1)
        if exposure is None:
            exposure = view
        else:
            np.testing.assert_array_equal(view, exposure)
        for _ in range(2):
            obs, _ = table.step(NEUTRAL.copy())
        alternatives.append(np.concatenate(pixels(obs), axis=1))
    assert np.any(alternatives[0][:, :128] != alternatives[1][:, :128])
    assert np.count_nonzero(alternatives[0] != alternatives[1]) > 20
    return initial, np.stack([exposure, *alternatives])


def run(a):
    table = Signal()
    try:
        a.out.mkdir(exist_ok=True)
        for i in range(a.rank, a.count, a.workers):
            path = a.out / f"{i:04d}.npz"
            if path.is_file():
                continue
            initial, images = capture(table, i)
            assert images.shape == (3, 128, 256, 3) and images.dtype == np.uint8
            np.savez_compressed(path, reset=frozen(initial), images=images)
            print(i, frozen(images)[:16], flush=True)
    finally:
        table.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--count", type=int, default=144)
    run(parser.parse_args())
