"""A lightweight online estimate of the effect of spending an extra motor query.

The inputs are current/past image thumbnails, proprioception, the unissued
commands, request and their age. No environment, absolute time or compute
schedule is imported. All timing measurements include feature creation.
"""

import numpy as np

PIXELS = 2 * 2 * 32 * 32
STATE = 149


def motion(images):
    # Absolute changes of the green channel since the last regular query
    # and since the last frame, in each camera. Preserve spatial layout.
    assert images.shape[-5:] == (3, 2, 32, 32, 3)
    delta = np.subtract(
        images[..., 2:3, :, :, :, 1], images[..., :2, :, :, :, 1], dtype="f"
    )
    np.abs(delta, out=delta)
    np.minimum(delta, 96.0, out=delta)
    delta *= 1.0 / 96.0
    return delta.reshape(*images.shape[:-5], PIXELS)


def rectified(x):
    return np.maximum(x, 0, out=x)


class Gate:
    def __init__(self, file, mode="value", threshold=None):
        with np.load(file) as f:
            self.w = {k: f[k] for k in f.files}
        self.mode = mode
        self.threshold = float(
            self.w["cut_" + mode] if threshold is None else threshold
        )
        self.width = int(self.w["hidden"])
        assert self.w["vision"].shape == (self.width, PIXELS)
        assert self.w["motor"].shape == (self.width, STATE)
        assert self.w["output"].shape == (3, self.width)

    def score(self, images, vectors):
        w = self.w
        visual = motion(images) @ w["vision"].T + w["vbias"]
        if self.mode == "blind":
            visual = w["vbias"] + np.zeros_like(visual)
        x = rectified(visual)
        y = rectified(vectors @ w["motor"].T + w["mbias"])
        joint = rectified(x @ w["a"].T + y @ w["b"].T + w["mixbias"])
        z = rectified(joint @ w["deep"].T + w["dbias"])
        return z @ w["output"].T + w["obias"]

    def __call__(self, images, vector):
        assert images.shape == (3, 2, 32, 32, 3) and vector.shape == (STATE,)
        out = self.score(images, vector)
        value = float(out[1 if self.mode == "gap" else 0])
        return value >= self.threshold, value
