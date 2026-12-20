"""Linear projections from Qwen4 states to the motion network. No vocabulary data."""

import numpy as np


def soften(a, scale):
    s = np.exp((a - a.max()) * scale)
    return s / s.sum()


class Latent:
    """Small learned linear maps. No LM vocabulary rows and no hard top-1 in the control path."""

    def __init__(self, file, scale=32.0, factor=False):
        with np.load(file) as z:
            self.style = str(z["style"])
            self.pickup = str(z["pickup"])
            self.p, self.d = z["p"], z["d"]
            self.z, self.b = z["z"], z["b"]
            self.i, self.bi = z["item"], z["b1"]
            self.u, self.bu = z["place"], z["b0"]
            self.history = int(z["history"]) if "history" in z else 1
            self.temporal_site = bool(z.get("temporal_site", False))
            self.window = int(z["window"]) if "window" in z else 0
            if self.window:
                self.coef, self.shift = z["coef"], float(z["shift"])
                self.stride, self.span = int(z["stride"]), int(z["span"])
                self.threshold, self.immediate = (
                    float(z["threshold"]),
                    float(z["immediate"]),
                )
                assert self.history > 1
            assert self.pickup.startswith("mean") and str(z["phase"]) == "answer"
        self.model_width = self.p.shape[1]
        assert self.history >= 1
        self.width = self.model_width * (2 if self.history > 1 else 1)
        self.cut = int(self.pickup[4:])
        self.beta = scale
        self.factor = factor
        assert self.model_width in (2048, 4096) and self.p.shape == (
            2,
            self.model_width,
        )
        assert self.z.shape == (5, self.model_width) and self.u.shape == (
            4,
            self.model_width,
        )
        assert self.history == 1 or self.factor

    def __call__(self, stage, h):
        assert h.shape == (self.width,)
        recent = h[-self.model_width :]
        h = h[: self.model_width]
        c = np.zeros(7, "f")
        if stage == "pick":
            if self.window and not recent.any():
                v = np.array([0, h @ self.coef + self.shift], dtype="f")
            else:
                v = self.p @ h + self.d
            c[:2] = soften(v, self.beta)
            return c, float(v[1] - v[0])
        assert stage == "dest"
        if self.factor:
            a = self.i @ recent + self.bi
            z = self.u @ (recent if self.temporal_site else h) + self.bu
            # Motor dimensions for (bowl x plate/stove/cabinet)
            # and (bottle x rack/cabinet), in training order.
            logits = a[[0, 0, 0, 1, 1]] + z[[0, 1, 2, 3, 2]]
        else:
            logits = self.z @ h + self.b
        c[2:] = soften(logits, self.beta)
        c[0] = c[2:5].sum()
        c[1] = c[5:].sum()
        return c, float(np.diff(np.sort(logits)[-2:])[0])
