"""First-action timing by marginalizing over past-only word windows.

There is no training label for which word releases the arm. A prefix may
continue or initiate one of two pickups. There is a separate final readout.
The whole sequence is used for fitting and diagnosis, never at run time.
"""

from collections import deque

import numpy as np


class Hazard:
    def __init__(self, path):
        with np.load(path) as z:
            self.w = z["w"]
            self.b = z["b"]
            self.window = int(z["window"])
            self.stride = int(z["stride"])
        assert self.w.shape == (2, 2048) and self.b.shape == (2,)
        self.reset()

    def reset(self):
        self.h = deque(maxlen=self.window)
        self.alive = 1.0
        self.chosen = False
        self.evidence = []
        self.n = 0

    def predict(self, mean):
        # The omitted logit for continuing is identically zero.
        m = mean @ self.w.T + self.b
        assert m.shape[-1] == 2
        logits = np.concatenate((m, np.zeros_like(m[..., 0:1])), axis=-1)
        x = np.exp(np.subtract(logits, logits.max(axis=-1, keepdims=True), dtype="d"))
        return x / x.sum(-1, keepdims=True)

    def observe(self, h):
        assert not self.chosen
        self.h.append(h)
        self.n += 1
        if len(self.h) < self.window or (self.n - self.window) % self.stride:
            return None
        x = np.mean(np.stack(self.h), 0, dtype="f")
        p = self.predict(x)
        self.alive *= float(p[2])
        self.evidence.append([self.n, float(p[0]), float(p[1])])
        self.chosen = self.alive <= 0.5
        return x if self.chosen else None

    def proposal(self, mean):
        assert mean.shape == (2048,)
        p = self.predict(mean)
        v = np.zeros(7, dtype="f")
        v[int(p[1] > p[0])] = 1
        return v, float(abs(p[0] - p[1]))


def rolling(record, window, stride):
    # In live generation the last thinking marker can be identified when
    # its own vector arrives. No rows starting at this marker are offered.
    stop = record["think_end"]
    available = stop - 1 if stop > 0 else len(record["h"])
    seq = record["h"][:available]
    ends = np.arange(window, available + 1, stride, dtype=int)
    if not len(ends):
        return np.zeros((0, 2048), "f"), ends
    y = np.lib.stride_tricks.sliding_window_view(seq, window, axis=0)[::stride].mean(
        -1, dtype="f"
    )
    assert len(y) == len(ends)
    return y, ends


def inspect(path, records):
    model = Hazard(path)
    rows = []
    for r in records:
        windows, t = rolling(r, model.window, model.stride)
        p = model.predict(windows)
        i = np.flatnonzero(np.cumprod(p[:, 2]) <= 0.5)
        k = int(t[i[0]]) if len(i) else None
        value = int(np.argmax(p[i[0], :2])) if len(i) else None
        rows.append(
            {
                "family": r["family"],
                "case": r["case"],
                "pair": r["pair"],
                "target": r["object"],
                "at": k,
                "predicted": value,
                "stop": r["think_end"],
                "correct": None if not k else r["object"] == value,
                "ahead": r["think_end"] - k if k and r["think_end"] > 0 else None,
            }
        )
    return rows


def summary(rows):
    return {
        key: {
            "n": len(v),
            "sent": sum(sample["at"] is not None for sample in v),
            "wrong": sum(sample["correct"] is False for sample in v),
            "lead": float(
                np.median(
                    [sample["ahead"] for sample in v if sample["ahead"] is not None]
                )
            )
            if any(sample["ahead"] is not None for sample in v)
            else None,
            "mean_good_lead": round(
                sum((sample["ahead"] or 0) for sample in v if sample["correct"])
                / len(v),
                3,
            ),
        }
        for key in sorted({r["family"] for r in rows})
        for v in [[r for r in rows if r["family"] == key]]
    }
