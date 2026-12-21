"""Read an approach, a grasp and a placement from a single causal stream.

Each decision may be absent. A grasp supersedes a tentative approach; a
placement only becomes actionable after a grasp. The final answer always
replaces the active plan. No vocabulary, task parser or token deadline.
"""

from collections import deque

import numpy as np
from coact import hazards

STAGES = ("approach", "grasp", "place")
SPLITS = (2, 4)


class Permit:
    def __init__(self, path, level=0.5):
        with np.load(path) as z:
            self.w = z["w"]
            self.b = z["b"]
            self.window = int(z["window"])
            self.stride = int(z["stride"])
            self.variant = str(z["variant"])
        assert self.w.shape == (8, 2048) and self.b.shape == (8,)
        assert self.window == 16 and self.stride == 8
        self.level = level
        self.reset()

    def reset(self):
        self.h = deque(maxlen=self.window)
        self.tick = 0
        self.survive = np.ones(3)
        self.sent = [None] * 3
        self.evidence = []

    def predict(self, x):
        logits = x @ self.w.T + self.b
        return tuple(hazards(z) for z in np.split(logits, SPLITS, axis=-1))

    def observe(self, h):
        self.h.append(h)
        self.tick += 1
        if self.tick < self.window or (self.tick - self.window) % self.stride:
            return
        mean = np.mean(np.stack(self.h), axis=0, dtype="f")
        batches = self.predict(mean)
        send = []
        for j, p in enumerate(batches):
            self.survive[j] *= p[-1]
            if self.sent[j] is None and self.survive[j] <= 1 - self.level:
                self.sent[j] = [self.tick, int(p[:-1].argmax())]
                send.append(j)
        self.evidence.append(
            [self.tick, *self.survive.tolist(), *(float(v) for p in batches for v in p)]
        )
        if send:
            return mean, send

    def propose(self, h, j):
        p = self.predict(h)[j]
        return int(p[:-1].argmax()), float(p[:-1].max())

    def inspect(self, record):
        from hazard import rolling

        x, t = rolling(record, self.window, self.stride)
        sent = []
        for p in self.predict(x):
            valid = np.flatnonzero(np.cumprod(p[:, -1]) <= 1 - self.level)
            sent.append(
                [int(t[valid[0]]), int(p[valid[0], :-1].argmax())]
                if valid.size
                else None
            )
        return {
            "family": record["family"],
            "case": record["case"],
            "pair": record["pair"],
            "sent": sent,
            "goal": record["goal"],
            "target": [record["object"], record["site"]],
            "stop": record["think_end"],
            "n": len(record["h"]),
            "prefix": record.get("prefix"),
            "late": record.get("late"),
            "ready": record.get("ready"),
        }


def summarize(rows, speed=160, close=1.5, lift=2.55, penalty=0.2):
    good = []
    a0 = c0 = d0 = aw = cw = dw = rev = pc = pa = late = early = 0
    for r in rows:
        a, c, d = r["sent"]
        obj, site = r["target"]
        cap = r["stop"] if r["stop"] > 0 else r["n"] + 1
        assert all(z is None or 0 < z[0] < cap for z in (a, c, d))
        t, u, v = [(z[0] if z else cap) / speed for z in (a, c, d)]
        if t < u:
            a0 += 1
            aw += int(a[1] != obj)
            if c is not None:
                rev += int(a[1] != c[1])
            if r.get("late") and a[0] <= r["prefix"]:
                pa += 1
        if r.get("late"):
            late += 1
            pc += int(c is not None and c[0] <= r["prefix"])
        c0 += int(c is not None)
        d0 += int(d is not None)
        cw += int(c is not None and c[1] != obj)
        dw += int(d is not None and d[1] != site)
        # The score only measures the time/prior tradeoff used in training.
        # Its ideal fallback and constant physical times are not evaluation.
        if (c is not None and c[1] != obj) or (d is not None and d[1] != site):
            continue
        early += int(min(t, u) < cap / speed)
        progress = min(max(u - t, 0), close)
        if progress and a[1] != obj:
            progress *= -penalty
        gain = cap / speed - max(u - progress, v - lift)
        good.append(gain)
    return {
        "n": len(rows),
        "approach": a0,
        "wrong_approach": aw,
        "reversed": rev,
        "grasp": c0,
        "wrong_grasp": cw,
        "place": d0,
        "wrong_place": dw,
        "late": late,
        "early_approach_unseen": pa,
        "early_grasp_unseen": pc,
        "error": len(rows) - len(good),
        "early_good": early,
        "seconds_on_good": round(float(np.mean(good)), 4) if good else None,
    }


def mode_pair(name):
    if name in {"old", "wait", "wall", "edge", "off", "movie"}:
        return ("early" if name in ("old", "wall", "edge") else name), "old"
    gate = {"strict": "strict", "locked": "locked", "hold_site": "defer_place"}.get(
        name, "permit"
    )
    assert name in (
        "strict",
        "locked",
        "hold_site",
        "contact",
        "timer",
        "free",
        "firm",
        "only",
    )
    return "early", gate
