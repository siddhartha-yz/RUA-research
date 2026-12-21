"""Two causal stopping distributions from the same LM stream.

One coordinate can be provisionally released before another. The LM keeps
thinking. No system clock or future token count enters either policy.
"""

from collections import deque

import numpy as np

DIMS = (2, 4)


def hazards(logits):
    x = np.concatenate([logits, np.zeros_like(logits[..., :1])], axis=-1)
    exp = np.exp((x - x.max(axis=-1, keepdims=True)).astype("d"))
    return exp / exp.sum(axis=-1, keepdims=True)


class Release:
    def __init__(self, path, level=0.5):
        with np.load(path) as z:
            self.w = z["w"]
            self.b = z["b"]
            self.window = int(z["window"])
            self.stride = int(z["stride"])
        assert self.w.shape == (6, 2048)
        assert self.b.shape == (6,) and 0 < level < 1
        self.level = level
        self.reset()

    def reset(self):
        self.h = deque(maxlen=self.window)
        self.tick = 0
        self.survive = np.ones(2)
        self.sent = [None, None]
        self.evidence = []

    def probabilities(self, x):
        z = x @ self.w.T + self.b
        return hazards(z[..., :2]), hazards(z[..., 2:])

    def observe(self, h):
        self.h.append(h)
        self.tick += 1
        if len(self.h) < self.window or (self.tick - self.window) % self.stride:
            return None
        x = np.mean(np.stack(self.h), axis=0, dtype="f")
        result = []
        p = self.probabilities(x)
        for j, row in enumerate(p):
            self.survive[j] *= row[-1]
            if self.sent[j] is None and self.survive[j] <= 1 - self.level:
                self.sent[j] = [self.tick, int(row[:-1].argmax())]
                result.append(j)
        self.evidence.append(
            [self.tick, *self.survive.tolist(), *(float(v) for q in p for v in q)]
        )
        return (x, result) if result else None

    def propose(self, x, j):
        p = self.probabilities(x)[j]
        return int(p[:-1].argmax()), float(p[:-1].max())


def assess(gate, records):
    from hazard import rolling

    out = []
    for row in records:
        x, ends = rolling(row, gate.window, gate.stride)
        site = int(row["site"])
        assert site == (row["goal"] if row["goal"] < 4 else 2)
        target = [row["object"], site]
        sent = []
        for p in gate.probabilities(x):
            times = np.flatnonzero(np.cumprod(p[:, -1]) <= 1 - gate.level)
            k = int(times[0]) if len(times) else None
            sent.append(None if k is None else [int(ends[k]), int(p[k, :-1].argmax())])
        out.append(
            {
                "family": row["family"],
                "case": row["case"],
                "pair": row["pair"],
                "goal": row["goal"],
                "stop": row["think_end"],
                "tokens": len(row["h"]),
                "target": target,
                "sent": sent,
            }
        )
    return out


def check(gate, records, out):
    for row, test in zip(records, out, strict=True):
        gate.reset()
        for i, h in enumerate(row["h"], 1):
            if i == row["think_end"]:
                break
            gate.observe(h)
        assert gate.sent == test["sent"], (gate.sent, test)


def summary(rows, speed=160.0, lead=2.55):
    # Diagnostics only. Assumes an always-correct final fallback.
    out = {"n": len(rows)}
    for i, key in enumerate(("item", "site")):
        q = [r for r in rows if r["sent"][i]]
        safe = [r for r in q if r["target"][i] == r["sent"][i][1]]
        times = [r["sent"][i][0] for r in q]
        gain = [r["stop"] - r["sent"][i][0] for r in safe if r["stop"] > 0]
        out[key] = {
            "released": len(q),
            "right": len(safe),
            "p50_token": float(np.median(times)) if times else None,
            "ahead": float(np.median(gain)) if gain else None,
        }
    errors = 0
    both = 0
    gains = []
    early = []
    valid = []
    for r in rows:
        stop = r["stop"] if r["stop"] > 0 else r["tokens"] + 1
        choose, place = r["sent"]
        ok = all(z is None or z[1] == r["target"][i] for i, z in enumerate(r["sent"]))
        both += int(bool(ok and choose is not None and place is not None))
        errors += int(not ok)
        t = (stop if choose is None else choose[0]) / speed
        u = (stop if place is None else place[0]) / speed
        early.append(max(t + lead, u))
        if ok:
            gains.append(stop / speed + lead - early[-1])
            valid.append(max(t + lead, stop / speed) - early[-1])
    out.update(
        errors=errors,
        correct_both_early=both,
        seconds_saved_correct=round(float(np.mean(gains)), 4) if gains else None,
        extra_from_site=round(float(np.mean(valid)), 4) if valid else None,
    )
    return out
