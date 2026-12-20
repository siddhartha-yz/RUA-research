"""Use one past-only window to commit while the language stream is still generating.

The action policy sees only one early vector and the final one. A 16-state mean
can release an unambiguous item immediately. Otherwise we rescore periodically,
using only a trailing window of states, with no time-to-answer input.
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np


class Decision:
    def __init__(self, read):
        self.read = read
        self.header = int(read.cut)
        self.recent = deque(maxlen=max(self.header, read.window))
        self.k = self.sign = 0
        self.chosen = False
        self.observations = []

    def update(self, n, h):
        if self.chosen:
            return None
        a = self.read
        self.recent.append(h)
        if n != self.header and (n < a.window or (n - a.window) % a.stride):
            return None
        # The first branch is a stricter version of the previously trained test.
        prefix = n == self.header
        use = self.header if prefix else a.window
        assert len(self.recent) == use
        mean = np.mean(self.recent, axis=0, dtype="f")
        if prefix:
            v = a.p @ mean + a.d
            margin = float(v[1] - v[0])
            self.chosen = abs(margin) >= a.immediate
            packet = np.concatenate([mean, mean])
        else:
            margin = float(mean @ a.coef + a.shift)
            sign = (1 if margin > 0 else -1) if abs(margin) >= a.threshold else 0
            self.k = self.k + 1 if sign and sign == self.sign else int(bool(sign))
            self.sign = sign
            self.chosen = self.k >= a.span
            packet = np.concatenate([mean, np.zeros_like(mean)])
        self.observations.append([int(n), margin])
        return packet if self.chosen else None


def check_log(a, events):
    count = last = 0
    end = -1
    for k, (n, m) in enumerate(events):
        assert end < 0
        if not k:
            assert n == a.cut
            if abs(m) >= a.immediate:
                end = n
        else:
            assert n == a.window + (k - 1) * a.stride
            s = (1 if m > 0 else -1) if abs(m) >= a.threshold else 0
            count = count + 1 if s and last == s else int(bool(s))
            last = s
            if count >= a.span:
                end = n
    return end


def pack(a):
    with np.load(a.static) as z, np.load(a.rolling) as w:
        assert z["history"] > 1 and z["pickup"] == "mean16"
        assert int(w["width"]) > 16 and w["coef"].shape == (z["p"].shape[1],)
        assert a.span >= 1
        body = {
            **z,
            "coef": w["coef"],
            "shift": w["shift"],
            "window": w["width"],
            "stride": w["stride"],
            "rolling_kind": w["kind"],
            "rolling_reg": w["reg"],
            "span": a.span,
            "threshold": a.threshold,
            "immediate": a.immediate,
        }
        np.savez(a.out, **body)


def dev(a):
    import json

    from motor_map import Latent
    from state_fit import read

    z = Latent(a.out, factor=True)
    points = [r for r in read(a.points) if r["effort"] != "off"]
    assert len(points) == 80
    for fam in ("quote", "dispatch"):
        selected = []
        for r in points:
            if r["family"] != fam:
                continue
            gate = Decision(z)
            result = [0, -1, False, 0]
            for n, h in enumerate(r["h"], 1):
                if r["think_end"] == n:
                    break
                v = gate.update(n, h)
                if v is not None:
                    pkt, score = z("pick", v)
                    assert abs(gate.observations[-1][1] - score) < 0.0001
                    result = [
                        n,
                        int(np.argmax(pkt[:2])),
                        int(np.argmax(pkt[:2])) == r["object"],
                        r["stop"] + 1 - n if r["ready"] else 0,
                    ]
                    break
            assert check_log(z, gate.observations) == (result[0] or -1)
            selected.append(result)
        print(
            fam,
            json.dumps(
                {
                    "immediate": sum(n == 16 for n, _, _, _ in selected),
                    "errors": sum(n > 0 and not ok for n, _, ok, _ in selected),
                    "picked": sum(n > 0 for n, _, _, _ in selected),
                    "lead64": sum(ok and lead >= 64 for _, _, ok, lead in selected),
                    "mean_correct_lead": sum(lead for _, _, ok, lead in selected if ok)
                    / len(selected),
                }
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("static", type=Path)
    p.add_argument("rolling", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--points", type=Path)
    p.add_argument("--immediate", type=float, default=0.7)
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--span", type=int, default=2)
    a = p.parse_args()
    pack(a)
    if a.points:
        dev(a)
