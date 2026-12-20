"""Single-factor camera/arm perturbation and collection of demonstration data.

Only the simulator draws arm noise. The policy observes ordinary camera and
hand readings and receives no initialization parameters.
"""

import argparse
from pathlib import Path

import numpy as np
from scene import Table


def varying(case, index, sigma, salt):
    rng = np.random.default_rng(salt + int(index))
    q = case.copy()
    q[1:8] += rng.normal(size=7) * sigma
    assert np.array_equal(q[8:], case[8:]) and q[0] == case[0]
    return q


class Varied(Table):
    def __init__(self, sigma, salt):
        super().__init__()
        self.sigma = sigma
        self.salt = salt

    def train_start(self, i, spread=0.0):
        return varying(super().train_start(i, spread), i, self.sigma, self.salt)


def assess(a):
    from act import Infer
    from demos import store
    from oracle import trial
    from scene import frozen

    net = Infer(a.weights)
    t = Table()
    try:
        for k in range(a.start, a.start + a.count):
            base = t.train_start(k, a.spread)
            for j, y in enumerate(map(int, a.labels)):
                if (k * len(a.labels) + j) % a.workers != a.rank:
                    continue
                for delay in map(int, a.arrive.split(",")):
                    for tag, sigma in (("fixed", 0.0), ("varied", a.sigma)):
                        path = a.out / tag / f"t{delay}" / str(k) / str(y)
                        if path.with_suffix(".json").exists():
                            continue
                        case = varying(base, k, sigma, a.salt)
                        data = trial(t, net, case, y, delay, 4, 240)
                        row = dict(
                            **t.outcome(),
                            at=delay,
                            case=k,
                            y=y,
                            scene=frozen(case[8:]),
                            sigma=sigma,
                            success=bool(t.end[y] > 0),
                        )
                        store(path, row, data)
                        print(
                            tag,
                            k,
                            y,
                            delay,
                            int(row["success"]),
                            row["steps"],
                            flush=True,
                        )
    finally:
        t.close()


if __name__ == "__main__":
    import demos

    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="role", required=True)
    demo = demos.setup(s.add_parser("collect"))
    demo.add_argument("--sigma", type=float, default=0.024)
    demo.add_argument("--salt", type=int, default=9822213)
    diag = s.add_parser("check")
    diag.add_argument("weights", type=Path)
    diag.add_argument("out", type=Path)
    diag.add_argument("--count", type=int, default=32)
    diag.add_argument("--start", type=int, default=8100)
    diag.add_argument("--sigma", type=float, default=0.020)
    diag.add_argument("--salt", type=int, default=4659211)
    diag.add_argument("--arrive", default="0")
    diag.add_argument("--labels", default="01234")
    diag.add_argument("--spread", type=float, default=0.0)
    diag.add_argument("--workers", type=int, default=1)
    diag.add_argument("--rank", type=int, default=0)
    opt = p.parse_args()
    if opt.role == "collect":
        demos.main(opt, lambda: Varied(opt.sigma, opt.salt))
    else:
        assess(opt)
