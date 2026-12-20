"""Leave two objects out of the correction data; rotate the withheld set."""

import argparse
from pathlib import Path

MODELS = {
    "base": "bagfit3/read/18000.pt",
    **{tag: "mix" + tag + "/read/3600.pt" for tag in ("AC", "AR", "BC", "BR")},
}
JOBS = {}
for item in (0, 1, 2, 4, 5, 6):
    JOBS[f"{item}-still"] = (item, 32, [-1])
    JOBS[f"{item}-early"] = (item, 24, [2, 6])
    JOBS[f"{item}-main"] = (item, 32, [2, 6])

if __name__ == "__main__":
    from slip_suite import run

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--methods", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--locked", action="store_true")
    p.set_defaults(groups=list(JOBS), start=27200, count=40)
    run(p.parse_args(), MODELS, JOBS)
