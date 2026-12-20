"""Change only the time at which the final hidden-state signal can control the hand."""

import argparse
from pathlib import Path

from act import Infer
from amend_swap import play
from demos import store
from motor_map import Latent
from scene import Table


def run(a):
    table = Table()
    net = Infer(a.weights)
    head = Latent(a.readout, factor=True)
    try:
        for name, other in (
            ("change_short", "change_brief"),
            ("change_brief", "change_short"),
        ):
            cases = sorted(Path(name).glob("*/*/*/*.json"))
            assert len(cases) == 144
            for j, path in enumerate(cases):
                if j % a.workers != a.rank:
                    continue
                for m in ("identical", "exchange", "delay"):
                    suffix = path.relative_to(name).with_suffix("")
                    out = a.dest / name / m / suffix
                    if out.with_suffix(".json").is_file():
                        continue
                    r, z = play(
                        table, net, head, path, m, clock_source=Path(other) / suffix
                    )
                    if r is not None:
                        store(out, r, z)
                        print(
                            name,
                            j,
                            m,
                            r["success"],
                            r["cut"],
                            r["changed"],
                            len(r["view_changes"]),
                            flush=True,
                        )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--readout", type=Path, default=Path("depth/smooth.npz"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
