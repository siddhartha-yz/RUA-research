"""A diagnostic after inspecting the scene files and failures on the swap subset."""

import argparse
from pathlib import Path

import numpy as np
from demos import store
from pro_live import Axis
from pro_world import SITE_ID, Pro, records
from reach_replay import outcomes
from site_actor import policies
from site_views import indices

from extract import read


def run(a):
    head = Axis(Path("depth/temporal.npz"))
    networks = policies()
    all_tasks = records()
    for j, src in enumerate(sorted(a.source.glob("*/*.json"))):
        if j % a.workers != a.rank:
            continue
        meta = read(src)
        assert meta["split"] == "swap"
        t = Pro(all_tasks[meta["family"]])
        try:
            _, sites = indices(t)
            for mode, arm in networks.items():
                out = a.folder / mode / meta["family"] / src.stem
                if out.with_suffix(".json").exists():
                    continue
                r, z = outcomes(t, arm, head, src, mode, experiment="site")
                obs = arm.surfaces
                dev = None
                shifted = None
                if obs is not None:
                    # Evaluator sees targets only for posthoc localization error.
                    actual = t.sim.data.site_xpos[sites, :2]
                    dev = np.linalg.norm(obs[:, :2] - actual, axis=1) * 1000
                    shifted = (
                        np.linalg.norm(arm.canonical[:, :2] - actual, axis=1) * 1000
                    )
                    dev = dev.tolist()
                    shifted = shifted.tolist()
                handoff = next(
                    (
                        x[0]
                        for x, m in zip(z["requests"], z["curve"], strict=True)
                        if m[3]
                    ),
                    None,
                )
                r.update(
                    sites=dev,
                    shifts=shifted,
                    goal_site=int(SITE_ID[r["goal"]]),
                    handoff=handoff,
                )
                store(out, r, z)
                print(j, mode, r["family"], r["steps"], r["success"], flush=True)
        finally:
            t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path, default=Path("proQ/aligned/swap"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
