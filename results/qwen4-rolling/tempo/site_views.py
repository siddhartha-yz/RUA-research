"""Train-only auxiliary labels for changing furniture locations.

Use the training table, never official task observations. The camera sees a
continuous range of fixture translations, headings and object positions.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from demos import pixels
from pose import varying
from reach_views import OBJECTS, front
from scene import CABINET, RACK, STOVE, Table, frozen

FIXTURES = ("flat_stove_1_main", "wooden_cabinet_1_main", "wine_rack_1_main")
SITES = (STOVE, CABINET, RACK)


def indices(t):
    model = t.sim.model
    bodies = np.array([model.body_name2id(n) for n in FIXTURES])
    sites = np.array([model.site_name2id(n) for n in SITES])
    assert min(bodies) >= 0 and min(sites) >= 0
    return bodies, sites


def examples(t, rng, n):
    m, d = t.sim.model, t.sim.data
    bodies, sites = indices(t)
    old = m.body_pos[bodies].copy()
    orig = m.body_quat[bodies].copy()
    assert np.allclose(orig[:, 1:3], 0, atol=0.0001)
    pos = np.stack([t.snapshot()[t.joints[s]] for s in OBJECTS])
    ix = np.array([t.joints[s].start - 1 for s in OBJECTS])
    pair = np.triu_indices(4, 1)
    radius = np.array([0.049, 0.037, 0.069, 0.048])
    try:
        for i in range(n):
            for _ in range(400):
                order = rng.permutation(3) if i % 4 else np.arange(3)
                delta = rng.uniform(-0.039, 0.039, (3, 2))
                m.body_pos[bodies, :2] = old[order, :2] + delta
                theta = 2 * np.arctan2(orig[order, 3], orig[order, 0])
                theta += rng.uniform(-0.12, 0.12, 3)
                m.body_quat[bodies, 0] = np.cos(theta / 2)
                m.body_quat[bodies, 3] = np.sin(theta / 2)
                base = pos[rng.permutation(4) if i % 3 else np.arange(4), :2]
                xy = base + rng.uniform(-0.041, 0.041, (4, 2))
                if i % 5 == 3:
                    xy = rng.uniform([-0.265, -0.142], [0.102, 0.163], (4, 2))
                dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
                if np.any(dist[pair] < (radius[:, None] + radius[None, :])[pair]):
                    continue
                d.qpos[ix[:, None] + np.arange(2)] = xy
                t.sim.forward()
                if any(c.dist < -0.001 for c in d.contact):
                    continue
                break
            else:
                raise RuntimeError("contact-free layout unavailable")
            np.testing.assert_allclose(t.xyz()[:, :2], xy[:2], atol=1e-6)
            np.testing.assert_allclose(
                d.body_xpos[bodies, :2], old[order, :2] + delta, atol=1e-6
            )
            labels = np.vstack([np.c_[xy, pos[:, 2]][:3], d.site_xpos[sites]])
            yield (
                front(t),
                labels.astype("f"),
                order.astype("i"),
                m.body_pos[bodies].copy(),
                theta,
            )
    finally:
        m.body_pos[bodies] = old
        m.body_quat[bodies] = orig
        d.qpos[ix[:, None] + np.arange(2)] = pos[:, :2]
        t.sim.forward()


def run(a):
    t = Table()
    a.folder.mkdir(exist_ok=True)
    try:
        for i in range(a.start, a.start + a.count):
            if i % a.workers != a.rank:
                continue
            path = a.folder / f"{i:04d}.npz"
            if path.exists():
                continue
            seed = 64909 + i
            init = varying(t.train_start(seed), seed, 0.025, 48209)
            image = pixels(t.reset(init))[0]
            err = float(np.abs(front(t).astype("f") - image).mean())
            assert err < 0.08
            _bodies, sites = indices(t)
            standard = t.sim.data.site_xpos[sites].copy()
            rgb, xyz, order, fixtures, theta = map(
                np.stack,
                zip(
                    *examples(t, np.random.default_rng(740337 + i), a.per), strict=True
                ),
            )
            # Test that moving a fixture changes actual pixels, not just labels.
            assert len({frozen(x) for x in rgb}) == a.per
            assert np.allclose(t.sim.data.site_xpos[sites], standard)
            assert np.abs(rgb.astype("f") - image).mean() > 0.5
            tmp = path.with_suffix(".partial.npz")
            np.savez(
                tmp,
                rgb=rgb,
                xyz=xyz,
                order=order,
                fixtures=fixtures,
                theta=theta,
                canonical=standard,
                reset=frozen(init),
                error=err,
            )
            tmp.replace(path)
            print(
                i,
                len(rgb),
                len(set(map(tuple, order))),
                hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                flush=True,
            )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=108)
    p.add_argument("--per", type=int, default=128)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
