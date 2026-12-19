"""Render PNG textures using the pre-3.3.3 color convention, in a private subprocess only."""

import argparse
import hashlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from coverage_cases import read, save
from world import initialize, make_env, views


def linear():
    from robosuite.utils.binding_utils import MjSim

    create = MjSim.from_xml_string

    @classmethod
    def from_xml(cls, xml):
        root = ET.fromstring(xml)
        textures = [
            tag
            for tag in root.findall(".//asset/texture")
            if tag.get("file", "").lower().endswith(".png")
        ]
        assert any(t.get("name") == "texplane" for t in textures)
        for tex in textures:
            assert tex.get("colorspace") is None
            tex.set("colorspace", "linear")
        return create(ET.tostring(root, encoding="unicode"))

    MjSim.from_xml_string = from_xml


def audit(a):
    import mujoco

    from tail_replay import replay

    plans = sorted(read(a.root / "input/pairs.json"), key=lambda x: (x["task"], x["i"]))
    assert len(plans) == 32
    a.out.mkdir(exist_ok=False, parents=True)
    metrics = []
    for version in ("before", "linear"):
        if version == "linear":
            linear()
        env = None
        previous = None
        try:
            for row in plans:
                stem = f"{row['i']:03d}"
                if row["task"] != previous:
                    if env is not None:
                        env.close()
                    previous = row["task"]
                    env = make_env(previous, 10, True)
                env.seed(2026)
                env.reset()
                with np.load(
                    a.root / "input/pairs" / (stem + ".npz"), allow_pickle=False
                ) as f:
                    obs = initialize(env, f["sim"][-1], f["pre"][-10:])
                    rgb = views(obs)[::-1].copy()
                    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                    if version == "before":
                        d = a.root / "tracks" / stem / "s2go"
                        if not (d / "policy.npz").exists():
                            d = a.root / "archive" / stem / "s2go"
                        with np.load(d / "policy.npz", allow_pickle=False) as b:
                            assert digest == b["digests"][0]
                    # Re-run the same first second independently with both renderers.
                    replay(
                        env,
                        f["sim"][-1],
                        f["pre"][-10:],
                        f["a1"][:10],
                        a.out / f"{stem}_{version}.npz",
                    )
                with (
                    np.load(
                        a.out / f"{stem}_{version}.npz", allow_pickle=False
                    ) as generated,
                    np.load(
                        a.root / f"demos/{stem}/demogo/sim.npz", allow_pickle=False
                    ) as recorded,
                ):
                    for k in ("poses", "motion"):
                        assert np.array_equal(
                            generated[k], recorded[k][: len(generated[k])]
                        ), (version, stem, k)
                with Image.open(a.root / "pictures" / (stem + ".png")) as ref:
                    delta = np.abs(np.asarray(ref, dtype=float) - rgb)
                Image.fromarray(rgb).save(a.out / f"{stem}_{version}.png")
                metrics.append(
                    {
                        "i": row["i"],
                        "mode": version,
                        "digest": digest,
                        "mae": float(delta.mean()),
                        "external": float(delta[:, :200].mean()),
                        "wrist": float(delta[:, 200:].mean()),
                        "exact": float((delta == 0).mean()),
                        "replay": True,
                    }
                )
        finally:
            if env is not None:
                env.close()
        print(
            version,
            len(metrics),
            np.median([r["mae"] for r in metrics if r["mode"] == version]),
            flush=True,
        )
    save(a.out / "audit.json", {"mujoco": mujoco.__version__, "rows": metrics})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if len(sys.argv) == 3 and sys.argv[1] == "--world":
        import reaction_world

        sys.argv = [sys.argv[0], sys.argv[2]]
        linear()
        reaction_world.main()
    else:
        p = argparse.ArgumentParser(description=__doc__)
        for k in ("root", "out"):
            p.add_argument("--" + k, type=Path, required=True)
        audit(p.parse_args())
