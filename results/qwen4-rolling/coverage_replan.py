"""Two autonomous schedules using precisely the same 1 Hz imagery setup as the rolling head."""

import argparse
import random
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_run import FIRST_SEED, assignment, get_model

NETS = ("s2", "only2", "s8", "only8")
MODES = ("first", "block")


def make(net):
    import torch

    from replay_action import Captured

    class Full(Captured):
        @torch.inference_mode()
        def __init__(self, model):
            super().__init__(model)
            self.fargs = [u.clone() for u in self.args[:4]]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    self.net.full(*self.fargs)
            torch.cuda.current_stream().wait_stream(s)
            self.fgraph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.fgraph, stream=s):
                self.fout = self.net.full(*self.fargs)
            assert torch.equal(
                self.net.full(*self.fargs), self.full(*[u.clone() for u in self.fargs])
            )

        @torch.inference_mode()
        def full(self, *values):
            for src, dst in zip(values, self.fargs, strict=True):
                assert src.shape == dst.shape and src.dtype == dst.dtype
                dst.copy_(src)
            self.fgraph.replay()
            return self.fout.clone()

    return Full(net)


def verify(c, stem, tag, arm, features):
    baseline = c / ("light" if tag == "s2" else "focus") / stem / (tag + "slow" + arm)
    n = 140 if arm == "go" else 60
    first = None
    for mode in MODES:
        name = tag + mode + arm
        folder = c / "replan" / stem / name
        if not (folder / "complete.json").exists():
            return False
        proposals = np.load(folder / "proposals.npy", allow_pickle=False)
        assert proposals.shape == (n if mode == "first" else n // 10, 10, 7)
        assert np.isfinite(proposals).all() and np.max(abs(proposals)) <= 1
        if first is None:
            first = proposals[0]
        assert np.array_equal(first, proposals[0])

        def start(path, features=features, stem=stem):
            return np.load(
                features / f"linear{stem}_{path.name}_000.npy", allow_pickle=False
            )

        assert np.array_equal(start(folder), start(baseline))
        with (
            np.load(folder / "policy.npz", allow_pickle=False) as f,
            np.load(baseline / "policy.npz", allow_pickle=False) as b,
            np.load(folder / "sim.npz", allow_pickle=False) as z,
        ):
            for k in ("states", "last", "digests"):
                assert np.array_equal(f[k][0], b[k][0])
            assert np.array_equal(f["states"], z["poses"][:-1])
            assert np.array_equal(f["actions"], f["predictions"])
            expected = proposals[:, 0] if mode == "first" else proposals.reshape(-1, 7)
            assert np.array_equal(expected, f["actions"])
            assert np.array_equal(f["last"], f["last"][::10].repeat(10, axis=0))
            for t in range(0, n, 10):
                vec = np.load(
                    features / f"linear{stem}_{name}_{t:03d}.npy", allow_pickle=False
                )
                assert np.array_equal(vec[0], f["last"][t])
    return True


def main(a):
    import torch

    from coverage_focus import get_focus
    from coverage_light import launch
    from grip_live import run

    torch.backends.cuda.matmul.allow_tf32 = True
    rows = read(a.inp / "pairs.json")
    owners = assignment(rows)
    nets = {
        tag: make(
            (get_focus if tag.startswith("only") else get_model)(a.fit, tag, FIRST_SEED)
        )
        for tag in NETS
    }
    rng = random.Random(9810 + a.worker)
    conn, proc = launch(a.simulator)
    try:
        for row in sorted(rows, key=lambda r: (r["task"], r["i"])):
            i = row["i"]
            if owners[i] != a.worker:
                continue
            stem = f"{i:03d}"
            a.dest = a.root / "replan" / stem
            a.dest.mkdir(parents=True, exist_ok=True)
            jobs = [
                (tag, mode, arm)
                for tag in NETS
                for mode in MODES
                for arm in ("stay", "go")
            ]
            rng.shuffle(jobs)
            for tag, mode, arm in jobs:
                name = tag + mode + arm
                a.names = [name]
                if not (a.dest / name / "complete.json").is_file():
                    run(
                        a,
                        conn,
                        {**row, "original": None},
                        nets[tag],
                        {name: row["new"] if arm == "go" else ""},
                        series_steps=140 if arm == "go" else 60,
                        linear_png=True,
                        image_every=10,
                        schedule=mode,
                    )
            for tag in NETS:
                for arm in ("go", "stay"):
                    assert verify(a.root, stem, tag, arm, a.capture)
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def compact(c, rows):
    from coverage_extract import record

    owners = assignment(rows)
    out = []
    joints = read(c / "locations.json")
    for row in rows:
        i = row["i"]
        stem = f"{i:03d}"
        features = c / f"worker{owners[i]}/capture"
        r = {"i": i}
        with np.load(c / f"origins/{stem}.npz", allow_pickle=False) as z:
            ix = joints[row["task"]][row["object"] + "_joint0"]
            home = z["state"][0, ix : ix + 3]
            initial = z["state"][-1]
        for tag in NETS:
            r[tag] = {}
            for arm in ("go", "stay"):
                assert verify(c, stem, tag, arm, features)
            for mode in MODES:
                d = r[tag][mode] = {}
                for arm, n in (("go", 140), ("stay", 60)):
                    key = stem + "/" + tag + mode + arm
                    d[arm] = record(key, c / "replan", c / "replanned", n)
                    with np.load(
                        c / "replan" / key / "sim.npz", allow_pickle=False
                    ) as z:
                        m = z["motion"]
                        assert np.allclose(m[0], initial, atol=1e-9, rtol=0)
                        if arm == "go":
                            j = d["go"]["held_last_ms"] // 20
                            d["go"]["gap_mm"] = round(
                                float(
                                    1000 * np.linalg.norm(m[-1, ix : ix + 2] - home[:2])
                                ),
                                4,
                            )
                            d["go"]["height_mm"] = round(
                                float(1000 * (m[j, ix + 2] - home[2])), 4
                            )
                        d[arm]["hand_1s_mm"] = z["poses"][10, :3] * 1000
                d["mm"] = round(
                    float(
                        np.linalg.norm(
                            d["go"].pop("hand_1s_mm") - d["stay"].pop("hand_1s_mm")
                        )
                    ),
                    5,
                )
        out.append(r)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "fit", "model", "capture", "simulator", "inp"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--worker", type=int, required=True, choices=(1, 2, 3))
    if not __debug__:
        raise ValueError("Enable assertions.")
    main(p.parse_args())
