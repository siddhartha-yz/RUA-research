"""Reopen the previously matched pre-contact prefixes; evaluate without the teacher."""

import argparse
import fcntl
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from coverage_replan import make
from policy import Expert
from revision_run import Worker, read, when


class Serial(Worker):
    def picture(self, *args):
        with (self.a.capture / "request.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return super().picture(*args)


def load_student(folder, name):
    if name not in ["clean", "mixed"]:
        raise ValueError(name)
    model = Expert(dim=512).cuda()
    model.load_state_dict(
        torch.load(folder / (name + ".pt"), map_location="cuda", weights_only=True),
        strict=True,
    )
    model.eval()
    return make(model)


def verify_origin(folder, src):
    with (
        np.load(folder / "fresh.npz", allow_pickle=False) as z,
        np.load(src / "fresh.npz", allow_pickle=False) as base,
    ):
        time = int(base["stamps"][1])
        assert int(z["stamps"][1]) == time
        np.testing.assert_array_equal(z["extra"], base["extra"])
        for key in ["poses", "states", "hashes"]:
            np.testing.assert_array_equal(z[key][: time + 1], base[key][: time + 1])
        for key in ["actions", "switches"]:
            np.testing.assert_array_equal(z[key][:time], base[key][:time])
        np.testing.assert_array_equal(z["plans"][0], base["plans"][0])


def jobs(base, check):
    rows = [x for x in read(base / "input/pairs.json") if x["division"] != "train"]
    assert len(rows) == 13
    assert [r["i"] for r in rows] == sorted(r["i"] for r in rows)
    group = []
    for r in rows:
        for k in range(9):
            f = check / f"{r['i']:03d}" / f"{k:02d}"
            s = read(f / "keep.json")
            if s["blocked"] or s["event"] is None:
                continue
            t = when(s["event"])
            assert read(f / "fresh.json")["extra"] == t
            group.append((r, k, t))
    assert len(group) == 58 and sum(k < 8 for r, k, t in group) == 52
    return group


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    group = jobs(a.base, a.check)
    variants = {m: load_student(a.fit, m) for m in a.arms}
    a.dest.mkdir(exist_ok=True, parents=True)
    w = Serial(a)
    current = None
    try:
        for j, (r, k, t) in enumerate(group):
            if j % a.workers != a.rank:
                continue
            tag = f"{r['i']:03d}"
            src = a.check / tag / f"{k:02d}"
            if tag != current:
                assert (a.check / tag / "initial.npz").exists()
                w.prepare(r, "w8", a.check)
                current = tag
            for name, net in variants.items():
                w.net = net
                w.root = a.dest / name / tag
                folder = w.root / f"{k:02d}"
                folder.mkdir(parents=True, exist_ok=True)
                if not (folder / "keep.npz").exists():
                    shutil.copyfile(src / "keep.npz", folder / "keep.npz")
                out = w.play(k, "fresh", t)
                verify_origin(folder, src)
                assert out["event"] == read(src / "keep.json")["event"]
                print(
                    j,
                    name,
                    t,
                    int(out["score"]["lift"]),
                    int(out["score"]["first"] and out["score"]["second"]),
                    flush=True,
                )
    finally:
        w.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    for k in ("base", "check", "fit", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--lead", type=int, default=6)
    p.add_argument("--arms", nargs="+", default=["clean", "mixed"])
    p.add_argument("--model", type=Path, default=os.getenv("Q4"))
    p.add_argument("--simulator", type=Path, default=os.getenv("LP"))
    p.add_argument("--capture", type=Path, default=os.getenv("Q4_JOINT_CAPTURE"))
    main(p.parse_args())
