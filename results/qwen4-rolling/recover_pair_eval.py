"""Translation sensitivity at a fixed reobservation. Test both directions, then exchange only that view."""

import argparse
import os
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch

from coverage_replan import make
from coverage_run import get_model
from grip_query import Observe
from reaction_run import noise_for
from recover_eval import Serial, load_student
from revision_run import checksum, read, write


class Client(Serial):
    def __init__(self, a):
        self.a = a
        self.camera = Observe(a.model, a.capture)
        u, v = socket.socketpair()
        self.sim = subprocess.Popen(
            [
                str(a.simulator),
                "-u",
                str(Path(__file__).with_name("recover_pair_world.py")),
                "serve",
                str(a.base),
                str(a.check),
                "--sock",
                str(v.fileno()),
            ],
            pass_fds=(v.fileno(),),
            env={k: x for k, x in os.environ.items() if k != "SGLANG_API_KEY"},
        )
        v.close()
        self.conn = Connection(u.detach())

    def trial(self, row, k, arm, net, reference, chosen, first, root):
        raw, poses, states = self.msg("start", row["i"], k)
        assert raw == reference[0]
        np.testing.assert_array_equal(poses, reference[1])
        np.testing.assert_array_equal(states, reference[2])
        cmds = list(first[:3])
        hp = list(poses)
        hx = list(states)
        plan = []
        views = []
        context = []
        for j in range(3, 60):
            if j == 3 or j % 10 == 0:
                h = chosen if j == 3 else self.picture(raw, row)
                y = self.head(net, h, hp[-1], hp[-2], cmds[-1], 0.0, j)
                plan.append(y)
                context.append(h)
                views.append(checksum(raw))
                b = j
            u = y[j - b]
            raw, x, state = self.msg("act", u)
            hp.append(x)
            hx.append(state)
            cmds.append(u)
        scores = self.msg("score")
        p = root / (arm + ".npz")
        tmp = root / (arm + ".partial.npz")
        np.savez_compressed(
            tmp, states=hx, poses=hp, actions=cmds, plans=plan, hashes=views, h=context
        )
        tmp.replace(p)
        write(p.with_suffix(".json"), scores)
        print(
            arm,
            k,
            int(scores["lift"]),
            int(scores["first"] and scores["second"]),
            flush=True,
        )


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    rows = [r for r in read(a.base / "input/pairs.json") if r["division"] != "train"]
    nets = {name: load_student(a.fit, name) for name in ("clean", "mixed")}
    nets["before"] = make(get_model(a.base / "fit", "w8"))
    arms = ["before", "clean", "mixed", "clean_flip", "mixed_flip"]
    w = Client(a)
    try:
        allpairs = [r for r in read(a.cases) if r["status"] == ["ok", "ok"]]
        for j, r in enumerate(allpairs):
            if j % a.workers != a.rank:
                continue
            i = r["source"]
            row = rows[i]
            w.noise = noise_for(row["id"], 190)
            with np.load(
                a.check / f"{row['i']:03d}/initial.npz", allow_pickle=False
            ) as f:
                w.tick = int(f["tick"])
                first = f["first"].copy()
            ks = [2 * r["axis"], 2 * r["axis"] + 1]
            pre = [w.msg("start", row["i"], k) for k in ks]
            np.testing.assert_array_equal(pre[0][1], pre[1][1])
            assert pre[0][0] != pre[1][0]
            hs = [w.picture(data[0], row) for data in pre]
            for b, k in enumerate(ks):
                sub = a.dest / f"{i:02d}" / str(k)
                sub.mkdir(parents=True, exist_ok=True)
                for arm in arms:
                    if (sub / (arm + ".json")).exists():
                        continue
                    w.trial(
                        row,
                        k,
                        arm,
                        nets[arm.split("_")[0]],
                        pre[b],
                        hs[1 - b if arm.endswith("_flip") else b],
                        first,
                        sub,
                    )
            print("pair", j, i, r["axis"], flush=True)
    finally:
        w.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    for name in ["base", "check", "fit", "cases", "dest"]:
        p.add_argument(name, type=Path)
    p.add_argument("--simulator", type=Path, default=os.getenv("LP"))
    p.add_argument("--model", type=Path, default=os.getenv("Q4"))
    p.add_argument("--capture", type=Path, default=os.getenv("Q4_JOINT_CAPTURE"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    main(p.parse_args())
