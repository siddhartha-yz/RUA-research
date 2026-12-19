"""Post-hoc intervention on the nine rows of the butter action interface."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from encode import Encoder
from evaluate import checkpoint
from live import cuda, load_past
from observer_run import conditions
from policy import K
from reaction_run import (
    PLAN_SHA,
    Features,
    init_buffer,
    launch,
    noise_for,
    play,
    project,
)
from replay_action import Captured


class Cross:
    def __init__(self, first, other):
        self.first = first
        self.other = other

    def get(self, raw, changed):
        assert changed
        x, h, a, n = self.first.get(raw, True)
        y, k, b, m = self.other.get(raw, True)
        assert h == k and n == m == 124 and x.shape == y.shape == (9, 2048)
        return np.concatenate((x[:1], y[1:])), h, a and b, n


@torch.inference_mode()
def main():
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "features": "embeddings",
        "plan": "plan.json",
        "train": "train_tail",
        "out": "word_swap",
        "ref": "word_motion",
        "image": "fork.png",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.add_argument("--libero-python", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:19384/encode")
    a = p.parse_args()
    assert hashlib.sha256(a.plan.read_bytes()).hexdigest() == PLAN_SHA
    it = json.loads(a.plan.read_text())[15]
    assert it["task"] == "libero_object/t06"
    with Image.open(a.image) as image:
        digest = hashlib.sha256(image.tobytes()).hexdigest()
    path = a.data / it["folder"] / "physics" / (it["key"] + "_physics.npz")
    torch.backends.cuda.matmul.allow_tf32 = True
    encoder = Encoder(a.model, a.url)
    net = Captured(checkpoint(a.train / "full" / "repair-20261219" / "last.pt"))
    row, history, prev_pose, prev_action, _, _ = load_past(a, it)
    questions = conditions(row)
    a.out.mkdir(parents=True, exist_ok=False)
    noise = noise_for(it["key"], 60)
    conn, proc = launch(a.libero_python)
    try:
        conn.send(("history", it["task"], str(path)))
        tag, images = conn.recv()
        assert tag == "history" and len(images) == K
        prior = Features(encoder, row)
        fresh = init_buffer(
            net,
            [project(net, prior.get(rgb, False)[0]) for rgb in images],
            [cuda(s)[None] for s in history],
            [cuda([0.0])] * K,
            noise,
        )
        pools = {
            k: Features(encoder, {"initial": v[0], "new": v[1]})
            for k, v in questions.items()
            if k in ("recorded", "direct")
        }
        with (a.out / "episodes.jsonl").open("x") as log:
            for seq, prefix in enumerate(["", "redo_"]):
                names = ["recorded", "direct"][:: 1 - 2 * seq]
                for left in names:
                    right = next(v for v in names if v != left)
                    arm = prefix + "last_" + left
                    rec = play(
                        conn,
                        net,
                        Cross(pools[left], pools[right]),
                        it,
                        path,
                        a.out,
                        15,
                        arm,
                        60,
                        noise,
                        fresh,
                        prev_pose,
                        prev_action,
                        condition="now",
                    )
                    with np.load(a.out / ("015_" + arm + "_policy.npz")) as z:
                        assert z["digests"][0] == digest
                        for name, idx in [(left, slice(0, 1)), (right, slice(1, 9))]:
                            with np.load(
                                a.ref / ("015_" + prefix + name + "_policy.npz")
                            ) as ref:
                                assert np.array_equal(
                                    z["first"][idx], ref["first"][idx]
                                )
                    log.write(json.dumps(rec, allow_nan=False) + "\n")
                    log.flush()
                    print("SWAP", arm, round(rec["elapsed"], 2), flush=True)
        conn.send(("close",))
    finally:
        conn.close()
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=20)
    if proc.returncode:
        raise RuntimeError("Simulator process failed")


if __name__ == "__main__":
    main()
