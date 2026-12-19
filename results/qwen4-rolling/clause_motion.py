"""Closed loop edits of only the second utterance or omission of old text, using stored pre-takeover features."""

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from clause import CASES, EDITS, subset, variants
from encode import Encoder
from evaluate import checkpoint
from live import cuda, load_past
from policy import K
from reaction_run import Features, init_buffer, launch, noise_for, play, project
from replay_action import Captured


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "features": "embeddings",
        "plan": "plan.json",
        "train": "train_tail",
        "baseline": "reaction",
        "out": "clause_motion",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--libero-python", required=True)
    p.add_argument("--url", default="http://127.0.0.1:19384/encode")
    a = p.parse_args()
    rows = subset(a.plan, a.data)
    plan = json.loads(a.plan.read_text())
    torch.backends.cuda.matmul.allow_tf32 = True
    enc = Encoder(a.model, a.url)
    net = Captured(checkpoint(a.train / "full" / "repair-20261219" / "last.pt"))
    a.out.mkdir(parents=True, exist_ok=False)
    conn, proc = launch(a.libero_python)
    try:
        with (a.out / "episodes.jsonl").open("x") as log:
            for i in CASES:
                it = plan[i]
                key = it["key"]
                path = a.data / it["folder"] / "physics" / (key + "_physics.npz")
                row, history, pose, action, _, _ = load_past(a, it)
                assert variants(row) == variants(rows[i])
                with np.load(a.baseline / f"{i:03d}_past.npz", allow_pickle=False) as z:
                    past = z["features"]
                assert past.shape == (K, 9, 2048)
                with np.load(
                    a.baseline / f"{i:03d}_now_policy.npz", allow_pickle=False
                ) as z:
                    n = len(z["actions"])
                    image = z["digests"][0]
                    state = z["states"][0]
                noise = noise_for(key, n)
                fresh = init_buffer(
                    net,
                    [project(net, x) for x in past],
                    [cuda(s)[None] for s in history],
                    [cuda([0.0])] * K,
                    noise,
                )
                edits = list(EDITS)
                random.Random(918315 + i).shuffle(edits)
                for name in edits:
                    first, second = variants(row)[name]
                    features = Features(enc, {"initial": first, "new": second})
                    rec = play(
                        conn,
                        net,
                        features,
                        it,
                        path,
                        a.out,
                        i,
                        name,
                        n,
                        noise,
                        fresh,
                        pose,
                        action,
                        condition="now" if second else "keep",
                    )
                    with np.load(
                        a.out / f"{i:03d}_{name}_policy.npz", allow_pickle=False
                    ) as z:
                        assert z["digests"][0] == image
                        assert np.array_equal(z["states"][0], state)
                    log.write(json.dumps(rec, allow_nan=False) + "\n")
                    log.flush()
                    print("EDIT", i, name, n, round(rec["elapsed"], 3), flush=True)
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
