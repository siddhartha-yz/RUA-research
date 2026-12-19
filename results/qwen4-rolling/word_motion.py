"""Run the ten utterance cases of observer_run on the same scene with and without a fresh buffer."""

import argparse
import hashlib
import json
import random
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
from readonly_lm import ReadOnly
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
        "out": "word_motion",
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
    n = 60
    torch.backends.cuda.matmul.allow_tf32 = True
    encoder = Encoder(a.model, a.url)
    net = Captured(checkpoint(a.train / "full" / "repair-20261219" / "last.pt"))
    row, history, prev_pose, prev_action, _, _ = load_past(a, it)
    questions = conditions(row)
    a.out.mkdir(parents=True, exist_ok=False)
    noise = noise_for(it["key"], n)
    conn, proc = launch(a.libero_python)
    observer = None
    try:
        observer = ReadOnly(a.model, a.out / "raw_lm.jsonl")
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
        trials = [(key, prefix) for key in questions for prefix in ("", "redo_")]
        random.Random(702154).shuffle(trials)
        trials.extend([("recorded", "check_"), ("direct", "check_")])
        with (a.out / "episodes.jsonl").open("x") as log:
            for key, prefix in trials:
                if prefix == "check_" and observer is not None:
                    observer.close()
                    (a.out / "dropped.json").write_text(json.dumps(observer.dropped))
                    observer = None
                first, second, _ = questions[key]
                arm = prefix + key
                features = Features(encoder, {"initial": first, "new": second})
                rec = play(
                    conn,
                    net,
                    features,
                    it,
                    path,
                    a.out,
                    15,
                    arm,
                    n,
                    noise,
                    fresh,
                    prev_pose,
                    prev_action,
                    condition="now" if second else "keep",
                    observer=observer,
                )
                dest = a.out / ("015_" + arm + "_policy.npz")
                with np.load(dest, allow_pickle=False) as r:
                    assert r["digests"][0] == digest
                    if prefix == "check_":
                        with np.load(
                            a.out / ("015_" + key + "_policy.npz"), allow_pickle=False
                        ) as ref:
                            rec["equal_actions"] = int(
                                (r["actions"] == ref["actions"]).all(1).sum()
                            )
                            rec["equal_images"] = int(
                                (r["digests"] == ref["digests"]).sum()
                            )
                            rec["equal_features"] = int(
                                (r["last"] == ref["last"]).all(1).sum()
                            )
                log.write(json.dumps(rec, allow_nan=False) + "\n")
                log.flush()
                print(
                    "WORD",
                    arm,
                    round(rec["elapsed"], 2),
                    rec.get("equal_actions", "-"),
                    flush=True,
                )
        conn.send(("close",))
    finally:
        conn.close()
        if observer is not None:
            observer.close()
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=20)
    if proc.returncode:
        raise RuntimeError("Simulator process failed")


if __name__ == "__main__":
    main()
