"""Closed-loop diagnostic with a paused clock. The model never sees future images."""

import argparse
import hashlib
import json
import random
import socket
import subprocess
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch

from corpus import local_inputs
from encode import Encoder
from evaluate import checkpoint
from experiment import noise_bank
from live import cuda, load_past
from policy import K
from replay_action import Captured

PLAN_SHA = "598ce79561cd77fc239ed11b9a7261fe06eba6da13bf321d02734923347a71aa"
# First usable tick of the second utterance; None means no second utterance.
ARMS = {
    "keep": None,
    "now": 0,
    "one": 1,
    "two": 2,
    "old_keep": None,
    "old_now": 0,
    "redo_keep": None,
    "redo_now": 0,
}


def launch(interpreter):
    a, b = socket.socketpair()
    proc = subprocess.Popen(
        [
            interpreter,
            "-u",
            str(Path(__file__).with_name("reaction_world.py")),
            str(b.fileno()),
        ],
        pass_fds=(b.fileno(),),
    )
    b.close()
    return Connection(a.detach()), proc


class Features:
    def __init__(self, encoder, row):
        self.encoder = encoder
        self.row = row
        self.data = {}
        self.busy_ms = 0.0

    def get(self, raw, changed):
        digest = hashlib.sha256(raw).hexdigest()
        # Only within an initial state: exact same bytes, same utterance(s).
        key = (digest, changed)
        hit = key in self.data
        if not hit:
            image = np.frombuffer(raw, dtype=np.uint8).reshape(200, 400, 3)
            f, info = self.encoder.get(
                image, self.row["initial"], self.row["new"] if changed else ""
            )
            self.data[key] = f, info
            self.busy_ms += info["total"]
        f, info = self.data[key]
        return f, digest, hit, info["n"]


def noise_for(key, n):
    seed = int.from_bytes(
        hashlib.sha256((key + "/wall-roll").encode()).digest()[:4], "big"
    )
    return torch.cat(
        [
            noise_bank(1, "cuda", seed + j)
            for j in range(1 + (n - K + 3 * K - 1) // (3 * K))
        ],
        dim=1,
    )


def init_buffer(net, hist, local, ages, noise):
    buf = noise[:, :K].clone()
    depth = torch.zeros(1, dtype=torch.long, device="cuda")
    for j in range(K):
        _, buf, depth = net.step(
            hist[j], local[j], ages[j], buf, depth, noise[:, K + j : K + j + 1]
        )
    return buf, depth


def project(net, x):
    return net.project(cuda(x)[None])


def play(
    conn,
    net,
    features,
    item,
    path,
    out,
    i,
    arm,
    n,
    noise,
    init,
    prev_pose,
    prev_action,
    *,
    condition=None,
    observer=None,
):
    label = f"{i:03d}_{arm}"
    start = time.monotonic()
    conn.send(("run", item["task"], str(path), n, str(out / (label + ".npz"))))
    switch = ARMS[arm if condition is None else condition]
    buf, depth = (v.clone() for v in init)
    age = cuda([0.0])
    actions = []
    states = []
    used = []
    words = []
    digests = []
    positions = []
    last = []
    first = None
    for j in range(n):
        tag, tick, raw, current = conn.recv()
        assert (tag, tick) == ("obs", j)
        current = np.asarray(current)
        changed = switch is not None and j >= switch
        x, digest, hit, count = features.get(raw, changed)
        if j == 0:
            first = x.copy()
        # Read-only copy of the exact final-position representation. No observer feedback.
        last.append(x[0].copy())
        states.append(current)
        used.append(hit)
        words.append(changed)
        digests.append(digest)
        positions.append(count)
        h = project(net, x)
        local = cuda(local_inputs(current, prev_pose, prev_action))[None]
        if j == 0 and arm.startswith("redo_"):
            buf, depth = init_buffer(net, [h] * K, [local] * K, [age] * K, noise)
        a, buf, depth = net.step(
            h, local, age, buf, depth, noise[:, 2 * K + j : 2 * K + j + 1]
        )
        command = a[0].cpu().numpy().copy()
        actions.append(command)
        conn.send(("command", j, command.tolist()))
        if observer is not None:
            observer.submit(label, j, x[0])
        prev_pose = current
        prev_action = command
    tag, inner = conn.recv()
    assert (tag, inner) == ("done", n * 50)
    np.savez_compressed(
        out / (label + "_policy.npz"),
        actions=actions,
        states=states,
        used=used,
        words=words,
        digests=digests,
        positions=positions,
        last=last,
        first=first,
    )
    return {
        "index": i,
        "arm": arm,
        "n": n,
        "hits": sum(used),
        "elapsed": time.monotonic() - start,
    }


def run(a, conn, net, encoder, plan, lengths, indices):
    start = time.monotonic()
    with (a.out / "episodes.jsonl").open("x") as log:
        for i in indices:
            it = plan[i]
            key = it["key"]
            n = lengths[key, 0]
            path = a.data / it["folder"] / "physics" / (key + "_physics.npz")
            row, history, prior_pose, prior_action, age0, old = load_past(a, it)
            features = Features(encoder, row)
            noise = noise_for(key, n)
            conn.send(("history", it["task"], str(path)))
            tag, images = conn.recv()
            assert tag == "history" and len(images) == K
            past = np.stack([features.get(raw, False)[0] for raw in images])
            np.savez_compressed(
                a.out / f"{i:03d}_past.npz", features=past, old=old, age=age0
            )
            local = [cuda(s)[None] for s in history]
            fresh = init_buffer(
                net, [project(net, x) for x in past], local, [cuda([0.0])] * K, noise
            )
            legacy = init_buffer(
                net,
                [project(net, old)] * K,
                local,
                [cuda([age0 - 1 + j * 0.1]) for j in range(K)],
                noise,
            )
            arms = list(ARMS)
            random.Random(701330 + i).shuffle(arms)
            for arm in arms:
                rec = play(
                    conn,
                    net,
                    features,
                    it,
                    path,
                    a.out,
                    i,
                    arm,
                    n,
                    noise,
                    legacy if arm.startswith("old_") else fresh,
                    prior_pose,
                    prior_action,
                )
                log.write(json.dumps(rec, allow_nan=False) + "\n")
                log.flush()
                print(
                    "DONE",
                    i,
                    arm,
                    n,
                    rec["hits"],
                    round(rec["elapsed"], 2),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            print("FORK", i, len(features.data), round(features.busy_ms, 2), flush=True)


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "features": "embeddings",
        "plan": "plan.json",
        "pack": "pack",
        "train": "train_tail",
        "out": "reaction",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.add_argument("--libero-python", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--indices", type=int, nargs="+")
    a = p.parse_args()
    assert hashlib.sha256(a.plan.read_bytes()).hexdigest() == PLAN_SHA
    plan = json.loads(a.plan.read_text())
    lengths = {
        (r["key"], r["branch"]): r["n"]
        for f in a.pack.glob("train-*/complete.json")
        for r in json.loads(f.read_text())
    }
    assert len(plan) == 24 and all(
        lengths[it["key"], 0] == lengths[it["key"], 1] for it in plan
    )
    indices = a.indices or [15, *[i for i in range(len(plan)) if i != 15]]
    assert len(set(indices)) == len(indices) and set(indices) <= set(range(24))
    torch.backends.cuda.matmul.allow_tf32 = True
    encoder = Encoder(a.model)
    net = Captured(checkpoint(a.train / "full" / "repair-20261219" / "last.pt"))
    a.out.mkdir(parents=True, exist_ok=False)
    conn, proc = launch(a.libero_python)
    try:
        run(a, conn, net, encoder, plan, lengths, indices)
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
