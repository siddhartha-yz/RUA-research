"""One live, shared-prefix control/monitor run under the paused-clock protocol.

The GPU supplies the action features before the answer is generated. Send each
new action as soon as possible. To preserve the one-client instrumentation,
the *next* observation is held until the current monitoring request returns.
"""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import requests
import torch
from PIL import Image

from corpus import local_inputs
from encode import Encoder, pack_unfiltered
from evaluate import checkpoint
from live import cuda
from policy import K
from reaction_run import init_buffer, launch, noise_for, project
from replay_action import Captured
from same_h_client import generate

N = 130


def get_features(capture, job):
    # The npz writer opens with O_EXCL. A reader can arrive before the ZIP
    # directory has been written. Never use a partial file or an old label.
    stop = time.monotonic() + 120
    while time.monotonic() < stop:
        if job.done():
            job.result()  # propagate a failed RPC only
            if not capture.is_file():
                raise RuntimeError("No control features")
        if capture.is_file():
            try:
                with np.load(capture, allow_pickle=False) as z:
                    x = z["h"]
                assert (
                    x.shape == (9, 2048)
                    and x.dtype == np.float32
                    and np.isfinite(x).all()
                )
                return x
            except (BadZipFile, EOFError, ValueError):
                if job.done():
                    raise
        time.sleep(0.001)
    raise TimeoutError("Control feature file did not close")


@torch.inference_mode()
def control(a, conn, s, pool):
    item = json.loads(a.plan.read_text())[16]
    assert item["task"] == "libero_object/t07"
    text = next(
        r for r in json.loads((a.batch / "inputs.json").read_text()) if r["n"] == 16
    )
    key = item["key"]
    with np.load(
        a.data / item["folder"] / "targets" / (key + ".npz"), allow_pickle=False
    ) as z:
        poses, pre = z["past_state"], z["past"]
    with np.load(a.past, allow_pickle=False) as z:
        past = z["features"]
    history = local_inputs(poses[-11:-1], poses[-12:-2], pre[-11:-1])
    previous = poses[-2]
    cmd = pre[-1]
    path = a.physics / item["folder"] / "physics" / (key + "_physics.npz")
    torch.backends.cuda.matmul.allow_tf32 = True
    enc = Encoder(a.model)
    net = Captured(checkpoint(a.checkpoint))
    noise = noise_for(key, N)
    age = cuda([0.0])
    buf, depth = init_buffer(
        net,
        [project(net, x) for x in past],
        [cuda(v)[None] for v in history],
        [age] * K,
        noise,
    )
    assert len(past) == len(history) == K
    conn.send(("run", item["task"], str(path), N, str(a.out / "sim.npz")))
    states, commands, digests, heads = [], [], [], []
    with (a.out / "monitor.jsonl").open("x") as log:
        for j in range(N):
            op, tick, raw, state = conn.recv()
            assert (op, tick) == ("obs", j)
            start = time.perf_counter_ns()
            name = f"live_{j:03d}"
            image = Image.frombuffer("RGB", (400, 200), raw, "raw", "RGB", 0, 1)
            future = pool.submit(
                generate,
                s,
                enc,
                a.capture,
                name,
                pack_unfiltered(image),
                text["initial"],
                text["new"][1],
                "name",
                4,
            )
            x = get_features(a.capture / (name + ".npz"), future)
            ready = time.perf_counter_ns()
            current = np.asarray(state)
            local = cuda(local_inputs(current, previous, cmd))[None]
            action, buf, depth = net.step(
                project(net, x),
                local,
                age,
                buf,
                depth,
                noise[:, 2 * K + j : 2 * K + j + 1],
            )
            cmd = action[0].cpu().numpy().copy()
            conn.send(("command", j, cmd.tolist()))
            sent = time.perf_counter_ns()
            previous = current
            states.append(current)
            commands.append(cmd)
            digests.append(hashlib.sha256(raw).hexdigest())
            heads.append(x[0].copy())
            # Serialize requests only after dispatch. No language output enters net.step.
            answer = future.result()
            assert answer["exact_logits"]
            answer.update(j=j, start_ns=start, ready_ns=ready, sent_ns=sent)
            log.write(json.dumps(answer, allow_nan=False) + "\n")
            log.flush()
            if j % 10 == 0 or j == N - 1:
                print(
                    j,
                    "sent before full response",
                    sent < answer["received_ns"],
                    flush=True,
                )
        assert conn.recv() == ("done", N * 50)
    np.savez_compressed(
        a.out / "policy.npz",
        actions=commands,
        states=states,
        last=heads,
        digests=digests,
    )


def main(a):
    a.out.mkdir(exist_ok=False, parents=True)
    assert a.capture.is_dir() and not (a.capture / "current.json").exists()
    assert not list(a.capture.glob("live_*.npz"))
    conn, proc = launch(a.simulator)
    try:
        with requests.Session() as session, ThreadPoolExecutor(max_workers=1) as pool:
            session.headers.update(
                Authorization="Bearer " + os.environ["SGLANG_API_KEY"]
            )
            session.trust_env = False
            control(a, conn, session, pool)
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "physics",
        "plan",
        "past",
        "checkpoint",
        "batch",
        "model",
        "capture",
        "simulator",
        "out",
    ):
        parser.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(parser.parse_args())
