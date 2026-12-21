"""Image-driven grasping and a shared, learned wrist-motion readout.
No object pose, BDDL, object labels or simulator state are passed to the actor.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch
from act import Infer
from compose_map import Motion, features, invert
from student import GAIN, OBJECT, ORIGIN, SIZE, SPAN


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16]


class Grab:
    def __init__(self, path):
        base = Infer(path, graph=False)
        self.model = base.model
        self.buf = base.buf
        self.card = {"encoder": digest(path), "encoder_params": base.count}

        def forward():
            plan, coord, aux = self.model(*self.buf)
            u = torch.cat(
                [
                    (plan[:, :, :6] * self.model.scale).clamp(-1.0, 1.0),
                    torch.where(plan[:, :, 6:7] > 0, 1.0, -1.0),
                ],
                dim=-1,
            )
            return torch.cat([u.flatten(), coord.flatten(), aux.flatten()])

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                plain = forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.z = forward()
        self.graph.replay()
        torch.testing.assert_close(self.z, plain, atol=1.0e-5, rtol=1.0e-4)

    def __call__(self, image, state, intent):
        cond = np.zeros(7, dtype="f")
        cond[:2] = intent[:2]
        for b, s in zip(self.buf, [image, state, cond], strict=True):
            b[0].copy_(torch.from_numpy(s))
        self.graph.replay()
        z = self.z.cpu().numpy()
        return z[:56].reshape(8, 7), z[56:65] * SIZE + OBJECT, z[65:]


class Deliver:
    def __init__(self, model, grab, threshold=0.0):
        self.grab = grab
        self.net = Motion().requires_grad_(False)
        f = model / "final.pt"
        self.cfg = json.loads((model / "fit.json").read_bytes())
        assert digest(f) == self.cfg["digest"]
        self.net.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
        self.net = self.net.to("cuda").eval()
        self.card = {
            **grab.card,
            **{k: self.cfg[k] for k in ("variant", "digest", "params", "seed")},
            "threshold": threshold,
        }
        self.threshold = threshold
        self.reset()
        self.net(torch.zeros((1, 23), device="cuda")).cpu()

    def reset(self):
        self.anchor = None
        self.item = None
        self.status = []

    def predict(self, packet):
        image, state, intent = packet
        assert state.shape == (25,) and intent.shape == (7,) and intent[6] == 0
        item = int(intent[:2].argmax())
        if self.item != item:
            self.anchor = None
            self.item = item
        dest = int(intent[2:6].argmax()) if intent[2:6].any() else -1
        grasp, xyz, logit = self.grab(image, state, intent)
        hand = state[:9] * SPAN + ORIGIN
        delta = state[9:12] * SPAN[:3] / 7
        previous = np.r_[state[18:24] * GAIN, state[24]]
        if self.anchor is None and logit[1] >= self.threshold:
            self.anchor = (hand.copy(), xyz[6:].copy())
        ready = self.anchor is not None and dest >= 0
        self.status.append([item, dest, float(logit[1]), int(ready), float(hand[2])])
        if not ready:
            return grasp
        ref, tray = self.anchor
        x, rot = features(
            np.array([item]),
            np.array([dest]),
            ref[None],
            tray[None],
            hand[None],
            delta[None],
            previous[None],
            self.cfg["geometry"],
            self.cfg["variant"],
            self.cfg["mode"],
        )
        y = self.net(torch.from_numpy(x).to("cuda")).cpu().numpy()
        return invert(y, rot)[0]


def remote(weights, model, threshold=0.0):
    from wire import Remote

    return Remote(
        "compose_actor.py",
        ["--weights", weights, "--model", *model, "--threshold", threshold],
        sys.executable,
        os.getenv("PYTHONPATH", ""),
    )


def serve(a, catalog=None):
    conn = Connection(a.sock)
    try:
        if catalog is None:
            grab = Grab(a.weights)
            policies = [Deliver(model, grab, a.threshold) for model in a.model]
            catalog = {p.card["variant"]: p for p in policies}
            assert len(catalog) == len(a.model)
        policy = None
        conn.send({"ready": True, "catalog": {k: v.card for k, v in catalog.items()}})
        while True:
            job = conn.recv()
            if job is None:
                break
            if isinstance(job, str):
                if job in catalog:
                    assert policy is None or not policy.status
                    policy = catalog[job]
                    conn.send(job)
                    continue
                assert job == "reset"
                conn.send(policy.status)
                policy.reset()
                continue
            state, marker = job
            assert marker is None and len(state) == 1
            start = time.perf_counter_ns()
            u = policy.predict(state[0])
            conn.send((u, start, time.perf_counter_ns()))
    except EOFError:
        pass
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True, nargs="+")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--sock", type=int, required=True)
    serve(p.parse_args())
