"""Only calibrated visual/arm inputs and the language activations cross this policy boundary."""

import argparse
import json
import os
import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
from demos import pixels
from scene import camera
from student import Policy, proprio


def form(obs, past, previous, language):
    hand = camera(obs, "")["hand"]
    state = proprio(hand, past if past is not None else hand, previous)
    condition = np.array(language, dtype="f")
    assert condition.shape in ((7,), (2048,), (4096,)) and np.isfinite(condition).all()
    return (pixels(obs), state, condition), hand


class Infer:
    def __init__(self, path, graph=True, progress="none"):
        import torch

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cfg = json.loads((path.parent / "fit.json").read_text())
        self.condition_width = cfg.get("language_width", 7)
        self.cut = cfg.get("pickup", "none")
        self.style = cfg.get("style", "none")
        self.nstate = 25
        if cfg.get("decoder") == "basket":
            from bag_model import NSTATE, BasketPolicy

            self.nstate = NSTATE
            m = BasketPolicy(cfg["width"], cfg["blocks"], cfg["mode"])
        else:
            m = Policy(cfg["width"], cfg["blocks"], self.condition_width)
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if progress != "none":
            m.enable_history(progress)
        self.model = (
            m.requires_grad_(False)
            .eval()
            .to(device="cuda", memory_format=torch.channels_last)
        )
        self.graph = None
        self.buf = [
            torch.zeros(shape, dtype=dtype, device="cuda")
            for shape, dtype in (
                ((1, 2, 128, 128, 3), torch.uint8),
                ((1, self.nstate), torch.float32),
                ((1, self.condition_width), torch.float32),
            )
        ]
        self.buf[-1][0, 0] = 1.0
        if graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(6):
                    a = m.act(*self.buf)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.act = m.act(*self.buf)
            if progress != "none":
                m.reset_history()
                a = m.act(*self.buf)
                m.reset_history()
            self.graph.replay()
            torch.testing.assert_close(self.act, a, atol=1.0e-5, rtol=1.0e-4)
            if progress != "none":
                m.reset_history()
        self.count = cfg["params"]

    def predict(self, v):
        import torch

        for dest, source in zip(self.buf, v, strict=True):
            assert tuple(dest.shape[1:]) == source.shape
            dest[0].copy_(torch.from_numpy(source))
        if self.graph is not None:
            self.graph.replay()
            result = self.act
        else:
            result = self.model.act(*self.buf)
        return result[0].cpu().numpy()


def open_actor(weights, progress="none"):
    from wire import Remote

    return Remote(
        "act.py",
        ["--weights", weights, "--progress", progress],
        sys.executable,
        os.getenv("PYTHONPATH", ""),
    )


def serve(a):
    import torch

    conn = Connection(a.sock)
    try:
        policy = Infer(a.weights, progress=a.progress)
        policy.predict(
            (
                np.zeros((2, 128, 128, 3), "u1"),
                np.zeros(policy.nstate, "f"),
                np.zeros(policy.condition_width, "f"),
            )
        )
        conn.send(
            {
                "ready": True,
                "params": policy.count,
                "condition_width": policy.condition_width,
                "cut": policy.cut,
                "style": policy.style,
                "mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            }
        )
        while True:
            x = conn.recv()
            if x is None:
                break
            start = time.perf_counter_ns()
            msg, marker = x
            if a.progress != "none" and marker == "begin":
                policy.model.reset_history()
            assert len(msg) == 1
            y = policy.predict(msg[0])
            conn.send((y, start, time.perf_counter_ns()))
    except EOFError:
        pass
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--progress", default="none", choices=("none", "watch", "carry", "leak")
    )
    p.add_argument("--sock", type=int, required=True)
    serve(p.parse_args())
