"""A next-token sidecar. The writer receives a copy of one post-norm row.
No reads from this class feed the policy. Queue overflow drops monitoring samples.
"""

import json
import queue
import threading
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn.functional import linear


def read_head(root):
    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with safe_open(root / index["lm_head.weight"], framework="pt", device="cpu") as f:
        weight = f.get_tensor("lm_head.weight")
        assert list(weight.shape) == [248320, 2048] and weight.dtype == torch.bfloat16
        return weight.to("cuda")


class ReadOnly:
    def __init__(self, model, out, capacity=8):
        self.queue = queue.Queue(maxsize=capacity)
        self.dropped = 0
        self.failure = None
        self.path = Path(out)
        self.weight = read_head(model)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.worker = threading.Thread(target=self.observe, daemon=True)
        self.worker.start()

    def submit(self, episode, tick, last):
        # Called after the command has been handed to the simulator.
        try:
            self.queue.put_nowait(
                (episode, tick, np.array(last, dtype=np.float32, copy=True))
            )
        except queue.Full:
            self.dropped += 1

    @torch.inference_mode()
    def observe(self):
        try:
            with self.path.open("x") as file, torch.cuda.stream(self.stream):
                while True:
                    row = self.queue.get()
                    if row is None:
                        break
                    episode, tick, h = row
                    x = torch.from_numpy(h).to(device="cuda", dtype=self.weight.dtype)
                    logits = linear(x[None], self.weight)[0].float()
                    values, ids = torch.topk(torch.softmax(logits, 0), 5)
                    rec = {
                        "episode": episode,
                        "tick": tick,
                        "ids": ids.tolist(),
                        "prob": values.tolist(),
                    }
                    file.write(json.dumps(rec, allow_nan=False) + "\n")
        except Exception as error:  # noqa: BLE001 -- reported at the end only
            self.failure = error

    def close(self):
        # This is the only barrier, after the last episode.
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=1)
                break
            except queue.Full:
                pass
        self.worker.join(timeout=60)
        if self.worker.is_alive():
            raise TimeoutError("LM sidecar did not finish")
        if self.failure is not None:
            raise RuntimeError("LM sidecar failed") from self.failure
