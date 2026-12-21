"""Two learned motion phases under the same streaming language condition.

Read only the first available external frame for localization. No second look
in this ablation. The hand remains under closed-loop proprioceptive control.
"""

import json
from pathlib import Path

import numpy as np
import torch
from compose_actor import Deliver, Grab, digest
from reach_fit import Reach
from reach_pixels import Center
from student import GAIN


class Pixels:
    def __init__(self, path):
        self.config = json.loads((path / "fit.json").read_bytes())
        model = path / "model.pt"
        assert digest(model) == self.config["digest"]
        self.net = Center(self.config.get("count", 3))
        self.net.load_state_dict(
            torch.load(model, weights_only=True, map_location="cpu")
        )
        self.net = (
            self.net.cuda()
            .to(memory_format=torch.channels_last)
            .eval()
            .requires_grad_(False)
        )
        self.net(torch.zeros(1, 128, 128, 3, device="cuda", dtype=torch.uint8))[0].cpu()

    def __call__(self, x):
        assert x.shape == (128, 128, 3)
        loc = self.net(torch.from_numpy(x[None]).cuda())[0][0].cpu().numpy()
        return np.c_[loc, np.asarray(self.config["height"], "f")]


class Approach:
    def __init__(self, folder, vision):
        cfg = json.loads((folder / "fit.json").read_bytes())
        self.name = cfg["variant"]
        self.vision = vision
        f = folder / "final.pt"
        assert digest(f) == cfg["digest"]
        self.card = {
            "encoder": cfg["digest"],
            "encoder_params": cfg["params"] + vision.config["params"],
            "camera": vision.config["digest"],
            "seed_pick": cfg["seed"],
        }
        self.model = Reach(self.name)
        self.model.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
        self.model = self.model.eval().requires_grad_(False).cuda()
        self.tmp = torch.zeros(29, device="cuda")
        self.scale = torch.from_numpy(GAIN).cuda()
        self.points = None

        def forward():
            h = self.tmp[None]
            lifted, v = self.model(h[:, :25], h[:, 25:27], h[:, 27:29])
            output = torch.cat(
                [
                    (v[0, :, :6] * self.scale).clamp(-1.0, 1.0),
                    torch.where(v[0, :, 6:7] > 0, 1.0, -1.0),
                ],
                dim=-1,
            )
            return torch.cat([lifted, output.flatten()])

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                eval0 = forward()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.v = forward()
        self.graph.replay()
        torch.testing.assert_close(self.v, eval0, atol=1.0e-5, rtol=1.0e-4)

    def __call__(self, image, state, intent):
        if self.points is None:
            self.points = self.vision(image[0])
        item = int(np.argmax(intent[:2]))
        z = np.concatenate([state, self.points[item, :2], np.eye(2, dtype="f")[item]])
        self.tmp.copy_(torch.from_numpy(z))
        self.graph.replay()
        output = self.v.cpu().numpy()
        return output[1:].reshape(8, 7), self.points.reshape(-1), np.r_[0.0, output[0]]


class Relative(Deliver):
    def __init__(self, model, grab, threshold=0.0):
        super().__init__(model, grab, threshold)
        assert self.cfg["variant"] == "aligned"
        self.card["variant"] = grab.name
        self.card["method"] = "reach"

    def reset(self):
        super().reset()
        self.grab.points = None


def policies(
    modes,
    model=Path("motionA/aligned-3107"),
    weights=Path("join_partial_1/5200.pt"),
    folder=Path("reachFit"),
    vision=Path("reachVision"),
    seed=1935,
):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    view = Pixels(vision)
    heads = {}
    for mode in modes:
        if mode == "aligned":
            heads[mode] = Deliver(model, Grab(weights))
        else:
            heads[mode] = Relative(model, Approach(folder / f"{mode}-{seed}", view))
        assert heads[mode].card["variant"] == mode
    return heads
