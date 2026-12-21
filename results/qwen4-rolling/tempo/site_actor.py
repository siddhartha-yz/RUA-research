"""Infer both ends of a movement from the same image, including the movable furniture.

Visual training uses known poses. At inference only RGB, proprioception
and the two LM projections enter. The control resets leave every
network, simulator state and language signal untouched.
"""

from pathlib import Path

import numpy as np
import torch
from compose_actor import Deliver
from reach_actor import Approach, Pixels

MODES = ("original", "tracked", "world", "original_world")
SENSOR = "bae1f65942d55680"


class SceneAction(Deliver):
    def __init__(self, model, grab, mode):
        super().__init__(model, grab)
        self.mode = mode
        self.centers = np.array(self.cfg["geometry"]["site"])
        self.canonical = np.array(self.grab.vision.config["canonical"])
        self.card.update(variant=mode, method="site", frame=self.cfg["variant"])
        assert self.card["camera"] == SENSOR
        assert self.card["encoder"] == "6b92ffdf6ddfadcc"

    def reset(self):
        super().reset()
        self.grab.points = None
        self.surfaces = None

    def predict(self, packet):
        if self.surfaces is None:
            image, _, _ = packet
            points = self.grab.vision(image[0])
            assert points.shape == (6, 3)
            self.grab.points = points[:3]
            self.surfaces = points[3:].copy()
            adjusted = self.centers.copy()
            if not self.mode.startswith("original"):
                adjusted[1:, :2] += self.surfaces[:, :2] - self.canonical[:, :2]
            self.cfg["geometry"]["site"] = adjusted.tolist()
        return super().predict(packet)


def policies(modes=MODES):
    assert set(modes) <= set(MODES)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    vision = Pixels(Path("siteVis"))
    result = {}
    for mode in modes:
        axis = "translated" if "world" in mode else "aligned"
        pick = Approach(Path("reachFit/moved-1935"), vision)
        result[mode] = SceneAction(Path("motionA") / (axis + "-3107"), pick, mode)
    return result
