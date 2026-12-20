"""Optional input to the LM. All ten visual estimates in fixed lexical order.

No access to the question or the selected objects, no sorting by coordinate.
"""

import torch
from commands import WORDS
from locate import restore, images


class Inventory:
    def __init__(self, model):
        torch.set_num_threads(1)
        self.model = restore(model, device="cpu")

    @torch.inference_mode()
    def describe(self, rgb):
        _, s, p = self.model(torch.from_numpy(images(rgb[None]).copy()))
        return describe(s[0].numpy(), p[0].numpy())


def describe(scores, pixels):
    lines = [
        "Visual estimates in external picture. Pixel x increases to the right and y down."
    ]
    for name, v, point in zip(WORDS, scores, pixels, strict=True):
        val = f"x={point[0]:.0f} y={point[1]:.0f}" if v >= 0.1 else "unknown"
        lines.append(f"{name}: {val}")
    return "\n".join(lines) + "\n"
