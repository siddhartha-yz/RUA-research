"""An RGB-conditioned continuous policy with two ordered language inputs.

Order is never supplied by the evaluator. A learned attention weight selects
which vector is relevant now. A comparison network gets the same two inputs
concatenated and has to learn their roles without this parameter tying.
"""

from collections import deque

import numpy as np
import torch
from student import GAIN, LENGTH, Dense, Eyes
from torch import nn

INDEX = (0, 1, 2, 4, 5, 6)
M = len(INDEX)
VALUES = np.eye(M, dtype="f")
HISTORY = (0, 4, 12)
NSTATE = 25 * len(HISTORY)
CENTER = np.array([0.0, 0.0, 0.585, 1.0, 0.0, 0.0, 0.0, 0.022, -0.022], "f")
RANGE = np.array([0.17, 0.25, 0.15, 0.05, 0.14, 0.1, 0.1, 0.02, 0.02], "f")
XYZ_MEAN = np.array([0.0, 0.0, 0.52], "f")
XYZ_SPAN = np.array([0.13, 0.21, 0.13], "f")


def intent(items):
    v = np.zeros((2, M), "f")
    for j, i in enumerate(items):
        v[j] = VALUES[INDEX.index(i)]
    return v.reshape(-1)


def state(now, previous, action):
    a, b = [np.array(t, dtype="f", copy=True) for t in (now, previous)]
    for t in (a, b):
        t[..., 3:7] *= np.where(t[..., 3:4] < 0, -1, 1)
    move = np.array(action, dtype="f", copy=True)
    move[..., :6] /= GAIN
    move[..., 6] = np.sign(move[..., 6])
    return np.concatenate(((a - CENTER) / RANGE, 8 * (a - b) / RANGE, move), -1).clip(
        -5.0, 5.0
    )


class Arm:
    """The policy keeps a short causal history even during idle ticks."""

    def __init__(self):
        self.h = None
        self.window = deque(maxlen=max(HISTORY) + 1)

    def observe(self, obs, prev):
        h = np.r_[
            obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]
        ]
        s = state(h, h if self.h is None else self.h, prev)
        self.h = h
        self.window.append(s)
        return np.concatenate(
            [self.window[max(0, len(self.window) - 1 - j)] for j in HISTORY]
        )


class BasketPolicy(nn.Module):
    def __init__(self, w=512, blocks=5, mode="read"):
        super().__init__()
        self.mode = mode
        assert mode in ("read", "joint", "untied")
        self.eyes = Eyes(w)
        self.where = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, 192), nn.SiLU(), nn.Linear(192, 3 * M)
        )
        self.kin = nn.Sequential(nn.Linear(NSTATE, 256), nn.SiLU(), nn.Linear(256, 256))
        self.done = nn.Sequential(
            nn.LayerNorm(w + 256), nn.Linear(w + 256, 192), nn.SiLU(), nn.Linear(192, M)
        )
        self.semantic = nn.Sequential(
            nn.Linear(2 * M + 1, 128), nn.SiLU(), nn.Linear(128, 128)
        )
        self.combine = nn.Linear(w + 256 + 128 + 3 * M, w)
        self.mix = nn.Sequential(*(Dense(w) for _ in range(blocks)), nn.LayerNorm(w))
        self.read = nn.Linear(w, LENGTH * 7)
        self.touch = nn.Linear(w, 3)
        self.register_buffer("scale", torch.tensor(GAIN))
        self.history_mode = "none"

    def enable_history(self, kind):
        """Inference-only experiment on the frozen network. No test labels or clock."""
        assert kind in ("carry", "leak", "watch") and self.mode == "read"
        self.history_mode = kind
        for key in ("memory", "previous", "evidence"):
            self.register_buffer(key, torch.zeros((1, 1)), persistent=False)

    def reset_history(self):
        if self.history_mode != "none":
            self.memory.zero_()
            self.previous.zero_()
            self.evidence.zero_()

    def accumulate(self, alpha):
        assert alpha.shape == (1, 1) and not self.training
        self.evidence.copy_(alpha)
        if self.history_mode == "watch":
            return alpha
        supported = torch.minimum(alpha, self.previous)
        self.previous.copy_(alpha)
        fresh = torch.where(supported >= 0.95, supported, 0.0)
        old = self.memory * (0.965 if self.history_mode == "leak" else 1.0)
        self.memory.copy_(torch.maximum(old, fresh))
        return torch.maximum(alpha, self.memory)

    def forward(self, im, x, slots):
        v = self.eyes(im)
        pos = self.where(v)
        q = self.kin(x)
        seen = self.done(torch.cat((v, q), -1)).float()
        a, b = slots.chunk(2, -1)
        alpha = torch.sigmoid((a * seen).sum(-1, keepdim=True))
        if self.history_mode != "none":
            alpha = self.accumulate(alpha)
        # The same embedding and the same motion network consume both items.
        if self.mode == "read":
            current = (1 - alpha) * a + alpha * b
            cond = torch.cat((current, (2 * alpha - 1) * current, alpha), -1)
        elif self.mode == "untied":
            cond = torch.cat((a, b, alpha), -1)
        else:
            cond = torch.cat((a, b, torch.zeros_like(alpha)), -1)
        y = self.mix(self.combine(torch.cat((v, pos, q, self.semantic(cond)), -1)))
        return self.read(y).view(-1, LENGTH, 7), pos, seen, self.touch(y), alpha

    def act(self, im, x, slots):
        pred, _, _, _, alpha = self.forward(im, x, slots)
        p = pred.float()
        grip = torch.where(p[..., 6:7] > 0, 1.0, -1.0)
        # Column 8 is saved for diagnostics. It is never sent to the simulator.
        controls = torch.cat(
            (
                (p[..., :6] * self.scale).clamp(-1.0, 1.0),
                grip,
                alpha[:, None, :].expand(-1, LENGTH, 1),
            ),
            -1,
        )
        if self.history_mode != "none":
            return torch.cat(
                (controls, self.evidence[:, None, :].expand(-1, LENGTH, 1)), -1
            )
        return controls
