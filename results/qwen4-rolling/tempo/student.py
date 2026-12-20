"""Visual continuous-action decoder. The same weights handle partial and resolved language conditions."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LENGTH = 8
GAIN = np.array([0.45, 0.45, 0.45, 0.045, 0.045, 0.045], dtype="f")
ORIGIN = np.array([-0.12, 0, 1.0, 1, 0, 0, 0, 0.025, -0.025], dtype="f")
SPAN = np.array([0.12, 0.16, 0.12, 0.03, 0.08, 0.08, 0.08, 0.02, 0.02], dtype="f")
OBJECT = np.array([-0.09, 0, 0.90, -0.2, -0.05, 0.90, 0.05, -0.02, 0.90], dtype="f")
SIZE = np.array([0.11, 0.14, 0.08, 0.11, 0.14, 0.08, 0.04, 0.04, 0.04], dtype="f")


def proprio(hand, past, cmd):
    now = np.asarray(hand, dtype="f").copy()
    prev = np.asarray(past, dtype="f").copy()
    for pose in (now, prev):
        pose[..., 3:7] *= np.where(pose[..., 3:4] < 0, -1.0, 1.0)
    old = np.asarray(cmd, dtype="f").copy()
    old[..., :6] /= GAIN
    old[..., 6] = np.sign(old[..., 6])
    state = np.concatenate(
        ((now - ORIGIN) / SPAN, (now - prev) / SPAN * 7, old), axis=-1
    )
    return state.astype("f").clip(-6.0, 6.0)


def known(goal):
    k = np.zeros(7, dtype="f")
    k[int(goal >= 3)] = 1.0
    k[2 + goal] = 1.0
    return k


def prep(which):
    k = np.zeros(7, dtype="f")
    k[which] = 1.0
    return k


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        nn.init.constant_(self.net[-1].weight, 0.25)

    def forward(self, x):
        return F.silu(x + self.net(x))


class Eyes(nn.Module):
    def __init__(self, w):
        super().__init__()
        layers = []
        d = 3
        for c, s in [(32, 4), (64, 2), (128, 2)]:
            layers.extend(
                [
                    nn.Conv2d(d, c, kernel_size=s + 2, padding=1, stride=s, bias=False),
                    nn.BatchNorm2d(c),
                    nn.SiLU(),
                    Block(c),
                ]
            )
            d = c
        self.conv = nn.Sequential(*layers, Block(128))
        self.reduce = nn.Sequential(
            nn.Conv2d(128, 16, 1, bias=False), nn.BatchNorm2d(16)
        )
        self.out = nn.Sequential(
            nn.Linear(2 * 8 * 8 * 16, w), nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, w)
        )

    def forward(self, image):
        n = len(image)
        x = image.reshape(-1, 128, 128, 3).permute(0, 3, 1, 2)
        x = x.float() / 127.5 - 1.0
        z = self.conv(x)
        y = self.reduce(z)
        return self.out(y.reshape(n, -1))


class Dense(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.m = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.SiLU(), nn.Linear(2 * w, w)
        )

    def forward(self, x):
        return x + 0.5 * self.m(x)


class Conditioning(nn.Module):
    """The 128-dimensional action feature is trained by imitation, with no vocabulary or class decoder."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("inv", torch.ones(width))
        self.embed = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(width, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
        )

    def forward(self, h):
        x = ((h - self.center) * self.inv).clamp(-6, 6)
        return self.embed(x)


class Policy(nn.Module):
    def __init__(self, w=512, blocks=5, language_width=7):
        super().__init__()
        self.eyes = Eyes(w)
        self.position = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, 128), nn.SiLU(), nn.Linear(128, 9)
        )
        self.kin = nn.Sequential(nn.Linear(25, 256), nn.SiLU(), nn.Linear(256, 256))
        self.semantic = (
            nn.Sequential(nn.Linear(7, 128), nn.SiLU(), nn.Linear(128, 128))
            if language_width == 7
            else Conditioning(language_width)
        )
        self.combine = nn.Linear(w + 256 + 128 + 9, w)
        self.mix = nn.Sequential(*(Dense(w) for _ in range(blocks)), nn.LayerNorm(w))
        self.read = nn.Linear(w, LENGTH * 7)
        self.contact = nn.Linear(w, 3)
        self.register_buffer("scale", torch.tensor(GAIN))

    def forward(self, image, state, condition):
        camera = self.eyes(image)
        xyz = self.position(camera)
        x = self.combine(
            torch.cat((camera, xyz, self.kin(state), self.semantic(condition)), -1)
        )
        x = self.mix(x)
        pred = self.read(x).view(-1, LENGTH, 7)
        return pred, xyz, self.contact(x)

    def act(self, image, state, condition):
        u, _, _ = self.forward(image, state, condition)
        d = u.float()
        return torch.cat(
            [
                (d[..., :6] * self.scale).clamp(-1, 1),
                torch.where(d[..., 6:7] > 0, 1.0, -1.0),
            ],
            -1,
        )
