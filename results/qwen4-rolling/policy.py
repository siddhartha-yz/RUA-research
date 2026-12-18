"""A small conditional flow expert with 10 slots and one 7-D OSC action per slot.

Only the observation features and local control variables enter the policy.
Definitions use flow time 0=noise, 1=action. No discrete vocabulary.
"""

import torch
from torch import nn
from torch.nn import functional as F

K = 10
WIDTH = 160
N_VIS = 9
CONTEXT = 2048
LOCAL = 19


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 3), nn.SiLU(), nn.Linear(d * 3, d)
        )

    def forward(self, z):
        b, n, d = z.shape
        q, k, v = (
            self.qkv(self.norm(z))
            .reshape(b, n, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        mix = F.scaled_dot_product_attention(q, k, v)
        z = z + self.out(mix.transpose(1, 2).reshape(b, n, d))
        return z + self.ff(z)


class Expert(nn.Module):
    def __init__(self, dim=WIDTH, n_blocks=3):
        super().__init__()
        self.register_buffer("cm", torch.zeros(1, N_VIS, CONTEXT))
        self.register_buffer("cs", torch.ones(1, N_VIS, CONTEXT))
        self.register_buffer("lm", torch.zeros(1, LOCAL))
        self.register_buffer("ls", torch.ones(1, LOCAL))
        self.register_buffer("am", torch.zeros(1, 1, 7))
        self.register_buffer("ass", torch.ones(1, 1, 7))
        self.register_buffer("freq", torch.pi * torch.arange(1, 9, dtype=torch.float32))
        self.register_buffer(
            "slot_t", torch.arange(K - 1, -1, -1, dtype=torch.float32) / K
        )
        self.context = nn.Sequential(
            nn.Linear(CONTEXT, dim, bias=False), nn.LayerNorm(dim)
        )
        self.local = nn.Sequential(
            nn.Linear(LOCAL + 3, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.flow = nn.Sequential(
            nn.Linear(7 + 17, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.tags = nn.Parameter(torch.randn(1, N_VIS + 1 + K, dim) * 0.12)
        self.layers = nn.Sequential(*(Block(dim) for _ in range(n_blocks)))
        self.read = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 7))

    @torch.no_grad()
    def initialize(self, context, local, target, valid):
        # Fit only the training examples. One row per distinct feature vector.
        self.cm.copy_(context.float().mean(0))
        self.cs.copy_(context.float().std(0).clamp(min=0.005))
        self.lm.copy_(local.mean(0))
        self.ls.copy_(local.std(0).clamp(min=0.002))
        a = target[valid]
        self.am.copy_(a.mean(0))
        self.ass.copy_(a.std(0).clamp(min=0.05))

    def project(self, c):
        return self.context(((c.float() - self.cm) / self.cs).clamp(-6, 6))

    def forward(self, c, local, age, x, t):
        # Age is in units of 10 control steps. It describes the newest image in c.
        age = age.reshape(-1, 1).clamp(0, 8)
        local = ((local - self.lm) / self.ls).clamp(-6, 6)
        state = self.local(torch.cat([local, age, age.sin(), age.cos()], dim=-1))[
            :, None, :
        ]
        ft = t[..., None] * self.freq
        h = self.flow(torch.cat([x, t[..., None], ft.cos(), ft.sin()], dim=-1))
        # All candidates can attend to each other, but no future observation is supplied.
        z = torch.cat([c, state, h + state], dim=1) + self.tags
        return self.read(self.layers(z)[:, -K:])

    def loss(self, c, local, age, target, valid, correction=None):
        y = (target - self.am) / self.ass
        b = y.shape[0]
        noise = torch.randn_like(y)
        r = torch.rand(b, 1, device=y.device)
        progress = torch.randint(0, K, (b, 1), device=y.device).float() / K
        t = torch.where(
            r < 0.5,
            self.slot_t,
            torch.where(r < 0.75, progress.minimum(self.slot_t), progress),
        )
        x = torch.lerp(noise, y, t[:, :, None])
        if correction is not None:
            # Training-only: put old candidates in front of a new instruction.
            # With probability 0.25 replace the old target, keeping the same noise.
            old, eligible = correction
            mask = (torch.rand(b, 1, 1, device=y.device) < 0.25) & eligible[
                :, None, None
            ]
            x = torch.where(
                mask, torch.lerp(noise, (old - self.am) / self.ass, t[:, :, None]), x
            )
        vtarget = (y - x) / (1 - t[:, :, None])
        pred = self(self.project(c), local, age, x, t)
        return (
            (pred.float() - vtarget).square().mean(-1) * valid
        ).sum() / valid.sum().clamp(min=1)

    def control(self, y):
        return (y * self.ass + self.am).clamp(-1, 1)

    def step(self, context, local, age, buf, depth, tail):
        # Cold start: all slots begin at t=0. Commit the first with just one
        # extrapolation. In steady state it is at .9 and the update is .1*v.
        t = self.slot_t.minimum(depth.reshape(-1, 1).float() / K)
        v = self(context, local, age, buf, t)
        action = self.control(buf[:, :1] + v[:, :1] * (1 - t[:, :1, None]))[:, 0]
        shifted = torch.cat([buf[:, 1:] + v[:, 1:] / K, tail], dim=1)
        return action, shifted, (depth + 1).clamp_max(K - 1)

    def full(self, context, local, age, noise):
        x = noise
        for j in range(K):
            t = torch.full_like(x[:, :, 0], float(j) / K)
            x = x + self(context, local, age, x, t) / K
        return self.control(x)
