"""A target-conditioned hand controller. Receives no instruction or language features.

Its learned part predicts horizontal speed, vertical speed and when to switch
the gripper. Cartesian direction, wrist stabilization and the final small
position correction are explicit feedback. This is a separate controller
from the archived flow expert used for 1 s diagnostics.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def quat(x):
    q = np.asarray(x)
    return q * np.where(q[..., 0:1] >= 0, 1.0, -1.0)


def calibration(d, height):
    op = d["op"]
    who = d["who"]
    table = np.full((10, 7), np.nan)
    table[:, 2] = np.asarray(height)
    for i in range(10):
        sel = (op == 0) & (who == i)
        if sel.sum() < 1:
            continue
        raw = d["pick"][sel, :7]
        loc = np.c_[
            (raw[:, :2] - d["src"][sel, :2]) * 1000, raw[:, 2] * 1000, quat(raw[:, 3:7])
        ]
        table[i] = np.median(loc, 0)
        table[i, 3:] /= np.linalg.norm(table[i, 3:])
    seen = np.flatnonzero(np.isfinite(table[:, 0]))
    transfers = {}
    for i in np.flatnonzero(~np.isfinite(table[:, 0])):
        donor = seen[np.argmin(np.abs(height[seen] - height[i]))]
        table[i] = table[donor]
        table[i, 2] += height[i] - height[donor]
        transfers[int(i)] = int(donor)
    keep = op == 2
    back = op == 1
    offset = (d["release"][:, :3] - d["pick"][:, :3]) * 1000
    return dict(
        target=table.tolist(),
        borrow=transfers,
        back=np.median(offset[back], 0).tolist(),
        basket=np.median(d["basket"][keep, :2] * 1000, 0).tolist(),
        basket_height=float(np.median(offset[keep, 2])),
    )


class Motor(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(10, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        # All distances in mm. Invariance to rotating the table about z.
        r, h, z = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        feat = torch.cat(
            (
                r / 250,
                h / 180,
                z / 180,
                (z + h) / 180,
                torch.exp(-r / 24),
                torch.exp(-h.abs() / 24),
                torch.exp(-(r + h.abs()) / 10),
                x[:, 3:],
            ),
            1,
        )
        o = self.f(feat)
        vlong = torch.sigmoid(o[:, 0:1]) * (r / 24).clamp(0, 1)
        # Blend into a local correction inside 22 mm horizontal distance.
        far = ((r - 7) / 15).clamp(0, 1)
        vz = far * torch.tanh(o[:, 1:2]) + (1 - far) * (h / 26).clamp(-0.84, 0.84)
        return torch.cat((vlong, vz, o[:, 2:]), 1)


def samples(d):
    start = 0
    xx = []
    yy = []
    for op, n in zip(d["op"], d["length"], strict=True):
        sl = slice(start, start + n)
        start += n
        u = d["hand"][sl]
        a = d["act"][sl]
        p = u[:, :3] * 1000
        # The hand's demonstrated endpoint is the local objective, not an input
        # recorded from a future evaluation trajectory.
        rel = p[-1] - p
        r = np.linalg.norm(rel[:, :2], axis=1)
        v = (a[:, :2] * rel[:, :2]).sum(1) / np.maximum(1.0, r)
        x = np.c_[r, rel[:, 2], p[:, 2], np.eye(3)[np.full(n, op)]]
        end = (np.arange(n) >= n - 2).astype(float)
        y = np.c_[v, a[:, 2], end]
        # Drop idle plateaus. Closed gripper holds can appear at both ends.
        keep = (np.linalg.norm(a[:, :3], axis=1) > 0.08) | (end > 0)
        xx.append(x[keep])
        yy.append(y[keep])
    return np.float32(np.vstack(xx)), np.float32(np.vstack(yy))


def fit(a):
    d = dict(np.load(a.data, allow_pickle=False))
    calib = calibration(d, np.array(json.loads(a.heights.read_text())))
    a.out.mkdir(exist_ok=False)
    x, y = samples(d)
    print("rows", len(x), "handoffs", int(y[:, 2].sum()), "transfers", calib["borrow"])
    (a.out / "geometry.json").write_text(json.dumps(calib))
    xx, yy = [torch.tensor(q, device="cuda") for q in (x, y)]
    report = []
    for seed in a.seeds:
        torch.manual_seed(seed)
        model = Motor().cuda()
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.002, weight_decay=0.005, fused=True
        )
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt, 0.003, total_steps=a.steps, pct_start=0.08
        )
        weights = torch.as_tensor([3.0], device="cuda")
        for i in range(a.steps):
            index = torch.randint(len(x), (1024,), device="cuda")
            q = xx[index]
            target = yy[index]
            v = model(q)
            motion = F.smooth_l1_loss(v[:, :2], target[:, :2], beta=0.13)
            gripper = F.binary_cross_entropy_with_logits(
                v[:, 2:], target[:, 2:], pos_weight=weights
            )
            loss = motion + 0.25 * gripper
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            schedule.step()
        model.eval()
        with torch.inference_mode():
            pred = model(xx)
            done = pred[:, 2] > 0.0
            at_target = torch.zeros(3, 6, device="cuda")
            at_target[:, 2] = 100
            at_target[:, 3:] = torch.eye(3, device="cuda")
            row = dict(
                seed=seed,
                examples=len(x),
                steps=a.steps,
                parameters=sum(w.numel() for w in model.parameters()),
                mae=(pred[:, :2] - yy[:, :2]).abs().mean(0).tolist(),
                max_terminal_dist=float(torch.linalg.norm(xx[done, :2], dim=1).max()),
                terminal_p=model(at_target)[:, -1].sigmoid().tolist(),
            )
        print(row, flush=True)
        report.append(row)
        torch.save(model.state_dict(), a.out / f"motor{seed}.pt")
    (a.out / "train.json").write_text(json.dumps(report))


def relative_rotation(qa, qb):
    # Rotation vector taking the present orientation qa to the goal qb.
    a, w = qa[:3], qa[3]
    b, z = qb[:3], qb[3]
    xyz = w * b - z * a - np.cross(b, a)
    s = w * z + np.dot(a, b)
    if s < 0:
        xyz = -xyz
        s = -s
    length = np.linalg.norm(xyz)
    return (2 * np.arctan2(length, s) / max(length, 1e-8)) * xyz


def remembered_pose(hand, commands):
    # A robot-side log, from before the intervention.
    k = np.flatnonzero(np.diff(np.r_[0, (commands[:, 6] > 0).astype(int)]) > 0)
    assert len(k) > 0 and k[-1] < len(hand)
    return np.r_[1000 * hand[k[-1], :3], quat(hand[k[-1], 3:7])]


class Servo:
    def __init__(self, folder, seed, profile="align"):
        self.net = Motor()
        self.net.load_state_dict(
            torch.load(
                folder / f"motor{seed}.pt", map_location="cpu", weights_only=True
            )
        )
        self.net.eval()
        self.calib = json.loads((folder / "geometry.json").read_text())
        self.profile = profile
        self.active = False
        self.handoff = False
        self.t = 0

    def begin(self, code, past_pick, xy=None):
        g = self.calib
        if 0 <= code < 10:
            if xy is None:
                return False
            target = np.array(g["target"][code])
            target[:2] += xy
            op = 0
        elif code == 10:
            target = past_pick.copy()
            target[:3] += g["back"]
            op = 1
        elif code == 11:
            target = past_pick.copy()
            target[:2] = g["basket"]
            target[2] += g["basket_height"]
            op = 2
        else:
            return False
        self.target = target
        self.active = True
        self.op = op
        self.lift = None
        self.t = 0
        self.handoff = False
        return True

    @torch.inference_mode()
    def tick(self, state):
        assert self.active
        p = state[:3] * 1000.0
        offset = self.target[:3] - p
        r = np.linalg.norm(offset[:2])
        row = np.r_[r, offset[2], p[2], np.eye(3)[self.op]]
        v = self.net(torch.from_numpy(np.float32(row[None])))[0].numpy()
        a = np.r_[v[0] * offset[:2] / max(r, 1e-5), v[1]]
        # Stabilize the wrist with proportional angular-error feedback.
        rot = np.clip(
            relative_rotation(quat(state[3:7]), self.target[3:7]) * 0.50, -0.095, 0.095
        )
        aligned = True
        if self.profile in ("align", "timely", "travel"):
            # Final centering and approach safeguards are deterministic.
            # Keep retraction vertical near a just-released object.
            if self.op == 0:
                if self.lift is None:
                    self.lift = (
                        min(190.0, p[2] + 132.0)
                        if self.profile == "travel"
                        else min(185.0, p[2] + 90.0)
                    )
                if self.lift and p[2] >= self.lift - 7:
                    self.lift = 0.0
                if self.lift:
                    a[:2] = 0
                    a[2] = np.clip((self.lift - p[2]) / 28.0, 0.35, 0.91)
                    rot *= 0.15
                else:
                    # The training data include many pauses during long reaches.
                    # Keep the predicted speed direction but raise the travel rate.
                    a[:2] *= 1.40 if self.profile in ("timely", "travel") else 1.28
                    if (
                        self.profile == "travel"
                        and r > 64.0
                        and np.linalg.norm(a[:2]) < 0.46
                    ):
                        a[:2] = 0.46 * offset[:2] / r
            if r < 32.0 and not self.lift:
                w = np.clip((32 - r) / 12.0, 0, 1)
                a[:2] = (1 - w) * a[:2] + w * np.clip(offset[:2] / 26.0, -0.76, 0.76)
                a[2] = (1 - w) * a[2] + w * np.clip(offset[2] / 26.0, -0.86, 0.86)
            aligned = bool(
                r < (5 if self.op == 0 else 12)
                and abs(offset[2]) < (4 if self.op == 0 else 12)
            )
        grip = -1.0 if self.op == 0 else 1.0
        self.t += 1
        threshold = (
            -1.6 if self.profile in ("timely", "travel") and self.op == 0 else 0.0
        )
        if not self.handoff and v[2] >= threshold and aligned:
            self.handoff = True
            self.contact_pose = np.r_[p, quat(state[3:7])]
            self.t = 0
        if self.handoff:
            grip = -grip
            a[:] = 0
            rot[:] = 0
            self.active = self.t < 5
        return np.clip(np.r_[a, rot, grip], -1, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "heights", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--steps", type=int, default=3200)
    p.add_argument(
        "--seeds", type=int, nargs="+", default=[20261219, 20261220, 20261221]
    )
    fit(p.parse_args())
