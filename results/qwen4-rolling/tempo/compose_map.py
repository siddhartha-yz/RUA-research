"""Composition at the action boundary. Only wrist, image-based tray estimate and intent in.

Learn a separable geometry from the five demonstrated placements. The final
placement of the hand is measured relative to a movable site, with the response
to the height of the grasps estimated within the source inventory only. A common
motion decoder never sees the item name or site ID in the geometric variants.
"""

import numpy as np
from student import GAIN, LENGTH, Dense
from torch import nn

VARIANTS = ("factored", "translated", "aligned")
MODES = ("nominal", "calibrated")
OBJECTS = np.array([0, 0, 0, 1, 1])
SITES = np.array([0, 1, 2, 3, 2])
NFEAT = 23


class Motion(nn.Module):
    def __init__(self, w=192, blocks=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NFEAT, w),
            *(Dense(w) for _ in range(blocks)),
            nn.LayerNorm(w),
            nn.Linear(w, LENGTH * 7),
        )

    def forward(self, x):
        return self.net(x).reshape(-1, LENGTH, 7)


def calibration(d):
    k = d["goal"]
    hand = d["hand"][:, :3]
    plate = d["plate"]
    at = d["index"]
    acquired = np.flatnonzero(at == d["lift"])
    opening = np.flatnonzero(at == d["release"])
    assert (
        len(acquired) == len(opening)
        and (d["episode"][acquired] == d["episode"][opening]).all()
    )

    def mid(x):
        return np.median(x, axis=0)

    # Estimate the additive terms using the shared cabinet as origin in the
    # bipartite task graph. This graph is a tree (2 objects + 4 sites, 5 edges).
    source = hand[opening].copy()
    source[k[opening] == 0, :2] -= plate[acquired[k[opening] == 0], :2]
    # Estimate the effect of variable height at pickup after removing the
    # between-task offset. Ignore outliers > 5 cm about each median.
    center = np.stack([mid(source[k[opening] == j]) for j in range(5)])
    base = np.array(
        [mid(hand[acquired[OBJECTS[k[acquired]] == j], 2]) for j in range(2)]
    )
    slope = []
    for i in range(2):
        mask = OBJECTS[k[opening]] == i
        a = hand[acquired[mask], 2] - base[i]
        b = source[mask, 2] - center[k[opening[mask]], 2]
        yes = (np.abs(a) < 0.05) & (np.abs(b) < 0.05)
        slope.append(
            float(np.clip((a[yes] @ b[yes]) / (0.001 + a[yes] @ a[yes]), 0.0, 1.0))
        )
    item = np.stack([center[2], center[4]])
    site = center[:4] - item[OBJECTS[:4]]
    assert np.max(np.abs(item[OBJECTS] + site[SITES] - center)) < 1e-6
    return {
        "item": item.tolist(),
        "site": site.tolist(),
        "base": base.tolist(),
        "slope": slope,
    }


def axes(obj, dest, origin, plate, stats, variant, mode="calibrated"):
    assert variant in VARIANTS and mode in MODES
    heading = np.zeros((len(obj), 3), dtype="f")
    if variant != "factored":
        heading[:] = np.array(stats["item"])[obj] + np.array(stats["site"])[dest]
        heading[dest == 0, :2] += plate[dest == 0, :2]
        if mode == "calibrated":
            change = origin[:, 2] - np.array(stats["base"])[obj]
            heading[:, 2] += (
                np.clip(change, -0.05, 0.05) * np.array(stats["slope"])[obj]
            )
    else:
        heading[:] = [-0.12, 0.0, 1.0]
    rot = np.tile(np.eye(3, dtype="f"), (len(obj), 1, 1))
    if variant == "aligned":
        ray = heading[:, :2] - origin[:, :2]
        norm = np.linalg.norm(ray, axis=1)
        ok = norm > 0.001
        c, s = (ray[ok] / norm[ok, None]).T
        rot[ok, 0, 0] = c
        rot[ok, 1, 1] = c
        rot[ok, 0, 1] = s
        rot[ok, 1, 0] = -s
    return heading, rot


def turn(m, v):
    return np.einsum("bij,b...j->b...i", m, v)


def features(
    obj, dest, origin, plate, hand, delta, previous, stats, variant, mode="calibrated"
):
    center, rot = axes(obj, dest, origin, plate, stats, variant, mode)
    n = len(hand)
    x = np.zeros((n, NFEAT), dtype="f")
    x[:, :3] = turn(rot, center - hand[:, :3]) / 0.15
    x[:, 3:6] = turn(rot, hand[:, :3] - origin[:, :3]) / 0.15
    x[:, 6:9] = turn(rot, delta) / 0.009
    x[:, 9:12] = turn(rot, previous[:, :3]) / GAIN[:3]
    x[:, 12] = np.sign(previous[:, 6])
    # Pitch/roll/yaw motor channels are expressed as world-frame rotations.
    # Include measured rotation change since pickup, not raw absolute grasp pose.
    now = hand[:, 3:7].copy()
    now *= np.where((now * origin[:, 3:7]).sum(1, keepdims=True) < 0, -1.0, 1.0)
    # xyzw quaternion: vector part of q_now q_lift^-1
    v = origin[:, 3:6]
    w = origin[:, 6:7]
    rel = w * now[:, :3] - now[:, 3:4] * v - np.cross(now[:, :3], v)
    x[:, 13:16] = turn(rot, rel) / 0.1
    x[:, 16:19] = turn(rot, previous[:, 3:6]) / GAIN[3:]
    if variant == "factored":
        x[:, 19] = obj * 2.0 - 1.0
        x[:, 20:23] = np.eye(4)[dest, :3] - np.eye(4)[dest, 3:]
        # Give the control model the tray position as well.
        x[dest == 0, :2] += plate[dest == 0, :2] / 0.15
    return np.clip(x, -7.0, 7.0), rot


def normalize(a, rot):
    move = turn(rot, a[..., :3]) / GAIN[:3]
    angle = turn(rot, a[..., 3:6]) / GAIN[3:]
    return np.concatenate([move, angle, (a[..., 6:] > 0).astype("f")], axis=-1)


def invert(a, rot):
    inv = rot.transpose(0, 2, 1)
    move = turn(inv, a[..., :3] * GAIN[:3])
    angle = turn(inv, a[..., 3:6] * GAIN[3:])
    grip = np.where(a[..., 6:] > 0, 1.0, -1.0).astype("f")
    return np.concatenate([move, angle, grip], axis=-1).clip(-1.0, 1.0)
