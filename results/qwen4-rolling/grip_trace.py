"""Reconstruct the gripper command that was actually dispatched at t=0.4 s.

Track the same slot as it moves. A state on a partially denoised path is
not a control command. The stationary replay repeats the last observation,
including its previous command, for the still-unseen future updates.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from corpus import local_inputs
from evaluate import checkpoint
from live import cuda
from policy import K
from reaction_run import noise_for, project
from replay_action import Captured

J = 4


@torch.inference_mode()
def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    net = Captured(checkpoint(a.checkpoint))
    row = next(
        r for r in json.loads((a.inp / "pairs.json").read_text()) if r["original"] == 16
    )
    with np.load(a.inp / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False) as z:
        poses, pre = z["hist"], z["pre"]
        demos = [z["a0"][:J], z["a1"][:J]]
        assert np.all(np.stack(demos)[:, :, 6] == 1)
    with np.load(a.past, allow_pickle=False) as z:
        past = z["features"]
    with np.load(a.live / "live" / "policy.npz", allow_pickle=False) as z:
        states, actions = z["states"], z["actions"]
    assert np.flatnonzero(actions[:, 6] < 0)[0] == J
    n = len(actions)
    stream = [
        np.load(a.live / "capture" / f"live_{j:03d}.npz", allow_pickle=False)["h"]
        for j in range(n)
    ]
    options = [
        [
            np.load(a.raw / f"m{j:03d}_{u}_raw.npy", allow_pickle=False)
            for j in range(J + 1)
        ]
        for u in range(4)
    ]
    assert np.array_equal(np.stack(options[1]), np.stack(stream[: J + 1]))
    noise = noise_for(row["id"], n)
    # t=-10...-1,0...N-1. Local input contains actual previous command only.
    hist = local_inputs(poses[-11:-1], poses[-12:-2], pre[-11:-1])
    future = local_inputs(
        states, np.vstack([poses[-2], states[:-1]]), np.vstack([pre[-1], actions[:-1]])
    )
    data = [cuda(x)[None] for x in np.vstack([hist, future])]
    features = [project(net, x) for x in [*past, *stream]]
    cond = [[project(net, x) for x in q] for q in options]
    age = cuda([0.0])

    def step(t, state, h, l):
        r = 2 * K + t
        pred, x, d = net.step(h, l, age, *state, noise[:, r : r + 1])
        return pred, (x, d)

    def probe(t, state, h, local):
        # Extrapolate the local vector field to the clean endpoint for the target slot only.
        x, d = state
        pos = J - t
        flow_t = net.net.slot_t.minimum(d.reshape(-1, 1).float() / K)
        v = net.net(h, local, age, x, flow_t)
        projected = net.net.control(x + v * (1 - flow_t[:, :, None]))
        for s in range(t, J + 1):
            pred, state = step(s, state, h, local)
        return {
            "flow_t": round(float(flow_t[0, pos]), 2),
            "extrapolate": float(projected[0, pos, 6]),
            "freeze": float(pred[0, 6]),
        }

    state = (noise[:, :K].clone(), torch.zeros(1, dtype=torch.long, device="cuda"))
    trace = []
    arch = []
    snap = {}
    for t in range(-K, n):
        snap[t] = state
        h = features[K + t]
        l = data[K + t]
        if J - K < t <= J:
            trace.append(dict(tick=t, **probe(t, state, h, l)))
        pred, state = step(t, state, h, l)
        if t >= 0:
            cmd = pred[0].cpu().numpy().copy()
            arch.append(cmd)
    error = float(np.abs(np.stack(arch) - actions).max())
    assert error == 0, "Repeat this check on the original device and software stack"

    # Change only the input text at the indicated ticks, always preserving observations,
    # previous executed commands and each slot's noise, including its exact start position.
    def evaluate(which, start, style):
        state = snap[start]
        for t in range(start, J + 1):
            h, l = cond[which][t], data[K + t]
            if style == "immediate":
                h = cond[which][start]
                l = data[K + start]
            pred, state = step(t, state, h, l)
        return pred[0].tolist()

    alternatives = []
    for u in range(4):
        h = cond[u][J]
        # First output in a new chunk starts with exactly the noise of the original
        # targeted slot. Adjacent ten slots also have matching initial noise.
        cold = net.net.full(h, data[K + J], age, noise[:, K + J : 2 * K + J])[0, 0]
        alternatives.append(
            {
                "text": u,
                "from_zero": evaluate(u, 0, "actual"),
                "last_only": evaluate(u, J, "actual"),
                "cold": cold.tolist(),
                "repeated": [evaluate(u, t, "immediate")[6] for t in range(J + 1)],
            }
        )
    assert np.max(np.abs(np.array(alternatives[1]["from_zero"]) - arch[J])) < 0.00001

    # At tick 1, cross the four actual input groups from tick 0 and 1.
    # Read-only intervention. Mask 0 repeats 0. Mask 15 supplies all of 1.
    def factor(mask, mode):
        state = snap[1]
        for t in range(1, J + 1):
            source = 1 if mode == "repeat" else t
            if mode == "once" and t > 1:
                h, l = cond[1][t], data[K + t]
            else:
                h = cond[1][source if mask & 1 else 0]
                l = data[K].clone()
                for b, ix in ((2, slice(0, 9)), (4, slice(9, 16)), (8, slice(16, 19))):
                    if mask & b:
                        l[:, ix] = data[K + source][:, ix]
            pred, state = step(t, state, h, l)
        return float(pred[0, 6])

    factors = [
        {k: factor(m, k) for k in ("repeat", "once", "refresh")} for m in range(16)
    ]
    assert factors[15]["once"] == factors[15]["refresh"] == float(arch[J][6])
    assert (
        factors[0]["refresh"] == factors[0]["repeat"] == alternatives[1]["repeated"][0]
    )
    assert factors[15]["repeat"] == alternatives[1]["repeated"][1]
    for m, e in enumerate(factors):
        print("factor", m, *[round(r, 4) for r in e.values()])

    # Replace selected parts of the command read by the next timestep.
    # Keep camera and pose observations from the original controlled trajectory.
    def command(source, mask):
        state = snap[1]
        for t in range(1, J + 1):
            l = data[K + t].clone()
            for bit, slice_ in [(1, slice(0, 3)), (2, slice(3, 6)), (4, slice(6, 7))]:
                if mask & bit:
                    l[:, 9:16][:, slice_] = cuda(source[t - 1, slice_])[None]
            pred, state = step(t, state, cond[1][t], l)
        return float(pred[0, 6])

    feedback = {
        src: [command(mat, mask) for mask in range(8)]
        for src, mat in zip(
            ["fixed", "original", "corrected"],
            [np.repeat(pre[-1:], J, axis=0), *demos],
            strict=True,
        )
    }
    assert feedback["fixed"][7] == factors[11]["refresh"]
    assert all(v[0] == factors[15]["refresh"] for v in feedback.values())
    assert feedback["original"][4] == feedback["corrected"][4]
    for k, v in feedback.items():
        print("command", k, [round(x, 4) for x in v])
    result = {
        "steps": n,
        "max_error": error,
        "exact": int(np.all(np.stack(arch) == actions, axis=1).sum()),
        "actual_grip": actions[: J + 1, 6].tolist(),
        "trace": trace,
        "feedback": feedback,
        "factors": factors,
        "alternatives": alternatives,
    }
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(n, error, result["exact"])
    for r in trace:
        print(r["tick"], round(r["extrapolate"], 3), round(r["freeze"], 3))
    for r in alternatives:
        print(
            r["text"],
            [round(r[k][6], 3) for k in ("from_zero", "last_only", "cold")],
            [round(x, 3) for x in r["repeated"]],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for ky in ("inp", "past", "live", "raw", "checkpoint", "out"):
        p.add_argument("--" + ky, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
