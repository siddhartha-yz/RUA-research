"""Feed the newly captured shared-prefix rows through the original rolling controller."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from corpus import local_inputs
from evaluate import checkpoint
from live import cuda
from policy import K
from reaction_run import init_buffer, noise_for, project
from readonly_lm import ReadOnly
from replay_action import Captured
from same_h_inputs import NAMED


@torch.inference_mode()
def run(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    plan = json.loads(a.plan.read_text())
    net = Captured(checkpoint(a.checkpoint))
    features = {}
    for i in NAMED:
        item = plan[i]
        key = item["key"]
        with np.load(
            a.data / item["folder"] / "targets" / (key + ".npz"), allow_pickle=False
        ) as z:
            previous = z["past_state"]
            past_action = z["past"]
        history = local_inputs(previous[-11:-1], previous[-12:-2], past_action[-11:-1])
        with np.load(a.folder / f"{i:03d}_past.npz", allow_pickle=False) as z:
            past = z["features"]
        for b, arm in enumerate(("keep", "now")):
            with np.load(
                a.folder / f"{i:03d}_{arm}_policy.npz", allow_pickle=False
            ) as z:
                state = z["states"][0]
                truth = z["actions"][0]
                first = z["first"]
                n = len(z["actions"])
            with np.load(a.capture / f"name_{i:03d}_{b}.npz", allow_pickle=False) as z:
                x = z["h"]
                assert np.array_equal(x, first)
                top = int(z["top"])
            local = local_inputs(state, previous[-2], past_action[-1])
            features[f"{i:03d}_{arm}"] = x, top, truth, local, history, past, key, n

    def step(observer=None):
        actions = []
        for tag, (x, _top, _truth, local, history, past, key, n) in features.items():
            noise = noise_for(key, n)
            init = init_buffer(
                net,
                [project(net, v) for v in past],
                [cuda(v)[None] for v in history],
                [cuda([0.0])] * K,
                noise,
            )
            pred, _, _ = net.step(
                project(net, x),
                cuda(local)[None],
                cuda([0.0]),
                *init,
                noise[:, 2 * K : 2 * K + 1],
            )
            actions.append(pred[0].cpu().numpy().copy())
            if observer is not None:
                observer.submit(tag, 0, x[0])
        return np.stack(actions)

    without = step()
    obs = ReadOnly(a.model, a.monitor, capacity=32)
    try:
        watched = step(obs)
    finally:
        obs.close()
    after = step()
    records = {
        z["episode"]: z for z in map(json.loads, a.monitor.read_text().splitlines())
    }
    truth = np.stack([p[2] for p in features.values()])
    assert len(truth) == 14 and truth.shape == watched.shape == (14, 7)
    out = {
        "n": len(truth),
        "features_exact": len(features),
        "dropped": obs.dropped,
        "same_raw_token": sum(
            tag in records and records[tag]["ids"][0] == p[1]
            for tag, p in features.items()
        ),
        "monitor_on_equal_off": int(np.all(watched == without, axis=1).sum()),
        "monitor_on_equal_after_off": int(np.all(watched == after, axis=1).sum()),
        "monitor_on_equal_archive": int(np.all(watched == truth, axis=1).sum()),
        "max_error_old": float(np.max(np.abs(truth - watched))),
        "max_error_toggle": float(np.max(np.abs(without - watched))),
    }
    print(out)
    with a.out.open("x") as f:
        json.dump(out, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "model",
        "capture",
        "folder",
        "plan",
        "data",
        "checkpoint",
        "out",
        "monitor",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
