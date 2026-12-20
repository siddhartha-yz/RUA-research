"""OpenPI's pi05_libero, single-sample policy. NCCL and Internet access are unnecessary."""

import argparse
import os
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np


def observation(v):
    from openpi_client.image_tools import convert_to_uint8, resize_with_pad

    def image(x):
        y = np.ascontiguousarray(x[::-1, ::-1])
        return convert_to_uint8(resize_with_pad(y, 224, 224))

    hand = v["hand"]
    w = float(np.clip(hand[6], -1.0, 1.0))
    sine = np.sqrt(max(0.0, 1.0 - w * w))
    rot = hand[3:6] * (2 * np.arccos(w) / sine) if sine else np.zeros(3)
    return {
        "observation/image": image(v["front"]),
        "observation/wrist_image": image(v["wrist"]),
        "observation/state": np.r_[hand[:3], rot, hand[7:]],
        "prompt": v["request"],
    }


class Policy:
    def __init__(self, root, steps):
        import jax
        from openpi.policies.policy_config import create_trained_policy
        from openpi.training.config import get_config

        c = get_config("pi05_libero")
        assert (
            c.model.pi05 and c.model.action_dim == 32 and c.model.action_horizon == 10
        )
        self.torch = (root / "model.safetensors").is_file()
        if not self.torch:
            assert jax.default_backend() == "gpu"
        adapter = os.getenv("OPENPI_ADAPTER")
        if adapter:
            import hashlib

            from pi_adapter import build

            assert not self.torch
            path = Path(adapter).resolve()
            self.model = build(root.resolve(), path, steps)
        else:
            self.model = create_trained_policy(
                c, root.resolve(), sample_kwargs={"num_steps": steps}
            )
        self.rng = np.random.default_rng(0)
        self.meta = {
            "ready": True,
            "openpi": "pytorch" if self.torch else "jax",
            "horizon": 10,
            "state_tokens": c.model.discrete_state_input,
            "capacity": c.model.max_token_len,
            "steps": steps,
            "jax": jax.__version__,
        }
        if adapter:
            self.meta["adapter"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        print(self.meta, flush=True)

    def act(self, x, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        item = observation(x)
        noise = self.rng.standard_normal((10, 32), dtype=np.float32)
        out = self.model.infer(item, noise=noise)
        a = np.array(out["actions"])
        assert a.shape == (10, 7) and np.isfinite(a).all()
        return a


def main(a):
    pipe = Connection(a.sock) if a.sock >= 0 else None
    try:
        policy = Policy(a.model, a.steps)
        picture = np.zeros((256, 256, 3), "u1")
        dummy = {
            "hand": np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.02, -0.02]),
            "request": "move the robot",
            "front": picture,
            "wrist": picture,
        }
        first = None
        for i in range(4):
            before = time.perf_counter_ns()
            z = policy.act(dummy, 42)
            print(
                "warm",
                i,
                round((time.perf_counter_ns() - before) / 1e6, 3),
                z[0].round(3),
                flush=True,
            )
            if i:
                np.testing.assert_allclose(z, first, rtol=1e-5, atol=1e-5)
            else:
                first = z.copy()
        if pipe:
            pipe.send(policy.meta)
            while True:
                req = pipe.recv()
                if req is None:
                    break
                begin = time.perf_counter_ns()
                views, seed = req
                assert len(views) == 1
                output = policy.act(views[0], seed)[None]
                pipe.send((output, begin, time.perf_counter_ns()))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        if pipe:
            pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model", type=Path, default=Path(os.getenv("OPENPI_LIBERO", "native"))
    )
    p.add_argument("--sock", type=int, default=-1)
    p.add_argument("--steps", type=int, default=10)
    main(p.parse_args())
