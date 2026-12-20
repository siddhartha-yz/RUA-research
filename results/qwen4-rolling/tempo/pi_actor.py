"""A single unmodified π0.5-LIBERO policy. No answer key or simulator in this process."""

import argparse
import os
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np


class Constants:
    """Use device copies for the immutable boolean mask and the attention fill value during capture."""

    def __init__(self, torch):
        self.torch = torch
        self.bank = {}
        self.locked = False

    def __getattr__(self, name):
        return getattr(self.torch, name)

    def tensor(self, value, *args, **kwargs):
        if args or str(kwargs.get("device", "")).split(":")[0] != "cuda":
            return self.torch.tensor(value, *args, **kwargs)
        if isinstance(value, list):
            assert all(type(x) is bool for x in value)
        else:
            assert isinstance(value, (float, int))
        key = (str(value), str(kwargs))
        if key not in self.bank:
            assert not self.locked
            self.bank[key] = self.torch.tensor(value, **kwargs)
        return self.bank[key]


class Actor:
    def __init__(self, model, steps=5, chunk=5):
        import torch
        from omegaconf import OmegaConf
        from rlinf.models.embodiment.openpi import get_model

        torch.set_num_threads(2)
        assert 1 <= chunk <= 10 and 1 <= steps <= 20
        path = Path(model).resolve(strict=True)
        norm = (path / "physical-intelligence/libero/norm_stats.json").resolve(
            strict=True
        )
        cfg = OmegaConf.create(
            {
                "model_type": "openpi",
                "model_path": str(path),
                "precision": None,
                "pi05": True,
                "is_lora": False,
                "lora_rank": 32,
                "num_action_chunks": chunk,
                "action_dim": 7,
                "use_proprio": True,
                "num_steps": steps,
                "add_value_head": False,
                "openpi_data": {"norm_stats_path": str(norm)},
                "openpi": {
                    "task": "eval",
                    "model_action_dim": 32,
                    "paligemma_variant": "gemma_2b",
                    "action_expert_variant": "gemma_300m",
                    "max_token_len": 200,
                    "noise_level": 0.5,
                    "train_expert_only": True,
                    "noise_method": "flow_sde",
                    "value_after_vlm": True,
                    "value_vlm_mode": "mean_token",
                    "detach_critic_input": True,
                    "config_name": "pi05_libero",
                    "num_images_in_input": 2,
                    "action_chunk": chunk,
                    "num_steps": steps,
                    "action_env_dim": 7,
                    "action_horizon": 10,
                    "torch_compile": False,
                },
            }
        )
        self.net = get_model(cfg).cuda().eval().requires_grad_(False)
        self.chunk = chunk
        assert type(self.net).__name__ == "Pi0Eval" and self.net.num_steps == steps
        self.rng = torch.Generator(device="cuda").manual_seed(0)
        self.fast = os.getenv("PI_GRAPH", "1") == "1"
        self.graph = None
        print(type(self.net).__name__, self.net.num_steps, chunk, flush=True)

    def replay(self, pack):
        import torch

        n = self.net
        x = n.env_obs_to_observation(pack)
        noise = torch.randn(
            x.state.shape[0],
            n.action_horizon,
            n.action_dim,
            device=x.state.device,
            generator=self.rng,
        )

        def leaves(v):
            return [
                *v.images.values(),
                *v.image_masks.values(),
                v.state,
                v.tokenized_prompt,
                v.tokenized_prompt_mask,
                v.token_ar_mask,
                v.token_loss_mask,
                v.pcd_xyz,
            ]

        def run():
            return n.sample_actions(self.obs, num_steps=n.num_steps, noise=self.noise)

        if self.graph is None:
            self.obs = x
            self.noise = noise
            self.graph = torch.cuda.CUDAGraph()
            import rlinf.models.embodiment.openpi.modules.gemma as g
            import rlinf.models.embodiment.openpi.pi0 as m

            constants = Constants(torch)
            assert m.torch is torch and g.torch is torch
            reference = run()
            # PyTorch 2.7 may copy a CPU scalar to a single CUDA item on assignment.
            # Use the equal GPU fill for this single mask entry, only during capture.
            import inspect
            import textwrap
            from types import MethodType

            entry = n.embed_suffix
            src = textwrap.dedent(inspect.getsource(entry))
            assert src.count("ar_mask[0] = True") == 1 and n.pi05
            scope = {}
            exec(  # noqa: S102 - Trusted installed RLinf method only. No request data.
                src.replace("ar_mask[0] = True", "ar_mask[:1].fill_(True)"),
                m.__dict__,
                scope,
            )
            n.embed_suffix = MethodType(scope["embed_suffix"], n)
            m.torch = g.torch = constants
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(3):
                    ref = run()
            torch.cuda.current_stream().wait_stream(warm)
            constants.locked = True
            try:
                with torch.cuda.graph(self.graph):
                    self.pred = run()
            finally:
                m.torch = g.torch = torch
                n.embed_suffix = entry
            self.graph.replay()
            torch.testing.assert_close(self.pred, ref, atol=1.0e-6, rtol=0.0)
            torch.testing.assert_close(self.pred, reference, atol=1.0e-6, rtol=0.0)
            print(
                "prefix + suffix graph verified", x.tokenized_prompt.shape, flush=True
            )
        else:
            for dst, src in zip(leaves(self.obs), leaves(x), strict=True):
                if src is None:
                    assert dst is None
                else:
                    assert (
                        dst.shape == src.shape
                        and dst.dtype == src.dtype
                        and src.device.type == "cuda"
                    )
                    dst.copy_(src)
            self.noise.copy_(noise)
            self.graph.replay()
        if os.getenv("PI_CHECK") == "1":
            arm = n.sample_actions(x, num_steps=n.num_steps, noise=noise)
            torch.testing.assert_close(arm, self.pred, rtol=0, atol=1.0e-6)
        return n.decode_actions(self.pred, x.state)

    def predict(self, views, seed=None):
        from scipy.spatial.transform import Rotation

        if seed is not None:
            self.rng.manual_seed(seed)
        x = np.array([v["hand"] for v in views])
        # Raw, unrotated LIBERO images enter the server. Orient both as in openpi.
        assert x.shape == (len(views), 9)
        state = np.c_[x[:, :3], Rotation.from_quat(x[:, 3:7]).as_rotvec(), x[:, 7:9]]
        pack = {
            "main_images": np.ascontiguousarray(
                np.stack([v["front"] for v in views])[:, ::-1, ::-1]
            ),
            "wrist_images": np.ascontiguousarray(
                np.stack([v["wrist"] for v in views])[:, ::-1, ::-1]
            ),
            "states": state.astype("f"),
            "task_descriptions": [v["request"] for v in views],
        }
        import torch

        with torch.no_grad():
            if self.fast:
                actions = self.replay(pack)
            else:
                actions, _ = self.net.predict_action_batch(
                    pack, mode="eval", rng=self.rng
                )
        out = actions.cpu().numpy()
        assert out.shape == (len(views), self.chunk, 7) and np.isfinite(out).all()
        return out


def serve(a):
    conn = Connection(a.sock)
    try:
        policy = Actor(a.model, a.steps, a.chunk)
        # No real scene is used for warmup.
        dummy = {
            "front": np.zeros((256, 256, 3), "u1"),
            "wrist": np.zeros((256, 256, 3), "u1"),
            "hand": np.array([0, 0, 1, 1, 0, 0, 0, 0.02, -0.02]),
            "request": "move the robot",
        }
        for _ in range(3):
            policy.predict([dummy] * a.batch, seed=0)
        import torch

        conn.send(
            {
                "ready": True,
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            }
        )
        while True:
            msg = conn.recv()
            if msg is None:
                break
            views, seed = msg
            started = time.perf_counter_ns()
            u = policy.predict(views, seed)
            conn.send((u, started, time.perf_counter_ns()))
    except EOFError:
        pass
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.getenv("PI05_MODEL"))
    p.add_argument("--sock", type=int, required=True)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--batch", type=int, default=1)
    serve(p.parse_args())
