"""Matched-data LoRA baseline on the official JAX pi05_libero checkpoint.

No gradient is taken through a visual or language base weight. Ten-step flow
matching is evaluated with the released model, including its augmentation.
Use exactly the same external test-time strategy as the frozen baseline.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from bag_tasks import train
from open_actor import observation
from openpi import transforms
from openpi.models import model as base_model
from pi_adapter import initialize, standard


def state(h):
    # Exact vectorized version of open_actor.observation.
    w = h[:, 6:7].clip(-1, 1)
    s = np.sqrt(np.maximum(1 - w * w, 0.0))
    r = h[:, 3:6] * (2 * np.arccos(w) / s.clip(1e-5))
    r[(s < 1e-5).reshape(-1)] = 0
    return np.c_[h[:, :3], r, h[:, 7:]]


class Bank:
    def __init__(self, root, folder, seed):
        self.meta = json.loads((folder / "bank.json").read_bytes())
        self.block = self.meta["each"]
        self.rng = np.random.default_rng(seed)

        def get(k):
            ref = np.load(folder / (k + ".npy"), mmap_mode="r")
            if k != "image":
                assert (
                    hashlib.sha256(ref.tobytes()).hexdigest()[:16]
                    == self.meta[k + "_hash"]
                )
            return ref

        # Keep random reads away from the shared disk during training.
        self.image = np.array(get("image"), copy=True)
        self.message = get("message")
        self.mask = get("mask")
        raw, hand = get("controls"), get("hand")
        pipe, out, norm = standard(root)
        whole = transforms.compose(pipe)
        label = transforms.PadStatesAndActions(32)(
            norm({"state": state(hand), "actions": raw})
        )
        self.actions, self.state = (
            label["actions"].astype("f"),
            label["state"].astype("f"),
        )
        words = [o for o in pipe if isinstance(o, transforms.TokenizePrompt)]
        assert len(words) == 1 and not words[0].discrete_state_input
        problems = train()
        frames = [words[0]({"prompt": v["question"]}) for v in problems]
        self.tokens = np.stack([v["tokenized_prompt"] for v in frames]).astype(np.int32)
        self.token_mask = np.stack([v["tokenized_prompt_mask"] for v in frames]).astype(
            bool
        )
        assert int(self.token_mask.sum(1).max()) < 200
        for n in [1, self.block - 1, self.block, self.block * 2 - 1]:
            raw_image = self.image[n]
            item = observation(
                {
                    "front": raw_image[0, ::-1, ::-1],
                    "wrist": raw_image[1, ::-1, ::-1],
                    "hand": hand[n],
                    "request": problems[int(self.message[n])]["question"],
                }
            )
            sample = whole(dict(**item, actions=raw[n]))
            np.testing.assert_allclose(sample["actions"], self.actions[n], atol=2e-6)
            np.testing.assert_allclose(sample["state"], self.state[n], atol=2e-6)
            np.testing.assert_array_equal(
                sample["tokenized_prompt"], self.tokens[self.message[n]]
            )
            np.testing.assert_array_equal(
                sample["tokenized_prompt_mask"], self.token_mask[self.message[n]]
            )
            inverse = transforms.compose(out)(
                {"actions": sample["actions"], "state": sample["state"]}
            )
            np.testing.assert_allclose(inverse["actions"], raw[n], atol=1e-5)
        self.i = 2 * self.block

    def indices(self, m):
        if self.i + m > self.block:
            self.i = 0
            self.a = self.rng.permutation(self.block)
            self.b = self.rng.permutation(self.block) + self.block
        self.i += m
        return np.r_[self.a[self.i - m : self.i], self.b[self.i - m : self.i]]

    def take(self, b):
        idx = self.indices(b // 2)
        im = self.image[idx]
        msg = self.message[idx]
        assert len(idx) == b
        return tuple(
            jax.device_put(arr)
            for arr in (
                im,
                self.state[idx],
                self.tokens[msg],
                self.token_mask[msg],
                self.actions[idx],
                self.mask[idx].astype("f"),
            )
        )


def prepare(inputs):
    # JAX preprocess_observation resizes the saved 128x128 frames to the
    # model's 224x224 resolution before augmentation. The right view is masked.
    im, s, t, pm, actions, mask = inputs
    b = im.shape[0]
    m = jnp.ones(b, dtype=bool)
    images = {
        "base_0_rgb": im[:, 0],
        "left_wrist_0_rgb": im[:, 1],
        "right_wrist_0_rgb": jnp.zeros_like(im[:, 0]),
    }
    presence = {"base_0_rgb": m, "left_wrist_0_rgb": m, "right_wrist_0_rgb": ~m}
    obs = base_model.Observation.from_dict(
        {
            "image": images,
            "image_mask": presence,
            "state": s,
            "tokenized_prompt": t,
            "tokenized_prompt_mask": pm,
        }
    )
    return obs, actions, mask


def update(bind, opt):
    def loss(adapter, model, rng, obs):
        tf = bind(model, adapter)
        x, u, m = prepare(obs)
        ls = tf.compute_loss(rng, x, u, train=True)
        assert ls.shape == m.shape
        return (ls * m).sum() / m.sum()

    def step(frozen, live, optim, rng, obs):
        key, which = jax.random.split(rng)
        score, g = jax.value_and_grad(loss)(live, frozen, which, obs)
        grads, optim = opt.update(g, optim, live)
        live = optax.apply_updates(live, grads)
        return (
            live,
            optim,
            key,
            jnp.stack((score, optax.global_norm(g), optax.global_norm(grads))),
        )

    return jax.jit(step, donate_argnums=(1, 2, 3))


def save(path, w):
    staging = path.with_suffix(".pending")
    with staging.open("wb") as f:
        np.savez(f, **jax.device_get(w))
    digest = hashlib.sha256(staging.read_bytes()).hexdigest()[:16]
    staging.replace(path)
    return digest


def go(a):
    start = time.monotonic()
    data = Bank(a.base.resolve(), a.bank, a.seed)
    trial = data.take(a.batch)
    obs, u, _ = prepare(trial)
    test = base_model.preprocess_observation(jax.random.key(51), obs, train=False)
    assert u.shape == (a.batch, 10, 32)
    for x in test.images.values():
        assert x.shape == (a.batch, 224, 224, 3)
    print("validated", a.batch, data.meta, time.monotonic() - start, flush=True)
    if a.check:
        return
    assert jax.default_backend() == "gpu" and len(jax.devices()) == 1
    a.dest.mkdir(parents=True, exist_ok=False)
    build, frozen, live = initialize(a.base, seed=a.seed)
    meta = {
        "bank": data.meta,
        "lr": a.lr,
        "seed": a.seed,
        "steps": a.steps,
        "batch": a.batch,
        "adapter": sum(x.size for x in live.values()),
        "frozen": sum(x.size for x in frozen.values()),
        "jax": jax.__version__,
    }
    print(
        "loaded", meta["adapter"], meta["frozen"], time.monotonic() - start, flush=True
    )
    sched = optax.warmup_cosine_decay_schedule(
        0, a.lr, min(180, a.steps // 6), a.steps, end_value=a.lr * 0.10
    )
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=1e-5),
    )
    optstate = opt.init(live)
    step = update(build, opt)
    key = jax.random.key(a.seed + 7)
    log, stats = [], []
    for n in range(1, a.steps + 1):
        live, optstate, key, vals = step(
            frozen, live, optstate, key, trial if n == 1 else data.take(a.batch)
        )
        stats.append(vals)
        if n in [1, 5, 25] or n % 50 == 0 or n == a.steps:
            means = np.asarray(jnp.stack(stats).mean(0))
            assert np.isfinite(means).all()
            dev = jax.devices()[0].memory_stats() or {}
            row = {
                "step": n,
                "loss": float(means[0]),
                "grad": float(means[1]),
                "update": float(means[2]),
                "elapsed": round(time.monotonic() - start, 3),
                "peak_mib": round(dev.get("peak_bytes_in_use", 0) / 2**20, 2),
            }
            log.append(row)
            print(row, flush=True)
            stats = []
        if n in a.save or n == a.steps:
            digest = save(a.dest / f"{n}.npz", live)
            print(n, digest, flush=True)
            meta[str(n)] = digest
            (a.dest / "fit.json").write_text(
                json.dumps(dict(**meta, history=log), allow_nan=False, indent=1) + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--base", type=Path, default=Path("native"))
    p.add_argument("--bank", type=Path, default=Path("piBank"))
    p.add_argument("--seed", type=int, default=73351)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--save", type=int, nargs="+", default=[500, 1000, 2000])
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    assert a.batch > 0 and a.batch % 2 == 0 and a.steps >= 10
    go(a)
