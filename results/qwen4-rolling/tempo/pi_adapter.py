"""OpenPI JAX low-rank baseline. Load only the released checkpoint and local adapter arrays.

This module deliberately keeps OpenPI inference untouched for the official model.
It can be used by a separate policy worker on a dedicated device.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx, traverse_util
from openpi import transforms
from openpi.models import model as model_api
from openpi.training import checkpoints, config


def specs():
    c = config.get_config("pi05_libero")
    assert (
        c.model.pi05
        and c.model.action_horizon == 10
        and not c.model.discrete_state_input
    )
    adapted = dataclasses.replace(
        c.model,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    return c, adapted


def standard(root: Path):
    c, _ = specs()
    data = c.data.create(c.assets_dirs, c.model)
    stats = checkpoints.load_norm_stats(root / "assets", data.asset_id)
    norm = transforms.Normalize(stats, use_quantiles=data.use_quantile_norm)
    up = transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm)
    inputs = [
        transforms.InjectDefaultPrompt(None),
        *data.data_transforms.inputs,
        norm,
        *data.model_transforms.inputs,
    ]
    outputs = [*data.model_transforms.outputs, up, *data.data_transforms.outputs]
    return inputs, outputs, norm


def shape():
    _, variant = specs()
    graph, state = nnx.split(nnx.eval_shape(variant.create, jax.random.key(0)))
    expected = traverse_util.flatten_dict(state.to_pure_dict(), sep="/")
    return graph, state, expected


def adapter(expected, seed=None, source=None):
    weights = {}
    assert (seed is None) != (source is None)
    spec = {k: x for k, x in expected.items() if "lora" in k}
    assert sum(z.size for z in spec.values()) == 49987584
    if source:
        with np.load(source, allow_pickle=False) as z:
            assert set(z.files) == set(spec)
            for k in sorted(spec):
                x = z[k]
                assert (
                    x.shape == spec[k].shape
                    and x.dtype == np.float32
                    and np.isfinite(x).all()
                )
                weights[k] = jax.device_put(x)
    else:
        rng = np.random.default_rng(seed)
        for k, ref in sorted(spec.items()):
            assert k.endswith(("lora_a", "lora_b"))
            if k.endswith("lora_a"):
                x = rng.standard_normal(ref.shape, dtype="f") * np.float32(0.01)
            else:
                x = np.zeros(ref.shape, "f")
            weights[k] = jax.device_put(x)
    return weights


def initialize(root, *, seed=None, source=None):
    graph, skeleton, expected = shape()
    parameters = model_api.restore_params(root / "params", dtype=jnp.bfloat16)
    flat = traverse_util.flatten_dict(parameters, sep="/")
    low = adapter(expected, seed=seed, source=source)
    assert set(flat).isdisjoint(low) and set(flat) | set(low) == set(expected)
    for k, x in flat.items():
        assert x.shape == expected[k].shape

    def bind(base, tune):
        # Never initialize the trainable model by copying a different checkpoint.
        current = jax.tree.map(lambda x: x, skeleton)
        current.replace_by_pure_dict(
            traverse_util.unflatten_dict({**base, **tune}, sep="/")
        )
        return nnx.merge(graph, current)

    return bind, flat, low


def build(root, adapter_path, steps=10):
    from openpi.policies.policy import Policy

    bind, base, low = initialize(root, source=adapter_path)
    inputs, outputs, _ = standard(root)
    return Policy(
        bind(base, low),
        transforms=inputs,
        output_transforms=outputs,
        sample_kwargs={"num_steps": steps},
    )
