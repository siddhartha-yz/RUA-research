"""Pair visually grounded demonstrations and language activations at the semantic level.

There is no synchronization of teacher trajectories with reasoning tokens.
A demo can be combined with any matching prompt. Ambiguous early prefixes
never receive the motor loss of one arbitrarily selected future.
"""

import numpy as np
from state_fit import pool, read


def bank(root, z, phase, include_cards):
    import torch

    data = read(root / "train")
    assert len(data) == 400
    if include_cards:
        from readiness import validate

        data += read(root / "cards")
        validate(data)
    width = data[0]["h"].shape[1]
    items = [[] for _ in range(7)]
    for r in data:
        assert r["style"] == root.name and r["effort"] == "low"
        assert r["family"] in ("lookup", "cards") and r["object"] == int(r["goal"] >= 3)
        x = pool(r, phase)
        if x is not None and r.get("shared", True):
            items[r["object"]].append(x)
        x = pool(r, "answer")
        if x is not None:
            items[2 + r["goal"]].append(x)
    lengths = [len(v) for v in items]
    assert min(lengths) > 20
    offsets = np.cumsum([0] + lengths[:-1], dtype="i8")
    a = np.concatenate([np.stack(g) for g in items], axis=0)
    assert a.shape == (sum(lengths), width) and np.isfinite(a).all()
    z["vectors"] = torch.as_tensor(a, device="cuda")
    z["lengths"] = torch.as_tensor(lengths, dtype=torch.long, device="cuda")
    z["offsets"] = torch.as_tensor(offsets, dtype=torch.long, device="cuda")
    center = z["vectors"].mean(0)
    inv = z["vectors"].std(0).clamp_min(0.02).reciprocal()
    return (
        {
            "language_width": width,
            "language_rows": lengths,
            "style": root.name,
            "pickup": phase,
            "include_cards": include_cards,
        },
        center,
        inv,
    )
