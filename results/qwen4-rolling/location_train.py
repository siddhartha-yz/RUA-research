"""Cross the original swap intervention with a two-number position input.

These cues use simulator answers. Nothing in this script is an autonomous policy.
Run on archived Qwen4 tensors. No new visual encoding is performed here.
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from coverage_balance import N, sequence, verify
from coverage_cases import read, save
from coverage_change import model
from coverage_hint import Hint
from coverage_swap import directory, records
from experiment import noise_bank
from tail_data import DRAWS, SEEDS

CUES = ("blank", "axis", "xy")
LAYOUTS = ("one", "both")


def cue(dxy_mm, mode):
    if mode == "blank":
        return np.zeros_like(dxy_mm)
    if mode == "axis":
        return np.where(abs(dxy_mm) >= 20, np.sign(dxy_mm), 0.0)
    if mode == "xy":
        return dxy_mm
    raise ValueError(mode)


def normalize(dxy, tr, mode):
    raw = cue(dxy, mode)
    # [pairs, layouts, requests, two axes]. Each training position occurs twice.
    assert np.array_equal(raw[:, 0], raw[:, 1, ::-1])
    shift = raw[tr, 0].mean((0, 1))
    std = np.sqrt(np.mean((raw[tr, 0] - shift) ** 2))
    if mode == "blank":
        assert std == 0
        std = 1.0
    # Match coverage_hint: unit RMS averaged over all ten inputs, eight padded.
    scale = std * np.sqrt(2 / 10)
    more = np.zeros((*raw.shape[:-1], 10), np.float32)
    more[..., :2] = (raw - shift) / scale
    assert np.isclose((more[tr] ** 2).mean(), float(mode != "blank"))
    return more, {"shift": shift.tolist(), "scale": float(scale)}


def learn(net, inputs, x, t, y, seed):
    opt = torch.optim.AdamW(
        net.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.03, fused=True
    )
    valid = torch.ones(y.shape[:2], device=y.device)
    torch.manual_seed(seed + 741109)
    errors = []
    for _ in range(N):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = net.loss(inputs, x, t, y, valid)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        errors.append(loss.detach())
    errors = torch.stack(errors)
    assert torch.isfinite(errors).all()
    return {
        "rng": hashlib.sha256(
            torch.cuda.get_rng_state().cpu().numpy().tobytes()
        ).hexdigest(),
        "first50": float(errors[:50].mean()),
        "last50": float(errors[-50:].mean()),
    }


def run(c, out, followup=False):
    out.mkdir(exist_ok=False)
    rows = records(c)
    ix = np.array([r["i"] for r in rows])
    tr = np.flatnonzero([r["used"] for r in verify(c)])
    assert (len(tr), len(set(ix[tr]))) == (14, 7)
    assert all(rows[j]["train"] for j in tr)
    assert set(ix[tr]).isdisjoint(r["i"] for r in rows if not r["train"])
    with np.load(c / "names_in/data.npz", allow_pickle=False) as z:
        local, age = z["local"][ix], z["age"][ix]
    base = np.stack(
        [np.load(directory(c, r) / "h.npy", allow_pickle=False) for r in rows]
    )
    assert base.shape == (64, 2, 2, 9, 2048)
    world = np.array(
        [[v["xyz"] for v in read(directory(c, r) / "view.json")] for r in rows]
    )
    delta = 1000 * (world[..., :2] - local[:, None, None, :2])
    actions = np.stack([sequence(c, rows[j])[1] for j in tr]).astype(np.float32)
    assert actions.shape == (14, 2, 10, 7)
    h, x, t, y = [
        torch.as_tensor(v, device="cuda") for v in (base, local, age, actions)
    ]
    tx, tt = [a[tr].repeat_interleave(4, dim=0) for a in (x, t)]
    ty = y[:, None].expand(-1, 2, -1, -1, -1).reshape(-1, 10, 7)
    ex, et = [a.repeat_interleave(4, dim=0) for a in (x, t)]
    reference = np.stack(
        [np.load(c / "balance" / (r["tag"] + ".npz"))["cmd"] for r in rows]
    )
    assert reference.shape == (64, 2, 3, 4, 2, 2, 10, 7)
    save(
        out / "config.json",
        {
            "order": [r["tag"] for r in rows],
            "train": tr.tolist(),
            "seeds": list(SEEDS),
            "draws": list(DRAWS),
            "steps": N,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
        },
    )
    rng = {}
    for mode in ("xy",) if followup else CUES:
        extra, norm = normalize(delta, tr, mode)
        addon = (
            torch.as_tensor(extra, device="cuda")
            .unsqueeze(-2)
            .expand(-1, -1, -1, 9, -1)
        )
        hp = torch.cat([h, addon], -1)
        original = hp[tr, 0]
        mirrored = hp[tr, 1].flip(1)
        assert torch.equal(original[..., -10:], mirrored[..., -10:])
        assert not torch.any(
            (original[..., :-10] == mirrored[..., :-10]).flatten(2).all(-1)
        )
        variants = ("hide_hand", "hide_context", "hide_both") if followup else LAYOUTS
        for b, arm in enumerate(variants):
            tag = mode + "_" + arm
            inp = torch.stack(
                (original, original if arm == "one" else mirrored), dim=1
            ).flatten(0, 2)
            assert inp.shape == (56, 9, 2058) and ty.shape == (56, 10, 7)
            cmd = np.empty((64, 3, 4, 2, 2, 10, 7), dtype="float32")
            stats = []
            for j, seed in enumerate(SEEDS):
                start = time.perf_counter()
                torch.backends.cuda.matmul.allow_tf32 = True
                net = Hint(model(c / "fit", "repair", seed)).cuda().train()
                assert sum(p.numel() for p in net.parameters()) == 1163687 + 1600
                train_h, eval_h, train_x, eval_x = inp, hp, tx, ex
                if arm in ("hide_hand", "hide_both"):
                    train_x, eval_x = tx.clone(), ex.clone()
                    train_x[:, :2] = net.lm[:, :2]
                    eval_x[:, :2] = net.lm[:, :2]
                if arm in ("hide_context", "hide_both"):
                    train_h, eval_h = inp.clone(), hp.clone()
                    train_h[..., :-10] = net.cm
                    eval_h[..., :-10] = net.cm
                    assert torch.equal(train_h[0::4], train_h[2::4])
                    assert torch.equal(train_h[1::4], train_h[3::4])
                    assert torch.equal(eval_h[:, 0], eval_h[:, 1].flip(1))
                result = learn(net, train_h, train_x, tt, ty, seed)
                assert rng.setdefault(seed, result["rng"]) == result["rng"]
                stats.append({"seed": seed, **result})
                torch.save(net.state_dict(), out / f"{tag}_{seed}.pt")
                torch.backends.cuda.matmul.allow_tf32 = False
                net.eval()
                with torch.inference_mode():
                    context = net.project(eval_h.flatten(0, 2))
                    for k, draw in enumerate(DRAWS):
                        z = noise_bank(30, "cuda", draw)[ix, :10].repeat_interleave(
                            4, dim=0
                        )
                        pred = net.full(context, eval_x, et, z)
                        cmd[:, j, k] = pred.reshape(64, 2, 2, 10, 7).cpu().numpy()
                print(
                    tag,
                    seed,
                    result["last50"],
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
            assert np.isfinite(cmd).all() and abs(cmd).max() <= 1
            if arm in ("hide_context", "hide_both"):
                assert np.array_equal(cmd[:, :, :, 0], cmd[:, :, :, 1, ::-1])
            meta = {"tag": tag, "norm": norm, "fit": stats}
            if mode == "blank":
                meta["max_diff_from_original_commands"] = float(
                    abs(cmd - reference[:, b]).max()
                )
                print(
                    "Prior command comparison",
                    meta["max_diff_from_original_commands"],
                    flush=True,
                )
            save(out / (tag + ".json"), meta)
            with (out / (tag + ".part")).open("xb") as f:
                np.savez_compressed(f, cmd=cmd, tags=[r["tag"] for r in rows])
            (out / (tag + ".part")).rename(out / (tag + ".npz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--followup", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise ValueError("Assertions are required")
    run(a.root, a.out, a.followup)
