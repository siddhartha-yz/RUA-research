"""Independent post-hoc language readout on actual substitution inputs.
The policy has already finished all of its movements when this is run.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_confirm import IDS, message, path
from coverage_route import captured

NAMES = (
    "tomato sauce",
    "orange juice",
    "pudding",
    "barbecue sauce",
    "ketchup",
    "butter",
)


def plans():
    for i in IDS:
        for w in range(6 if i != 24 else 5):
            for j in range(3 if w else 1):
                yield i, j, w, f"see{i:03d}x{j}x{w}"


def replay(a):
    from coverage_colors import linear
    from world import initialize, make_env, state, views

    linear()
    c = a.root
    root = c / "watch"
    root.mkdir(exist_ok=True)
    env = make_env("libero_object/t06", 10, True)
    try:
        for i, j, w, key in list(plans())[a.worker - 1 :: a.count]:
            dest = root / (key + ".npz")
            if dest.exists():
                continue
            d = path(c, i, "ticked", j, w, "go")
            env.seed(2026)
            env.reset()
            with np.load(c / f"input/pairs/{i:03d}.npz", allow_pickle=False) as z:
                obs = initialize(env, z["sim"][-1], z["pre"][-10:])
            with np.load(d / "policy.npz", allow_pickle=False) as z:
                acts, digests, states = z["actions"], z["digests"], z["states"]
            assert len(acts) == 140
            frames = []
            for step, cmd in enumerate(acts):
                img = views(obs)[::-1].copy()
                assert hashlib.sha256(img.tobytes()).hexdigest() == digests[step], (
                    key,
                    step,
                )
                assert np.array_equal(state(obs), states[step])
                if not step % 10:
                    frames.append(img)
                obs, *_ = env.step(cmd.astype(np.float64).copy())
            with np.load(d / "sim.npz", allow_pickle=False) as z:
                assert np.array_equal(env.get_sim_state(), z["motion"][-1])
            with dest.open("xb") as fd:
                np.savez_compressed(fd, pixels=np.stack(frames))
            print(key, flush=True)
    finally:
        env.close()


def observed(c, i, j, w):
    d = path(c, i, "ticked", j, w, "go")
    prefix = f"linear{i:03d}_{d.name}_"
    val = np.stack([captured(c, prefix + f"{t:03d}") for t in range(0, 140, 10)])
    with np.load(d / "policy.npz", allow_pickle=False) as p:
        assert np.array_equal(val[:, 0].repeat(10, axis=0), p["last"])
    if w:
        with np.load(
            path(c, i, "seconds", j, w, "go") / "policy.npz", allow_pickle=False
        ) as p:
            assert np.array_equal(p["last"], val[:1, 0].repeat(140, axis=0))
    return val


def lm(a):
    import torch
    from transformers import AutoTokenizer

    from readonly_lm import read_head

    c = a.root
    root = c / "watch"
    root.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        a.model, trust_remote_code=True, local_files_only=True
    )
    matrix = read_head(a.model)
    h = np.concatenate([observed(c, i, j, w)[:, 0] for i, j, w, _ in plans()])
    assert h.shape == (45 * 14, 2048)
    z = torch.as_tensor(h, device="cuda")
    assert torch.equal(z, z.to(matrix.dtype).float())
    pred = []
    with torch.inference_mode():
        for v in z.split(16):
            logits = torch.nn.functional.linear(v.to(matrix.dtype), matrix).float()
            pred.extend(logits.argmax(-1).tolist())
    labels = {v: tok.decode([v], skip_special_tokens=False) for v in set(pred)}
    print("Direct first tokens", labels, flush=True)
    save(root / "top.json", {"tokens": pred, "labels": labels})


def ask(a):
    from PIL import Image

    from coverage_prompt import PROMPTS
    from encode import pack_unfiltered
    from grip_query import Observe

    c = a.root
    root = c / "watch"
    items = {v["i"]: v for v in read(c / "input/pairs.json")}
    observer = Observe(a.model, a.capture)
    try:
        for i, j, w, key in list(plans())[a.worker - 1 :: a.count][a.start_at :]:
            with np.load(root / (key + ".npz"), allow_pickle=False) as z:
                frames = z["pixels"]
            assert len(frames) == 14
            h = observed(c, i, j, w)
            if j:
                assert np.array_equal(h[0], observed(c, i, 0, w)[0])
            for t in range(1 if j else 0, 14):
                img = pack_unfiltered(Image.fromarray(frames[t]))
                for n, s in enumerate(PROMPTS if t == 0 else PROMPTS[:1]):
                    tag = key + f"_{t:02d}_{n}"
                    dest = root / (tag + ".json")
                    if not dest.exists():
                        result = observer.request(
                            tag,
                            img,
                            items[i]["initial"],
                            message(items, i, w, "go"),
                            s,
                            8,
                            True,
                        )
                        assert result["forced"] and "text" in result
                        assert np.array_equal(
                            h[t],
                            np.load(a.capture / (tag + ".npy"), allow_pickle=False),
                        ), tag
                        save(dest, result)
            print(key, flush=True)
    finally:
        observer.s.close()


def compact(c):
    from coverage_prompt import first

    root = c / "watch"
    raw = read(root / "top.json")
    tokens = np.array(raw["tokens"]).reshape(45, 14)
    output = []
    for (i, j, w, key), row in zip(plans(), tokens, strict=True):
        h = observed(c, i, j, w)
        codes = []
        for t in range(14):
            stem = f"see{i:03d}x{j if t else 0}x{w}"
            for n in range(3 if not t else 1):
                tag = stem + f"_{t:02d}_{n}"
                obs = read(root / (tag + ".json"))
                assert obs["forced"] and obs["name"] == tag
                assert np.array_equal(h[t], captured(c, tag))
                obj = first(obs["text"])
                codes.append(NAMES.index(obj) if obj in NAMES else -1)
        d = path(c, i, "ticked", j, w, "go")
        score = read(
            c / ("confirmed" if w else "anchored") / (f"{i:03d}_" + d.name + ".json")
        )
        touch = score["contact_ms"]
        output.append(
            {
                "i": i,
                "seed": j,
                "variant": w,
                "top": row.tolist(),
                "asked": codes[:3],
                "timeline": [codes[0], *codes[3:]],
                "can_ms": touch[0] if touch else None,
                "can_in": score["second"]["outcome"] == "in",
            }
        )
    assert len(list(root.glob("see*.json"))) == 636
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("replay", "lm", "ask"))
    for name in ("root", "model", "capture"):
        p.add_argument("--" + name, type=Path, required=name == "root")
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    p.add_argument(
        "--start-at",
        type=int,
        default=0,
        help="Skip a prefix already assigned to a separate private service",
    )
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.count:
        raise ValueError("Check options")
    if a.mode == "lm":
        lm(a)
    elif a.mode == "ask":
        ask(a)
    else:
        replay(a)
