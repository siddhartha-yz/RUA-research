"""Offline LM head on the exact action inputs. No prefix modification or model decode."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from readonly_lm import read_head


def token_info(tokenizer, names):
    if not names:
        return [0, 0], [0, 0], False

    def tokens(text):
        return tokenizer.tokenize_segment(text, allow_special=False)

    space = [tokens(" " + name)[0] for name in names]
    bare = [tokens(name)[0] for name in names]
    intact = all(len(tokens(" " + name.split()[0])) == 1 for name in names)
    assert space[0] != space[1]
    return space, bare, intact


@torch.inference_mode()
def read(matrix, h, specs):
    # Exact, unaveraged, post-norm row only. The full tensor is never normalized here.
    flat = h.reshape(-1, 2048).astype(np.float32)
    x = torch.as_tensor(flat, device="cuda")
    assert torch.equal(x, x.to(matrix.dtype).float())
    ids = torch.tensor([[*s[0], *s[1]] for s in specs], device="cuda")
    assert ids.shape == (len(x), 4)
    results = []
    torch.backends.cuda.matmul.allow_tf32 = False
    for q in range(0, len(x), 32):
        v = x[q : q + 32]
        lookup = ids[q : q + 32]
        logits = linear(v.to(matrix.dtype), matrix).float()
        values = logits.gather(1, lookup)
        # Also keep a float-output dot product on the selected words for rounding checks.
        fp = (matrix[lookup].float() * v[:, None, :]).sum(-1)
        torch.testing.assert_close(fp, values, rtol=0.005, atol=0.02)
        ranks = torch.stack(
            [1 + (logits > values[:, i, None]).sum(-1) for i in range(4)], dim=1
        )
        best = torch.argmax(logits, dim=-1)
        normalizer = torch.logsumexp(logits, dim=-1)
        peak = (logits.amax(-1) - normalizer).exp()
        vals = (values - normalizer[:, None]).exp()
        for idx, prob, r, s, w, f in zip(
            best.tolist(),
            peak.tolist(),
            ranks.tolist(),
            values.tolist(),
            vals.tolist(),
            fp.tolist(),
            strict=True,
        ):
            results.append(
                {"id": idx, "prob": prob, "rank": r, "score": s, "p": w, "fp": f}
            )
    return results


def run(root, model, out):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model, trust_remote_code=True, local_files_only=True
    )
    entries = json.loads((root / "labels.json").read_text())
    with np.load(root / "saved.npz", allow_pickle=False) as z:
        h = z["first"][:, :, 0, :]
        milk = z["milk"]
    matrix = read_head(model)
    assert np.array_equal(h[16], milk[:, 0])
    info = [token_info(tokenizer, it["names"]) for it in entries]
    raw = read(matrix, h, [v for v in info for _ in range(2)])
    trace = read(matrix, milk, [info[16]] * 260)
    for j, it in enumerate(entries):
        space, bare, intact = info[j]
        it.update(space=space, bare=bare, intact=intact, raw=raw[2 * j : 2 * j + 2])
    for k in (0, 1):
        assert entries[16]["raw"][k]["score"] == trace[k * 130]["score"]
    keys = {x["id"] for x in raw + trace}
    words = {k: tokenizer.decode([k], skip_special_tokens=False) for k in keys}
    obj = {"starts": entries, "trace16": [trace[:130], trace[130:]], "words": words}
    with out.open("x") as f:
        json.dump(obj, f, allow_nan=False)
    print("positions", len(raw), len(trace), "top tokens", words)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("batch", "model", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(args.batch, args.model, args.out)
