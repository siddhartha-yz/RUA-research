"""Train a low-rank update inside the last Qwen4 attention output projection.

Replay only the suffix of the model that is downstream of the update, with
frozen weights and differentiable BF16 MoE computation. A live SGLang pass
with the exported update is required to measure serving performance.
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file, load_file

BASE = "model.language_model."
LAYER = BASE + "layers.39."
BF = torch.bfloat16
STAGE = (0, 10, 11, 12, 13)


class Weights:
    def __init__(self, root):
        self.root = root
        self.index = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.context = ExitStack()
        self.files = {}

    def tensor(self, k):
        p = self.index[k]
        if p not in self.files:
            self.files[p] = self.context.enter_context(
                safe_open(str(self.root / p), framework="pt", device="cpu")
            )
        return self.files[p].get_tensor(k)

    def weight(self, k):
        v = self.tensor(k + ".weight").to("cuda")
        if v.dtype == torch.float8_e4m3fn:
            s = self.tensor(k + ".weight_scale_inv").to("cuda")
            assert s.shape == (v.size(0) // 128, v.size(1) // 128)
            return (
                (v.float().view(s.shape[0], 128, s.shape[1], 128) * s[:, None, :, None])
                .reshape(v.shape)
                .bfloat16()
            )
        assert v.dtype == BF
        return v


class Streams:
    def __init__(self, w, p, last=False):
        self.norm = w.weight(p + ".hc_norm").float() + 1.0
        self.down = w.weight(p + ".input_mix_weight_down")
        self.up = w.weight(p + ".input_mix_weight_up")
        self.inject = None if last else w.weight(p + ".block_inject_weight")

    def normalize(self, x):
        q = x.float().reshape(-1, 4, 2048)
        return (
            (q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-6)).flatten(1)
            * self.norm
        ).to(BF)

    def weights(self, z):
        return (2 * torch.sigmoid(F.linear(z, self.inject) / 4)).unsqueeze(-1)

    def combine(self, z):
        k = torch.sigmoid(F.linear(F.silu(F.linear(z, self.down) / 4), self.up))
        return ((k * z).view(-1, 4, 2048)).mean(1)


def inject(x, change, weights):
    return x + (change.unsqueeze(-2) * weights).flatten(1)


class Tail:
    def __init__(self, root, ids):
        w = Weights(root)
        self.pre = Streams(w, LAYER + "attn_hyper_connection")
        self.ff = Streams(w, LAYER + "mlp_hyper_connection")
        self.final = Streams(w, BASE + "hyper_connection_mixer", True)
        self.head = (
            w.tensor("lm_head.weight")
            .index_select(0, torch.as_tensor(ids))
            .float()
            .to("cuda")
        )
        self.routing = w.weight(LAYER + "mlp.gate")
        self.shared = w.weight(LAYER + "mlp.shared_expert_gate")
        self.ws = [
            w.weight(LAYER + "mlp.shared_expert." + name + "_proj")
            for name in ("gate", "up", "down")
        ]

        def collect(n):
            blocks = [w.weight(LAYER + f"mlp.experts.{i}.{n}_proj") for i in range(256)]
            return torch.stack(blocks)

        self.w1 = torch.cat([collect("gate"), collect("up")], 1).contiguous()
        self.w2 = collect("down").contiguous()
        w.context.close()
        torch.cuda.synchronize()

    def moe(self, x):
        route = F.linear(x, self.routing)
        top, idx = torch.topk(route.float(), 8, dim=-1)
        weights = F.softmax(top, -1).to(BF)
        group_idx = idx.reshape(-1)
        order = torch.argsort(group_idx)
        # A single segmented matmul per input/output expert projection.
        ends = (
            torch.zeros(256, device=x.device, dtype=torch.int32)
            .scatter_add_(0, group_idx, torch.ones_like(group_idx, dtype=torch.int32))
            .cumsum(0, dtype=torch.int32)
        )
        xx = x.index_select(0, order // 8)
        gu = F.grouped_mm(xx, self.w1.transpose(1, 2), offs=ends)
        g, u = gu.chunk(2, 1)
        v = F.grouped_mm(F.silu(g) * u, self.w2.transpose(1, 2), offs=ends)
        ordered = v.index_select(0, order.argsort()).view(len(x), 8, 2048)
        y = (ordered * weights.unsqueeze(-1)).sum(1)
        shared = F.linear(
            F.silu(F.linear(x, self.ws[0])) * F.linear(x, self.ws[1]), self.ws[2]
        )
        return y + torch.sigmoid(F.linear(x, self.shared)) * shared

    def __call__(self, resid, attn, orig, adapter, more=False):
        z = self.pre.normalize(resid)
        attn_add = adapter(attn.float()) if adapter is not None else 0.0
        proj = orig + (attn_add.to(BF) if adapter is not None else 0.0)
        x = inject(resid, proj, self.pre.weights(z))
        z = self.ff.normalize(x)
        post = inject(x, self.moe(self.ff.combine(z)), self.ff.weights(z))
        final = self.final.combine(self.final.normalize(post))
        logits = F.linear(final.float(), self.head)
        if more:
            return logits, post, final
        return logits.view(-1, 5, 36)


class Adapter(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.A = nn.Parameter(torch.randn(rank, 4096, device="cuda") / 64.0)
        self.B = nn.Parameter(torch.zeros(2048, rank, device="cuda"))

    def forward(self, x):
        return F.linear(F.linear(x, self.A), self.B)

    def save(self, path):
        save_file({"A": self.A.detach().cpu(), "B": self.B.detach().cpu()}, str(path))


def data(folder, limit=0, detail=False):
    keys = ["resid", "attn", "orig_out", "labels"]
    if detail:
        keys += ["post", "final", "subset", "native"]
    raw = {k: [] for k in keys}
    ids = None
    for i, p in enumerate(sorted(folder.glob("*.npz"))):
        if limit and i >= limit:
            break
        with np.load(p, allow_pickle=False) as z:
            if ids is None:
                ids = z["ids"]
            else:
                assert np.array_equal(z["ids"], ids)
            for k in keys:
                raw[k].append(z[k])

    def convert(a):
        v = torch.from_numpy(np.concatenate(a)).to("cuda")
        return v.contiguous().view(BF) if v.dtype == torch.uint16 else v

    return ids, {k: convert(v) for k, v in raw.items()}


def inputs(d, idx):
    return [d[k][idx].flatten(0, 1) for k in ("resid", "attn", "orig_out")]


def split(logits):
    letters = torch.logaddexp(logits[:, :, :14], logits[:, :, 14:28])
    return [
        letters[:, 0, list(STAGE)],
        letters[:, 1, :10],
        logits[:, 2, 28:36],
        logits[:, 3, 28:36],
        letters[:, 4],
    ]


def loss(logits, labels, weights):
    terms = []
    for t, (c, q) in enumerate(zip(split(logits), labels.unbind(1), strict=True)):
        terms.append(
            F.cross_entropy(c, q, ignore_index=-1, reduction="sum")
            / (q >= 0).sum().clamp_min(1)
        )
    return (torch.stack(terms) * weights).sum()


def ratios(scores, y):
    p = torch.stack([z.argmax(-1) for z in split(scores)], 1)

    def acc(x, t):
        mask = t >= 0
        return round(float(((x == t) & mask).sum() / mask.sum().clamp_min(1)), 5)

    values = [acc(s, t) for s, t in zip(p.T, y.T, strict=True)]
    op = torch.as_tensor(STAGE, device=y.device)[p[:, 0]]
    picked = torch.where(op == 0, p[:, 1], op)
    return dict(
        slot=acc(picked, y[:, -1]),
        phase=values[0],
        name=values[1],
        x=values[2],
        y=values[3],
        action=values[4],
    )


@torch.inference_mode()
def verify(tail, d, adapter):
    sl = slice(0, min(16, len(d["labels"])))
    subset, post, final = tail(*inputs(d, sl), adapter, more=True)
    actual = d["final"][sl].flatten(0, 1)
    real = d["post"][sl].flatten(0, 1).float()
    logits = d["subset"][sl].flatten(0, 1)
    same = tail.final.combine(tail.final.normalize(real.to(BF))).float()
    rec = dict(
        post_cos=float(F.cosine_similarity(post.float(), real).mean()),
        mix_cos=float(F.cosine_similarity(same, actual).mean()),
        final_cos=float(F.cosine_similarity(final.float(), actual).mean()),
        mean_logit=float((subset - logits).abs().mean()),
        max_logit=float((subset - logits).abs().amax()),
        same_top=float((subset.argmax(-1) == logits.argmax(-1)).float().mean()),
    )
    print("numerics", rec, flush=True)
    return rec


def scores(tail, d, adapter, batch):
    with torch.no_grad():
        parts = [
            tail(*inputs(d, slice(i, i + batch)), adapter)
            for i in range(0, len(d["labels"]), batch)
        ]
        return torch.cat(parts)


def run(a):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    ids, dev = data(a.dev, detail=True)
    tail = Tail(Path(os.environ["Q4"]), ids)
    tune = Adapter(a.rank)
    if a.compare:
        tune.load_state_dict(load_file(str(a.compare)))
    print("loaded in", round(time.perf_counter() - start, 1), "s", flush=True)
    audit = verify(tail, dev, tune)
    if a.compare:
        return
    assert audit["mix_cos"] > 0.99 and audit["final_cos"] > 0.98
    _, train = data(a.train, limit=2 if a.smoke else 0)
    n = len(train["labels"])
    print("train / dev", n, len(dev["labels"]), flush=True)
    a.out.mkdir(exist_ok=False, parents=True)
    opt = torch.optim.AdamW(tune.parameters(), lr=a.lr, fused=True, weight_decay=0.01)
    batches = a.steps if not a.smoke else 6
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=batches, pct_start=0.08
    )
    weights = torch.tensor(a.weights, device="cuda", dtype=torch.float)
    report = {
        "audit": audit,
        "initial": ratios(dev["subset"], dev["labels"]),
        "train_count": n,
        "dev_count": len(dev["labels"]),
        "rank": a.rank,
        "lr": a.lr,
        "seed": a.seed,
        "steps": batches,
        "batch": a.batch,
        "weights": a.weights,
        "runs": [],
    }
    print("initial", report["initial"], flush=True)
    best = -1
    losses = []
    for i in range(1, batches + 1):
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(n, (a.batch,), device="cuda")
        pred = tail(*inputs(train, idx), tune)
        error = loss(pred, train["labels"][idx], weights)
        error.backward()
        torch.nn.utils.clip_grad_norm_(tune.parameters(), 5.0)
        opt.step()
        scheduler.step()
        losses.append(error.detach())
        if i % a.every == 0 or i == batches:
            guess = scores(tail, dev, tune, a.batch)
            numeric = ratios(guess, dev["labels"])
            numeric["spatial"] = ratios(
                guess.reshape(-1, 4, 5, 36)[:, :2].flatten(0, 1),
                dev["labels"].reshape(-1, 4, 5)[:, :2].flatten(0, 1),
            )["slot"]
            with torch.no_grad():
                change = tune(dev["attn"].float())
                scale = float(
                    change.norm(dim=-1).mean()
                    / dev["orig_out"].float().norm(dim=-1).mean()
                )
            row = dict(
                step=i,
                loss=round(float(torch.stack(losses).mean()), 5),
                delta_ratio=scale,
                seconds=time.perf_counter() - start,
                **numeric,
            )
            assert np.isfinite(row["loss"])
            print(row, flush=True)
            report["runs"].append(row)
            losses.clear()
            tune.save(a.out / f"step{i}.safetensors")
            if numeric["slot"] > best:
                best = numeric["slot"]
                report["best"] = i
                tune.save(a.out / "best.safetensors")
            (a.out / "train.json").write_text(json.dumps(report))
    print("best step", report["best"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--weights", type=float, nargs=5, default=[1.0, 1.0, 0.2, 0.2, 1.0])
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--compare", type=Path)
    run(p.parse_args())
