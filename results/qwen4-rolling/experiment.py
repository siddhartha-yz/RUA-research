"""Matched counterfactual trials. No task label enters the Qwen4 model or expert."""

import torch

from policy import K


def status_only(data):
    # Only valid for this dataset slice: a second utterance vs no second utterance.
    # No indication of which object, placement, task, or which motion is appropriate.
    data.c.zero_()
    data.c[:, 2].fill_(1)


def noise_bank(n, device, seed):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.randn(n, 3 * K, 7, generator=gen, device=device)


def advance(model, proj, local, age, buf, depth, tail):
    act, x, d = model.step(proj, local, age, buf, depth, tail)
    return act, x, d


@torch.no_grad()
def warm(model, data, seed):
    # Reconstruct the same pre-intervention buffer for the two branches.
    n = len(data)
    device = data.c.device
    h = model.project(data.c.flatten(0, 1)).reshape(n, 3, 9, -1)
    noise = noise_bank(n, device, seed)
    buf = noise[:, :K]
    depth = torch.zeros(n, device=device, dtype=torch.long)
    for i in range(K):
        _, buf, depth = advance(
            model,
            h[:, 0],
            data.local[:, 0, i],
            data.age[:, 0, i],
            buf,
            depth,
            noise[:, K + i : K + i + 1],
        )
    return h, noise, buf, depth


@torch.no_grad()
def rollout(model, data, prepared, mode="retain", clamp_history=False, delay=0):
    # delay counts the number of commands irrevocably issued before the new context.
    # clamp_history=True feeds both conditions the exact reference state trajectory.
    h, noise, buf, depth = prepared
    n = len(data)
    previous = torch.cat((h[:, 1], h[:, 1]))
    current = torch.cat((h[:, 1], h[:, 2]))
    buf = buf.repeat(2, 1, 1)
    depth = depth.repeat(2)
    noise = noise.repeat(2, 1, 1)
    local = torch.cat((data.local[:, 1], data.local[:, 1 if clamp_history else 2]))
    age = torch.cat((data.age[:, 1], data.age[:, 2]))
    results = []
    for i in range(K):
        ctx = previous if mode == "stale" or i < delay else current
        if mode == "flush" and i == delay:
            # Matched reset. Both conditions pay the same cold-start cost.
            buf = noise[:, K + i : 2 * K + i]
            depth = depth * 0
        if mode == "rebuild" and i == delay:
            full = model.full(ctx, local[:, i], age[:, i], noise[:, K + i : 2 * K + i])
        if mode == "rebuild" and i >= delay:
            results.append(full[:, i - delay])
        else:
            out, buf, depth = advance(
                model,
                ctx,
                local[:, i],
                age[:, i],
                buf,
                depth,
                noise[:, 2 * K + i : 2 * K + i + 1],
            )
            results.append(out)
    return torch.stack(results, dim=1).reshape(2, n, K, 7).transpose(0, 1)


def metrics(pred, paired, target):
    # Per-family losses. Average these before taking ratios, not the other way around.
    diff = target[:, 1] - target[:, 0]
    changed = paired[:, 1] - paired[:, 0]
    return {
        "keep": (pred[:, 0] - target[:, 0]).square().mean(-1),
        "switch": (pred[:, 1] - target[:, 1]).square().mean(-1),
        "contrast_err": (changed - diff).square().mean(-1),
        "contrast_ref": diff.square().mean(-1),
        "contrast_dot": (changed * diff).mean(-1),
        "change": changed.square().mean(-1),
    }


@torch.no_grad()
def validation(model, d):
    model.eval()
    p = warm(model, d, 113)
    pred = rollout(model, d, p)
    truth = d.y[:, 1:, 0]
    loss = (pred - truth).square().mean()
    model.train()
    return round(float(loss), 9)
