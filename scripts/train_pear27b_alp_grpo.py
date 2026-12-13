#!/usr/bin/env python3
"""Phase 15B 6-GPU Pure-BF16 FSDP2 LoRA Trainer for PEAR-27B Iterative ALP Wall-Clock GRPO.

Clean extension of `scripts/train_pear27b_fsdp2_lora.py` (`Qwen3_5ForConditionalGeneration`,
64 sharded decoder layers, regex PEFT LoRA targeting exact 496 LM + 2 `visual.merger.linear_fc[12]`
modules with 0 ViT block collision, 4 RoPE buffer re-inits, exact `reasoning_content` split &
prefix-diff mask, `max_seq_len=12288`, 2,048-tok chunked FP32 `lm_head`):

Key Phase 15B ALP-GRPO Additions:
  1. **Zero-Extra-VRAM Exact Reference KL Anchor:** Starting from the round's merged checkpoint
     (e.g. Round 1 = `pear27b_grounded_v2_ep1_merged`), `backbone(batch)` with LoRA enabled gives
     `logp_theta`, while `with disable_lora_adapters(model), torch.no_grad(): backbone(batch)`
     gives EXACT `logp_ref` at **0 extra model VRAM** (step-0 initial KL == 0.0!).
  2. **Asymmetric Clamped ALP-GRPO Loss (inside 2,048-tok chunked FP32 `lm_head`):**
       - `w = advantage if advantage > 0 else neg_scale * advantage` (default `--neg-scale 0.25`)
       - `delta = clamp(logp_ref - logp_theta, -10.0, 10.0)`
       - Schulman `k3_kl = exp(delta) - delta - 1.0` (strictly `>= 0`)
       - `turn_loss = -w * mean(logp_theta) + kl_beta * mean(k3_kl)` (default `--kl-beta 0.04`)
  3. **Safety & Telemetry:** Supports `--max-steps 3` preflight, saves clean per-epoch/final LoRA
     (`._checkpoint_wrapped_module.` stripped), and logs `mean_kl`, `pg_loss`, `pos_turns`,
     `neg_turns`, `peak_vram_alloc_gib`, `nan_or_inf_detected` into `--summary-json`.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Iterator

from train_pear27b_fsdp2_lora import (
    IGNORE_INDEX,
    _encode_real_row,
    _find_decoder_layers,
    _find_vision_module,
    _init_lora_params,
    _load_real_jsonl_rows,
    _reinit_rope_buffers,
    _save_lora_checkpoint,
    _stream_load_safetensors_into_fsdp2,
    _unwrap_base_hf_model,
    build_pear27b_lora_regex,
    compute_cosine_lr,
    read_host_ram_gib,
    should_save_final_checkpoint,
)


def compute_asymmetric_advantage_weight(advantage: float, *, neg_scale: float = 0.25) -> float:
    """Apply asymmetric damping (`neg_scale`) to negative advantages to prevent syntax/entropy collapse."""
    return float(advantage) if advantage > 0.0 else float(neg_scale) * float(advantage)


def filter_alp_grpo_rows(
    raw_rows: list[dict[str, Any]],
    *,
    positive_only: bool = False,
    neg_scale: float = 0.25,
    min_abs_adv: float = 1e-3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter ALP-GRPO rows before building dataloader/step count; returns `(kept_rows, filter_stats)`."""
    if positive_only:
        kept = [r for r in raw_rows if float(r.get("advantage", 0.0)) > 0.0]
        dropped_nonpos = len(raw_rows) - len(kept)
    else:
        kept = [r for r in raw_rows if abs(float(r.get("advantage", 0.0))) >= min_abs_adv]
        dropped_nonpos = 0
    weights = [
        compute_asymmetric_advantage_weight(float(r["advantage"]), neg_scale=neg_scale)
        for r in kept
    ]
    mean_w = round(sum(weights) / len(weights), 6) if weights else 0.0
    stats = {
        "positive_only": bool(positive_only),
        "raw_rows_loaded": len(raw_rows),
        "filtered_positive_only_rows": len(kept) if positive_only else 0,
        "dropped_nonpositive_rows": dropped_nonpos,
        "mean_weight": mean_w,
    }
    return kept, stats


def compute_alp_grpo_loss_from_logps(
    logp_theta: Any,
    logp_ref: Any,
    *,
    advantage: float,
    neg_scale: float = 0.25,
    kl_beta: float = 0.04,
    kl_delta_clip: float = 10.0,
) -> tuple[Any, float, float]:
    """Pure tensor ALP-GRPO loss + Schulman k3 KL (`>= 0`); returns `(loss, pg_loss_val, mean_kl_val)`."""
    import torch

    w = compute_asymmetric_advantage_weight(advantage, neg_scale=neg_scale)
    mean_logp = logp_theta.mean()
    delta = torch.clamp(logp_ref.detach() - logp_theta, min=-kl_delta_clip, max=kl_delta_clip)
    k3_kl = torch.exp(delta) - delta - 1.0
    mean_kl = k3_kl.mean()
    pg_loss = -w * mean_logp
    total_loss = pg_loss + float(kl_beta) * mean_kl
    return total_loss, float(pg_loss.detach().float().item()), float(mean_kl.detach().float().item())


@contextlib.contextmanager
def disable_lora_adapters(model: Any) -> Iterator[None]:
    """Toggle ONLY `layer._disable_adapters` on PEFT `BaseTunerLayer`s without mutating `requires_grad`.

    Note: PEFT's `model.disable_adapter()` / `enable_adapters(False)` temporarily clears `requires_grad`
    on LoRA weights, which causes PyTorch 2.14 FSDP2 `_init_mp_dtypes()` on Pass 1 to cache
    `_orig_dtype=bfloat16` instead of `float32` and fail on Pass-2 backward grad assignment. Setting
    `_disable_adapters` directly bypasses LoRA in forward while keeping `requires_grad` untouched!
    """
    from peft.tuners.tuners_utils import BaseTunerLayer

    tuner_layers = [m for m in model.modules() if isinstance(m, BaseTunerLayer)]
    if not tuner_layers:
        raise RuntimeError("No PEFT BaseTunerLayer modules found to disable for reference KL!")

    prev_states = [bool(getattr(layer, "_disable_adapters", False)) for layer in tuner_layers]
    try:
        for layer in tuner_layers:
            layer._disable_adapters = True
        yield
    finally:
        for layer, prev in zip(tuner_layers, prev_states):
            layer._disable_adapters = prev


def chunked_alp_grpo_loss(
    model: Any,
    inputs: dict[str, Any],
    *,
    advantage: float,
    neg_scale: float = 0.25,
    kl_beta: float = 0.04,
    kl_delta_clip: float = 10.0,
    logit_chunk_size: int = 2048,
) -> tuple[Any, dict[str, float]]:
    """Compute zero-extra-VRAM exact-ref ALP-GRPO loss inside 2,048-token chunked FP32 `lm_head`."""
    import torch
    import torch.nn.functional as F

    labels = inputs.pop("labels")
    if labels.shape[0] != 1:
        raise ValueError(f"Expected micro-batch size 1, got {labels.shape[0]}")

    base = _unwrap_base_hf_model(model)
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is None or lm_head is None:
        raise RuntimeError(f"Could not locate backbone/lm_head inside {type(base).__name__}")

    target = labels[0, 1:]
    keep = torch.nonzero(target != IGNORE_INDEX, as_tuple=False).squeeze(-1)
    n_tok = int(keep.numel())
    if n_tok == 0:
        raise ValueError("Batch has zero supervised assistant tokens")
    targets = target.index_select(0, keep)

    # Pass 1 (ZERO extra model/activation VRAM): exact reference log-probs with LoRA disabled!
    with disable_lora_adapters(model), torch.no_grad():
        ref_out = backbone(**inputs, use_cache=False)
        ref_hidden = ref_out.last_hidden_state[0].index_select(0, keep)
        ref_logp_chunks: list[torch.Tensor] = []
        chunk_sz = logit_chunk_size if logit_chunk_size > 0 else n_tok
        for start in range(0, n_tok, chunk_sz):
            end = min(start + chunk_sz, n_tok)
            ref_logits = lm_head(ref_hidden[start:end]).float()
            ref_lp = -F.cross_entropy(ref_logits, targets[start:end], reduction="none")
            ref_logp_chunks.append(ref_lp.detach())
        ref_logp_all = torch.cat(ref_logp_chunks, dim=0)
        del ref_out, ref_hidden, ref_logp_chunks

    # Pass 2 (trainable policy with LoRA enabled + activation checkpointing): chunked PG + Schulman k3 KL
    w = compute_asymmetric_advantage_weight(advantage, neg_scale=neg_scale)
    pol_out = backbone(**inputs, use_cache=False)
    pol_hidden = pol_out.last_hidden_state[0].index_select(0, keep)

    total_loss_sum = torch.zeros((), device=pol_hidden.device, dtype=torch.float32)
    pg_sum_val = 0.0
    kl_sum_val = 0.0
    logp_sum_val = 0.0

    def _chunk_grpo_sum(
        h_chunk: torch.Tensor, t_chunk: torch.Tensor, ref_lp_chunk: torch.Tensor
    ) -> torch.Tensor:
        logits = lm_head(h_chunk).float()
        logp_th = -F.cross_entropy(logits, t_chunk, reduction="none")
        delta = torch.clamp(ref_lp_chunk - logp_th, min=-kl_delta_clip, max=kl_delta_clip)
        k3_kl = torch.exp(delta) - delta - 1.0
        return (-w * logp_th + float(kl_beta) * k3_kl).sum()

    def _chunk_metrics_nograd(
        h_chunk: torch.Tensor, t_chunk: torch.Tensor, ref_lp_chunk: torch.Tensor
    ) -> tuple[float, float, float]:
        with torch.no_grad():
            logits = lm_head(h_chunk.detach()).float()
            logp_th = -F.cross_entropy(logits, t_chunk, reduction="none")
            delta = torch.clamp(ref_lp_chunk - logp_th, min=-kl_delta_clip, max=kl_delta_clip)
            k3_kl = torch.exp(delta) - delta - 1.0
            return (
                float((-w * logp_th).sum().item()),
                float(k3_kl.sum().item()),
                float(logp_th.sum().item()),
            )

    chunk_sz = logit_chunk_size if logit_chunk_size > 0 else n_tok
    for start in range(0, n_tok, chunk_sz):
        end = min(start + chunk_sz, n_tok)
        h_chunk = pol_hidden[start:end]
        t_chunk = targets[start:end]
        r_chunk = ref_logp_all[start:end]
        if h_chunk.requires_grad or any(p.requires_grad for p in lm_head.parameters()):
            c_loss = torch.utils.checkpoint.checkpoint(
                _chunk_grpo_sum, h_chunk, t_chunk, r_chunk, use_reentrant=False
            )
        else:
            c_loss = _chunk_grpo_sum(h_chunk, t_chunk, r_chunk)
        total_loss_sum = total_loss_sum + c_loss

        pg_c, kl_c, lp_c = _chunk_metrics_nograd(h_chunk, t_chunk, r_chunk)
        pg_sum_val += pg_c
        kl_sum_val += kl_c
        logp_sum_val += lp_c

    inv_n = 1.0 / float(n_tok)
    turn_loss = total_loss_sum * inv_n
    metrics = {
        "loss": float(turn_loss.detach().float().item()),
        "pg_loss": pg_sum_val * inv_n,
        "mean_kl": kl_sum_val * inv_n,
        "mean_logp": logp_sum_val * inv_n,
        "supervised_tokens": float(n_tok),
        "weight_w": float(w),
    }
    return turn_loss, metrics


def compute_alp_grpo_scalar_math(
    logp_theta: list[float],
    logp_ref: list[float],
    *,
    advantage: float,
    neg_scale: float = 0.25,
    kl_beta: float = 0.04,
    kl_delta_clip: float = 10.0,
) -> tuple[float, float, float, list[float]]:
    """Pure-Python reference math for ALP-GRPO loss, Schulman k3 KL, and exact dL/d(logp_theta)."""
    n = len(logp_theta)
    assert n > 0 and len(logp_ref) == n
    w = compute_asymmetric_advantage_weight(advantage, neg_scale=neg_scale)
    pg_sum = 0.0
    kl_sum = 0.0
    grads: list[float] = []
    for lp_th, lp_rf in zip(logp_theta, logp_ref):
        raw_delta = lp_rf - lp_th
        delta = max(-kl_delta_clip, min(kl_delta_clip, raw_delta))
        k3 = math.exp(delta) - delta - 1.0
        pg_sum += -w * lp_th
        kl_sum += k3
        # d(k3)/d(lp_th) = -(exp(delta) - 1) inside unclamped region, 0 if clamped
        dk3_dlp = -(math.exp(delta) - 1.0) if -kl_delta_clip < raw_delta < kl_delta_clip else 0.0
        grads.append((-w + float(kl_beta) * dk3_dlp) / float(n))
    pg_loss = pg_sum / float(n)
    mean_kl = kl_sum / float(n)
    total_loss = pg_loss + float(kl_beta) * mean_kl
    return total_loss, pg_loss, mean_kl, grads


def _run_self_test() -> int:
    # 1. Verify asymmetric damping weights (pure CPU)
    assert compute_asymmetric_advantage_weight(1.5, neg_scale=0.25) == 1.5
    assert abs(compute_asymmetric_advantage_weight(-1.6, neg_scale=0.25) - (-0.4)) < 1e-9

    # 2. Verify exact Schulman k3 KL >= 0 strictly (0 at exact match, strictly > 0 on +/- shifts, finite at +/-15)
    ref_lp = [-0.2, -1.5, -0.8, -2.3]
    loss0, pg0, kl0, grads0_pos = compute_alp_grpo_scalar_math(
        ref_lp, ref_lp, advantage=1.0, neg_scale=0.25, kl_beta=0.04
    )
    assert abs(kl0) < 1e-12, f"Expected exact 0 KL at step 0, got {kl0}"
    assert abs(loss0 - pg0) < 1e-12
    assert all(g < 0.0 for g in grads0_pos), "Positive advantage must have dL/dlogp < 0 (increase logp)!"

    _, _, kl0_neg, grads0_neg = compute_alp_grpo_scalar_math(
        ref_lp, ref_lp, advantage=-1.0, neg_scale=0.25, kl_beta=0.04
    )
    assert abs(kl0_neg) < 1e-12
    assert all(g > 0.0 for g in grads0_neg), "Negative advantage must have dL/dlogp > 0 (decrease logp)!"
    for gp, gn in zip(grads0_pos, grads0_neg):
        assert abs(abs(gn) / abs(gp) - 0.25) < 1e-9, f"Expected 0.25x asymmetric damping, got {abs(gn)/abs(gp)}"

    for shift in (-3.0, -0.5, 0.5, 3.0, 15.0, -15.0):
        pol_shifted = [x + shift for x in ref_lp]
        loss_s, _pg_s, kl_s, grads_s = compute_alp_grpo_scalar_math(
            pol_shifted, ref_lp, advantage=-1.0, neg_scale=0.25, kl_beta=0.04
        )
        assert kl_s > 0.0 and math.isfinite(kl_s) and math.isfinite(loss_s), f"Invalid k3 KL for shift={shift}: {kl_s}"
        assert all(math.isfinite(g) for g in grads_s), f"Non-finite gradient for shift={shift}"

    # 3. Optional PyTorch autograd parity check when torch is available (e.g. on compute-node)
    torch_checked = False
    try:
        import torch

        t_ref = torch.tensor(ref_lp, dtype=torch.float32)
        t_pos = t_ref.clone().requires_grad_(True)
        tl_p, tpg_p, tkl_p = compute_alp_grpo_loss_from_logps(t_pos, t_ref, advantage=1.0, neg_scale=0.25, kl_beta=0.04)
        assert abs(tkl_p) < 1e-7 and abs(tl_p.item() - loss0) < 1e-5
        tl_p.backward()
        assert torch.allclose(t_pos.grad, torch.tensor(grads0_pos, dtype=torch.float32), atol=1e-6)

        t_neg = t_ref.clone().requires_grad_(True)
        tl_n, _, _ = compute_alp_grpo_loss_from_logps(t_neg, t_ref, advantage=-1.0, neg_scale=0.25, kl_beta=0.04)
        tl_n.backward()
        assert torch.allclose(t_neg.grad, torch.tensor(grads0_neg, dtype=torch.float32), atol=1e-6)
        torch_checked = True
    except ModuleNotFoundError:
        pass

    # 4. Verify --positive-only filtering before step count calculation
    toy_rows = [
        {"advantage": 1.2},
        {"advantage": 0.4},
        {"advantage": 0.0},
        {"advantage": -0.6},
        {"advantage": -1.5},
    ]
    kept_pos, st_pos = filter_alp_grpo_rows(toy_rows, positive_only=True, neg_scale=0.25)
    assert len(kept_pos) == 2 and all(r["advantage"] > 0 for r in kept_pos)
    assert st_pos["filtered_positive_only_rows"] == 2
    assert st_pos["dropped_nonpositive_rows"] == 3
    assert abs(st_pos["mean_weight"] - 0.8) < 1e-6, f"Unexpected pos mean_weight: {st_pos}"
    kept_all, st_all = filter_alp_grpo_rows(toy_rows, positive_only=False, neg_scale=0.25)
    assert len(kept_all) == 4 and st_all["dropped_nonpositive_rows"] == 0

    print(
        f"TRAIN_PEAR27B_ALP_GRPO_SELF_TEST_OK: Schulman k3_kl >= 0 (exact 0 at ref match, clamped finite at +/-15), "
        f"asymmetric neg_scale=0.25 damping, --positive-only filtering & gradient signs verified (torch_autograd={torch_checked})."
    )
    return 0


def run_alp_grpo(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t_boot0 = time.monotonic()
    model_path = Path(args.model_path).resolve()
    cfg = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "use_cache"):
        cfg.text_config.use_cache = False

    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)

    # 1. Meta-device skeleton + exact 496 LM (+2 visual.merger projector) PEFT LoRA
    with torch.device("meta"):
        base_model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16, trust_remote_code=True)

    target_regex = build_pear27b_lora_regex(include_projector=args.include_projector)
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha if args.lora_alpha is not None else args.lora_rank * 2,
        lora_dropout=args.lora_dropout,
        target_modules=target_regex,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)

    # 2. Activation checkpointing + disjoint FSDP2 `fully_shard`
    decoder_layers = _find_decoder_layers(model)
    if args.activation_checkpointing and decoder_layers:
        layer_cls_set = {type(layer) for layer in decoder_layers}
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(m, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda m: type(m) in layer_cls_set,
        )

    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    vis_mod = _find_vision_module(model)
    if vis_mod is not None:
        fully_shard(vis_mod, mp_policy=mp_policy)
    for layer in decoder_layers:
        fully_shard(layer, mp_policy=mp_policy)

    hf_base = _unwrap_base_hf_model(model)
    if getattr(hf_base, "model", None) is not None:
        fully_shard(hf_base.model, mp_policy=mp_policy)
    if getattr(hf_base, "lm_head", None) is not None:
        fully_shard(hf_base.lm_head, mp_policy=mp_policy)
    fully_shard(model, mp_policy=mp_policy)

    # 3. Materialize 1/6 shards -> load round merged base weights -> zero-init lora_B (exact ref match!) -> re-init RoPE
    model.to_empty(device=device)
    load_stats = _stream_load_safetensors_into_fsdp2(model, model_path, rank=rank)
    trainable_params, lora_tensor_count = _init_lora_params(model)
    rope_reinited = _reinit_rope_buffers(model, device=device, cfg=cfg)

    dist.barrier()
    torch.cuda.synchronize()
    boot_sec = round(time.monotonic() - t_boot0, 2)
    if rank == 0:
        print(
            f"[pear27b-alp-grpo] Ready in {boot_sec}s | layers={len(decoder_layers)} "
            f"| include_projector={args.include_projector} | lora_tensors={lora_tensor_count} "
            f"| trainable_params={trainable_params:,} | rope_reinit={len(rope_reinited)} "
            f"| kl_beta={args.kl_beta} | neg_scale={args.neg_scale} | {read_host_ram_gib()}",
            flush=True,
        )

    # 4. Load verified ALP-GRPO JSONL rows (zero-leak check + optional --positive-only pre-filter)
    raw_rows = _load_real_jsonl_rows(Path(args.data_jsonl))
    rows, filter_stats = filter_alp_grpo_rows(
        raw_rows,
        positive_only=args.positive_only,
        neg_scale=args.neg_scale,
        min_abs_adv=1e-3,
    )
    if not rows:
        raise ValueError(
            f"No rows left after filtering (positive_only={args.positive_only}) in {args.data_jsonl}"
        )

    pos_rows_total = sum(1 for r in rows if float(r["advantage"]) > 0.0)
    neg_rows_total = len(rows) - pos_rows_total

    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    global_batch = world_size * args.grad_accum
    steps_per_epoch = max(1, len(rows) // global_batch)
    total_steps = steps_per_epoch * max(1, args.epochs)
    run_steps = min(total_steps, args.max_steps) if args.max_steps > 0 else total_steps

    if rank == 0:
        print(
            f"[pear27b-alp-grpo] Schedule: rows={len(rows)} (pos={pos_rows_total}, neg={neg_rows_total}, "
            f"positive_only={args.positive_only}, dropped_nonpos={filter_stats['dropped_nonpositive_rows']}, "
            f"mean_weight={filter_stats['mean_weight']}) "
            f"| epochs={args.epochs} | steps={run_steps}/{total_steps} | global_batch={global_batch} "
            f"| max_seq_len={args.max_seq_len} | lr={args.lr} | kl_beta={args.kl_beta} | neg_scale={args.neg_scale}",
            flush=True,
        )

    epoch_orders: dict[int, list[int]] = {}
    for ep_i in range(max(1, args.epochs) + 1):
        idxs = list(range(len(rows)))
        random.Random(args.seed + ep_i).shuffle(idxs)
        epoch_orders[ep_i] = idxs

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    step_logs: list[dict[str, Any]] = []
    saved_checkpoints: list[str] = []
    nan_detected = False
    total_pos_seen = 0
    total_neg_seen = 0

    for step in range(run_steps):
        cur_epoch = step // max(1, steps_per_epoch)
        step_in_epoch = step % max(1, steps_per_epoch)
        cur_lr = compute_cosine_lr(
            step, total_steps, args.lr, warmup_ratio=args.warmup_ratio, min_lr_ratio=args.min_lr_ratio
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        t_step0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_pg = 0.0
        accum_kl = 0.0
        step_tokens = 0
        step_pos = 0
        step_neg = 0

        for ga in range(args.grad_accum):
            order = epoch_orders[cur_epoch]
            row_idx = order[(step_in_epoch * global_batch + ga * world_size + rank) % len(order)]
            row = rows[row_idx]
            adv = float(row["advantage"])
            if adv > 0.0:
                step_pos += 1
            else:
                step_neg += 1

            batch = _encode_real_row(
                row,
                processor,
                max_seq_len=args.max_seq_len,
                reasoning_effort=args.reasoning_effort,
                device=device,
            )
            step_tokens += int(batch["input_ids"].numel())
            loss, m = chunked_alp_grpo_loss(
                model,
                batch,
                advantage=adv,
                neg_scale=args.neg_scale,
                kl_beta=args.kl_beta,
                kl_delta_clip=args.kl_delta_clip,
                logit_chunk_size=args.logit_chunk_size,
            )
            (loss / float(args.grad_accum)).backward()
            accum_loss += m["loss"] / float(args.grad_accum)
            accum_pg += m["pg_loss"] / float(args.grad_accum)
            accum_kl += m["mean_kl"] / float(args.grad_accum)

        grad_norm_t = torch.nn.utils.clip_grad_norm_(opt_params, max_norm=args.max_grad_norm)
        grad_norm = float(grad_norm_t.full_tensor().item() if hasattr(grad_norm_t, "full_tensor") else grad_norm_t.item())
        optimizer.step()
        torch.cuda.synchronize()
        step_sec = round(time.monotonic() - t_step0, 3)

        if not (math.isfinite(accum_loss) and math.isfinite(accum_pg) and math.isfinite(accum_kl) and math.isfinite(grad_norm)):
            nan_detected = True

        rank_stat = {
            "rank": rank,
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
            "loss": round(accum_loss, 5),
            "pg_loss": round(accum_pg, 5),
            "mean_kl": round(accum_kl, 6),
            "tokens": step_tokens,
            "pos_turns": step_pos,
            "neg_turns": step_neg,
        }
        gathered: list[dict[str, Any]] = [None] * world_size  # type: ignore
        dist.all_gather_object(gathered, rank_stat)

        if rank == 0:
            mean_loss = round(sum(x["loss"] for x in gathered) / world_size, 5)
            mean_pg = round(sum(x["pg_loss"] for x in gathered) / world_size, 5)
            mean_kl = round(sum(x["mean_kl"] for x in gathered) / world_size, 6)
            cluster_toks = sum(int(x["tokens"]) for x in gathered)
            c_pos = sum(int(x["pos_turns"]) for x in gathered)
            c_neg = sum(int(x["neg_turns"]) for x in gathered)
            total_pos_seen += c_pos
            total_neg_seen += c_neg
            max_alloc = max(x["peak_alloc_gib"] for x in gathered)
            max_resv = max(x["peak_reserved_gib"] for x in gathered)
            ram = read_host_ram_gib()
            rec = {
                "step": step + 1,
                "epoch": cur_epoch + 1,
                "lr": round(cur_lr, 8),
                "loss": mean_loss,
                "pg_loss": mean_pg,
                "mean_kl": mean_kl,
                "pos_turns": c_pos,
                "neg_turns": c_neg,
                "grad_norm": round(grad_norm, 5),
                "step_sec": step_sec,
                "cluster_tokens": cluster_toks,
                "max_peak_vram_alloc_gib": max_alloc,
                "max_peak_vram_reserved_gib": max_resv,
                **ram,
            }
            step_logs.append(rec)
            print(
                f"[ALP-GRPO ep {cur_epoch + 1} step {step + 1}/{run_steps}] lr={cur_lr:.2e} "
                f"loss={mean_loss:.4f} pg={mean_pg:.4f} kl={mean_kl:.5f} (+{c_pos}/-{c_neg}) "
                f"gnorm={grad_norm:.4f} sec={step_sec:.2f}s peak_alloc={max_alloc:.2f}GiB "
                f"peak_resv={max_resv:.2f}GiB host_ram={ram['host_ram_used_gib']:.1f}GiB",
                flush=True,
            )

        is_epoch_end = ((step + 1) % max(1, steps_per_epoch) == 0)
        if args.save_lora_dir is not None and is_epoch_end:
            ep_dir = Path(args.save_lora_dir) / f"epoch_{cur_epoch + 1}"
            _save_lora_checkpoint(model, lora_cfg, ep_dir, rank)
            if rank == 0:
                saved_checkpoints.append(str(ep_dir))

    if (
        not nan_detected
        and args.save_lora_dir is not None
        and should_save_final_checkpoint(start_step=0, end_step=run_steps, steps_per_epoch=steps_per_epoch)
    ):
        final_dir = Path(args.save_lora_dir) / "final"
        _save_lora_checkpoint(model, lora_cfg, final_dir, rank)
        if rank == 0:
            saved_checkpoints.append(str(final_dir))

    if rank == 0 and args.summary_json is not None:
        out_p = Path(args.summary_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        mean_kl_all = round(sum(s["mean_kl"] for s in step_logs) / len(step_logs), 6) if step_logs else 0.0
        max_kl_all = round(max((s["mean_kl"] for s in step_logs), default=0.0), 6)
        mean_pg_all = round(sum(s["pg_loss"] for s in step_logs) / len(step_logs), 5) if step_logs else 0.0
        summary = {
            "model_path": str(model_path),
            "data_jsonl": str(args.data_jsonl),
            "world_size": world_size,
            "max_seq_len": args.max_seq_len,
            "epochs": args.epochs,
            "run_steps": run_steps,
            "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "kl_beta": args.kl_beta,
            "neg_scale": args.neg_scale,
            "positive_only": args.positive_only,
            "filtered_positive_only_rows": filter_stats["filtered_positive_only_rows"],
            "dropped_nonpositive_rows": filter_stats["dropped_nonpositive_rows"],
            "mean_weight": filter_stats["mean_weight"],
            "kl_delta_clip": args.kl_delta_clip,
            "reasoning_effort": args.reasoning_effort,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha if args.lora_alpha is not None else args.lora_rank * 2,
            "include_projector": args.include_projector,
            "target_regex": target_regex,
            "lora_tensor_count": lora_tensor_count,
            "trainable_lora_params": trainable_params,
            "grad_accum": args.grad_accum,
            "logit_chunk_size": args.logit_chunk_size,
            "activation_checkpointing": args.activation_checkpointing,
            "boot_sec": boot_sec,
            "load_stats": load_stats,
            "dataset_pos_rows": pos_rows_total,
            "dataset_neg_rows": neg_rows_total,
            "pos_turns": total_pos_seen,
            "neg_turns": total_neg_seen,
            "mean_kl": mean_kl_all,
            "max_step_kl": max_kl_all,
            "step0_kl": step_logs[0]["mean_kl"] if step_logs else 0.0,
            "pg_loss": mean_pg_all,
            "peak_vram_alloc_gib": max((s["max_peak_vram_alloc_gib"] for s in step_logs), default=0.0),
            "peak_vram_reserved_gib": max((s["max_peak_vram_reserved_gib"] for s in step_logs), default=0.0),
            "mean_step_sec": round(sum(s["step_sec"] for s in step_logs) / len(step_logs), 3) if step_logs else 0.0,
            "saved_checkpoints": saved_checkpoints,
            "nan_or_inf_detected": nan_detected,
            "steps": step_logs,
        }
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "steps"}, indent=2), flush=True)

    dist.barrier()
    dist.destroy_process_group()
    gc.collect()
    torch.cuda.empty_cache()
    return 1 if nan_detected else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", type=str, default=None, help="Round base merged BF16 PEAR-27B checkpoint")
    ap.add_argument("--data-jsonl", type=str, default=None, help="ALP-GRPO multimodal turn JSONL")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=None, help="Default: 2 * lora_rank (64 for r=32)")
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--include-projector", action="store_true", help="Also adapt ONLY visual.merger.linear_fc[12]")
    ap.add_argument("--max-seq-len", type=int, default=12288)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="Hard step cap (e.g. 3 for preflight; 0 = full epochs)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--neg-scale", type=float, default=0.25)
    ap.add_argument(
        "--positive-only",
        action="store_true",
        help="ALP-ReST mode: filter out advantage <= 0 rows BEFORE building dataloader/step count",
    )
    ap.add_argument("--kl-delta-clip", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reasoning-effort", type=str, default="low")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--logit-chunk-size", type=int, default=2048)
    ap.add_argument("--no-activation-checkpointing", dest="activation_checkpointing", action="store_false")
    ap.set_defaults(activation_checkpointing=True)
    ap.add_argument("--save-lora-dir", type=str, default=None)
    ap.add_argument("--summary-json", type=str, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not (args.model_path and args.data_jsonl):
        ap.error("--model-path and --data-jsonl are required unless --self-test is set")
    return run_alp_grpo(args)


if __name__ == "__main__":
    raise SystemExit(main())
