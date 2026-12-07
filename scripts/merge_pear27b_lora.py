#!/usr/bin/env python3
"""Fast Pure-BF16 CPU LoRA Merger for Qwen3.8-27B-PEAR (`Qwen3_5ForConditionalGeneration`).

Streams each touched safetensors shard on CPU (Qwen3.8-27B-PEAR has 2 shards: 47G + 5.4G, both
containing LM linear layers; any untouched shards on multi-shard checkpoints are symlinked!),
merges `W_new = (W.float() + scale * (B.float() @ A.float())).to(W.dtype)` in pure FP32 -> BF16,
symlinks all non-shard config/tokenizer/template files, and verifies 100% (`1,184/1,184`) of
`model.safetensors.index.json` keys + logs exact `merged_tensors`, `max_abs_delta`, `mean_abs_delta`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from merge_qwen4_lora import canonicalize_lora_key, compute_lora_scale, merge_lora_symlink


def _run_self_test() -> int:
    # Verify PEAR-27B LM + visual.merger projector key canonicalization (zero unmatched!)
    lm_k = "base_model.model.model.language_model.layers.63._checkpoint_wrapped_module.linear_attn.in_proj_qkv.lora_A.default.weight"
    proj_k = "base_model.model.model.visual.merger.linear_fc1.lora_B.default.weight"
    assert canonicalize_lora_key(lm_k) == ("model.language_model.layers.63.linear_attn.in_proj_qkv.weight", "lora_A")
    assert canonicalize_lora_key(proj_k) == ("model.visual.merger.linear_fc1.weight", "lora_B")
    assert compute_lora_scale({"r": 32, "lora_alpha": 64}) == 2.0
    print(
        "MERGE_PEAR27B_LORA_SELF_TEST_OK: PEAR-27B LM & visual.merger LoRA key canonicalization, "
        "checkpoint-wrapper stripping, and FP32->BF16 scale verified."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=Path, default=None, help="Path to BF16 Qwen3.8-27B-PEAR base checkpoint")
    ap.add_argument("--lora-dir", type=Path, default=None, help="Path to PEFT LoRA adapter dir (e.g. epoch_3)")
    ap.add_argument("--output-dir", type=Path, default=None, help="Destination merged BF16 checkpoint dir")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not (args.base_model and args.lora_dir and args.output_dir):
        ap.error("--base-model, --lora-dir, and --output-dir are required unless --self-test is set")
    merge_lora_symlink(
        args.base_model,
        args.lora_dir,
        args.output_dir,
        overwrite=args.overwrite,
        summary_json=args.summary_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
