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
import json
import re
import tempfile
from pathlib import Path

from merge_qwen4_lora import canonicalize_lora_key, compute_lora_scale, merge_lora_symlink
from train_pear27b_fsdp2_lora import build_pear27b_lora_regex

PEAR27B_LM_ONLY_PAIRS = 496
PEAR27B_LM_PLUS_PROJ_PAIRS = 498


def infer_expected_pear27b_pairs(adapter_cfg: dict) -> int:
    """Return exact expected LoRA pair count for PEAR-27B (`496` LM-only frozen projector; `498` with visual.merger)."""
    tm = str(adapter_cfg.get("target_modules", ""))
    if "visual" in tm and "merger" in tm:
        return PEAR27B_LM_PLUS_PROJ_PAIRS
    return PEAR27B_LM_ONLY_PAIRS


def validate_pear27b_lora_keys(
    raw_keys: list[str],
    *,
    expected_pairs: int,
    base_weight_keys: set[str] | None = None,
) -> dict[str, int]:
    """Validate exact raw LoRA key set (and unique base-model targets) BEFORE writing any merged shard or summary.

    Enforces:
      - Zero unrecognized/extra keys (e.g. `993` raw tensors rejected!).
      - Every key matches the expected PEAR-27B target regex (zero projector keys when `expected_pairs == 496`!).
      - Every weight has both `lora_A` and `lora_B` (zero half-pairs!).
      - Exact `len(raw_keys) == expected_pairs * 2` (`992` LM-only / `996` +projector) and `len(pairs) == expected_pairs`.
      - When `base_weight_keys` is provided, every pair resolves uniquely to an existing base weight
        (rejecting missing base targets AND any alias/duplicate resolving to the same base weight!).
    """
    include_proj = expected_pairs == PEAR27B_LM_PLUS_PROJ_PAIRS
    allowed_rx = re.compile(build_pear27b_lora_regex(include_projector=include_proj))

    pairs: dict[str, set[str]] = {}
    for rk in raw_keys:
        parsed = canonicalize_lora_key(rk)
        if parsed is None:
            raise RuntimeError(f"PRE-WRITE ADAPTER VALIDATION FAILED: unrecognized/extra LoRA key {rk!r}!")
        base_w, ab = parsed
        mod_path = base_w[:-7] if base_w.endswith(".weight") else base_w
        if not allowed_rx.fullmatch(mod_path):
            raise RuntimeError(
                f"PRE-WRITE ADAPTER VALIDATION FAILED: key {rk!r} (module {mod_path!r}) is NOT allowed "
                f"for expected_pairs={expected_pairs} (include_projector={include_proj})!"
            )
        if ab in pairs.setdefault(base_w, set()):
            raise RuntimeError(f"PRE-WRITE ADAPTER VALIDATION FAILED: duplicate {ab} for {base_w!r}!")
        pairs[base_w].add(ab)

    incomplete = [k for k, s in pairs.items() if s != {"lora_A", "lora_B"}]
    if incomplete:
        raise RuntimeError(f"PRE-WRITE ADAPTER VALIDATION FAILED: incomplete LoRA A/B pairs: {incomplete[:5]}")

    if len(raw_keys) != expected_pairs * 2 or len(pairs) != expected_pairs:
        raise RuntimeError(
            f"PRE-WRITE ADAPTER VALIDATION FAILED: raw_tensors={len(raw_keys)} (expected {expected_pairs * 2}), "
            f"pairs={len(pairs)} (expected {expected_pairs})!"
        )

    unique_resolved_base: set[str] = set()
    if base_weight_keys is not None:
        for base_w in sorted(pairs.keys()):
            resolved: str | None = None
            if base_w in base_weight_keys:
                resolved = base_w
            else:
                alt = base_w[6:] if base_w.startswith("model.") else f"model.{base_w}"
                if alt in base_weight_keys:
                    resolved = alt
            if resolved is None:
                raise RuntimeError(
                    f"PRE-WRITE BASE-TARGET VALIDATION FAILED: LoRA pair {base_w!r} not found in base checkpoint index!"
                )
            if resolved in unique_resolved_base:
                raise RuntimeError(
                    f"PRE-WRITE BASE-TARGET VALIDATION FAILED: duplicate/alias LoRA pair resolving to same base weight {resolved!r}!"
                )
            unique_resolved_base.add(resolved)
        if len(unique_resolved_base) != expected_pairs:
            raise RuntimeError(
                f"PRE-WRITE BASE-TARGET VALIDATION FAILED: unique_resolved_base={len(unique_resolved_base)} != expected {expected_pairs}!"
            )

    return {
        "raw_tensors": len(raw_keys),
        "pairs": len(pairs),
        "unique_resolved_base_targets": len(unique_resolved_base) if base_weight_keys is not None else len(pairs),
    }


def validate_pear27b_lora_dir_prewrite(
    lora_dir: Path,
    adapter_cfg: dict,
    *,
    base_model: Path,
    expected_pairs: int,
) -> dict[str, int]:
    """Validate exact LoRA key set against base `model.safetensors.index.json` BEFORE touching any output shard."""
    from safetensors import safe_open

    adapter_p = Path(lora_dir) / "adapter_model.safetensors"
    if not adapter_p.is_file():
        raise FileNotFoundError(f"Missing LoRA adapter file: {adapter_p}")
    with safe_open(str(adapter_p), framework="pt", device="cpu") as f:
        raw_keys = list(f.keys())

    idx_p = Path(base_model) / "model.safetensors.index.json"
    if idx_p.is_file():
        base_weight_keys = set(json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"].keys())
    else:
        single_p = Path(base_model) / "model.safetensors"
        with safe_open(str(single_p), framework="pt", device="cpu") as bf:
            base_weight_keys = set(bf.keys())

    return validate_pear27b_lora_keys(raw_keys, expected_pairs=expected_pairs, base_weight_keys=base_weight_keys)


def _run_self_test() -> int:
    # Verify PEAR-27B LM + visual.merger projector key canonicalization (zero unmatched!)
    lm_k = "base_model.model.model.language_model.layers.63._checkpoint_wrapped_module.linear_attn.in_proj_qkv.lora_A.default.weight"
    proj_k = "base_model.model.model.visual.merger.linear_fc1.lora_B.default.weight"
    assert canonicalize_lora_key(lm_k) == ("model.language_model.layers.63.linear_attn.in_proj_qkv.weight", "lora_A")
    assert canonicalize_lora_key(proj_k) == ("model.visual.merger.linear_fc1.weight", "lora_B")
    assert compute_lora_scale({"r": 32, "lora_alpha": 64}) == 2.0
    assert infer_expected_pear27b_pairs({"target_modules": r".*\.language_model\.layers\.\d+\..*$"}) == 496
    assert infer_expected_pear27b_pairs({"target_modules": r".*(\.language_model\.layers\.\d+.*|\.visual\.merger\.linear_fc[12])$"}) == 498

    # Build a synthetic exact 496-pair (992-tensor) LM-only key set and test pre-write rejection of 993 & projector swap!
    valid_lm_992: list[str] = []
    for li in range(64):
        leaves = (
            ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
            if (li % 4 == 3)
            else ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
        )
        for leaf in leaves:
            valid_lm_992.append(f"base_model.model.model.language_model.layers.{li}.{leaf}.lora_A.default.weight")
            valid_lm_992.append(f"base_model.model.model.language_model.layers.{li}.{leaf}.lora_B.default.weight")
    assert len(valid_lm_992) == 992
    base_keys_496 = {canonicalize_lora_key(k)[0] for k in valid_lm_992}
    assert len(base_keys_496) == 496
    assert validate_pear27b_lora_keys(valid_lm_992, expected_pairs=496, base_weight_keys=base_keys_496) == {
        "raw_tensors": 992,
        "pairs": 496,
        "unique_resolved_base_targets": 496,
    }

    # Alias/duplicate resolving to the SAME base weight (`model.language_model...` vs `language_model...`) MUST fail pre-write!
    alias_keys = list(valid_lm_992[:-2]) + [
        "base_model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.default.weight",
        "base_model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.default.weight",
    ]
    try:
        validate_pear27b_lora_keys(alias_keys, expected_pairs=496, base_weight_keys=base_keys_496)
        raise AssertionError("Alias resolving to duplicate base weight should have failed pre-write validation!")
    except RuntimeError as exc:
        assert "duplicate/alias" in str(exc) or "PRE-WRITE" in str(exc)

    # Missing target from base index MUST fail pre-write!
    try:
        validate_pear27b_lora_keys(valid_lm_992, expected_pairs=496, base_weight_keys=set(list(base_keys_496)[:-1]))
        raise AssertionError("Missing base weight target should have failed pre-write validation!")
    except RuntimeError as exc:
        assert "not found in base checkpoint index" in str(exc)

    # 993 raw tensors (1 stray extra key) MUST be rejected pre-write!
    try:
        validate_pear27b_lora_keys(valid_lm_992 + ["stray.extra.tensor"], expected_pairs=496)
        raise AssertionError("993 raw tensors with extra key should have failed pre-write validation!")
    except RuntimeError as exc:
        assert "PRE-WRITE" in str(exc)

    # Replacing one LM pair with a projector pair at 992/496 MUST be rejected pre-write!
    swapped_proj = valid_lm_992[:-2] + [
        "base_model.model.model.visual.merger.linear_fc1.lora_A.default.weight",
        "base_model.model.model.visual.merger.linear_fc1.lora_B.default.weight",
    ]
    try:
        validate_pear27b_lora_keys(swapped_proj, expected_pairs=496)
        raise AssertionError("Projector pair swapped into LM-only 496 adapter should have failed pre-write validation!")
    except RuntimeError as exc:
        assert "NOT allowed" in str(exc)

    # Exact 996/498 (+2 visual.merger pairs) MUST pass when expected_pairs=498!
    valid_proj_996 = valid_lm_992 + [
        "base_model.model.model.visual.merger.linear_fc1.lora_A.default.weight",
        "base_model.model.model.visual.merger.linear_fc1.lora_B.default.weight",
        "base_model.model.model.visual.merger.linear_fc2.lora_A.default.weight",
        "base_model.model.model.visual.merger.linear_fc2.lora_B.default.weight",
    ]
    base_keys_498 = {canonicalize_lora_key(k)[0] for k in valid_proj_996}
    assert validate_pear27b_lora_keys(valid_proj_996, expected_pairs=498, base_weight_keys=base_keys_498) == {
        "raw_tensors": 996,
        "pairs": 498,
        "unique_resolved_base_targets": 498,
    }

    print(
        "MERGE_PEAR27B_LORA_SELF_TEST_OK: PEAR-27B pre-write exact key-set validator (992/496 LM-only & 996/498 +proj, "
        "rejecting 993 extra keys and projector-swap), checkpoint-wrapper stripping, and FP32->BF16 scale verified."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=Path, default=None, help="Path to BF16 Qwen3.8-27B-PEAR base checkpoint")
    ap.add_argument("--lora-dir", type=Path, default=None, help="Path to PEFT LoRA adapter dir (e.g. epoch_3)")
    ap.add_argument("--output-dir", type=Path, default=None, help="Destination merged BF16 checkpoint dir")
    ap.add_argument("--expected-pairs", type=int, default=None, help="Override expected merged LoRA pairs (default: auto 496 LM-only / 498 +proj)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not (args.base_model and args.lora_dir and args.output_dir):
        ap.error("--base-model, --lora-dir, and --output-dir are required unless --self-test is set")

    cfg_p = Path(args.lora_dir) / "adapter_config.json"
    adapter_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    exp_pairs = args.expected_pairs if args.expected_pairs is not None else infer_expected_pear27b_pairs(adapter_cfg)

    # Validate exact raw key set & unique base targets BEFORE writing any merged shard or summary!
    validate_pear27b_lora_dir_prewrite(args.lora_dir, adapter_cfg, base_model=args.base_model, expected_pairs=exp_pairs)

    summary = merge_lora_symlink(
        args.base_model,
        args.lora_dir,
        args.output_dir,
        overwrite=args.overwrite,
        summary_json=args.summary_json,
    )
    merged_n = int(summary["merged_tensors"])
    if merged_n != exp_pairs:
        raise RuntimeError(
            f"PEAR-27B LoRA PAIR COUNT MISMATCH: merged {merged_n} pairs != expected {exp_pairs}!"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
