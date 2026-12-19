#!/usr/bin/env bash
# Isolated language observer for fixed inputs. Use an allocated GPU and a private loopback endpoint.
set -euo pipefail
umask 077
: "${Q4:?Set Q4 to the local Qwen4-35B-A3B-FP8 directory}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one allocated GPU}"
: "${SGLANG_API_KEY:?Set SGLANG_API_KEY to a random hex token and share it only with local clients}"
[[ "$SGLANG_API_KEY" =~ ^[0-9a-fA-F]{32,128}$ ]] || exit 2
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
printf 'api-key: "%s"\n' "$SGLANG_API_KEY" >"$tmp/private.yaml"
unset SGLANG_API_KEY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
export SGLANG_VLM_CACHE_SIZE_MB=0
unset SGLANG_EXTERNAL_MODEL_PACKAGE
python -m sglang.launch_server \
  --model-path "$Q4" --served-model-name Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 19385 --tp-size 1 --context-length 32768 \
  --mem-fraction-static 0.85 --ple-offload-embedding --attention-backend triton \
  --sampling-backend pytorch --linear-attn-prefill-backend triton \
  --linear-attn-decode-backend triton --mamba-ssm-dtype float32 \
  --config "$tmp/private.yaml" --mm-preprocess-cache-size-mb 0 --disable-radix-cache \
  --chunked-prefill-size -1 --disable-decode-cuda-graph --disable-prefill-cuda-graph --trust-remote-code
