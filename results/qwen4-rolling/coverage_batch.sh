#!/usr/bin/env bash
# Use a fresh private directory. This service only answers locally authenticated requests.
set -euo pipefail
umask 077
: "${Q4:?path to local model}"
: "${CUDA_VISIBLE_DEVICES:?one allocated GPU}"
: "${Q4_BATCH_AUDIT:?private trace directory}"
: "${SGLANG_API_KEY:?hex credential}"
[[ "$SGLANG_API_KEY" =~ ^[0-9a-fA-F]{32,128}$ ]] || exit 2
[[ -d "$Q4_BATCH_AUDIT" && ! -e "$Q4_BATCH_AUDIT/active" ]]
d=$(cd "$(dirname "$0")" && pwd)
pkg=$(mktemp -d)
trap 'rm -r -- "$pkg"' EXIT
mkdir "$pkg/q4_batch"
touch "$pkg/q4_batch/__init__.py"
sed '/^EntryClass/d' "$d/headless.py" > "$pkg/q4_batch/base.py"
cp "$d/coverage_batch_model.py" "$pkg/q4_batch/record.py"
cp "$d/coverage_layer_model.py" "$pkg/q4_batch/trace.py"
printf 'api-key: "%s"\n' "$SGLANG_API_KEY" >"$pkg/private.yaml"
unset SGLANG_API_KEY
export SGLANG_EXTERNAL_MODEL_PACKAGE=q4_batch SGLANG_VLM_CACHE_SIZE_MB=0
export PYTHONPATH="$pkg${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
unset Q4_HEADLESS_GRAPH_TEST Q4_COMPACT_TRANSPORT
python -m sglang.launch_server \
  --model-path "$Q4" --served-model-name Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 19384 --tp-size 1 --context-length 32768 \
  --mem-fraction-static 0.85 --ple-offload-embedding --attention-backend triton \
  --sampling-backend pytorch --linear-attn-prefill-backend triton \
  --linear-attn-decode-backend triton --mamba-ssm-dtype float32 \
  --config "$pkg/private.yaml" --is-embedding --mm-preprocess-cache-size-mb 0 \
  --disable-radix-cache --chunked-prefill-size -1 --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph --trust-remote-code
