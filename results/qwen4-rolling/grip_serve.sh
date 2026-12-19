#!/usr/bin/env bash
# Private, instrumented TP=1 instance for a single local diagnostic client.
set -euo pipefail
umask 077
: "${Q4:?Qwen4-35B-A3B-FP8 model directory}"
: "${Q4_JOINT_CAPTURE:?path of existing private capture directory}"
: "${CUDA_VISIBLE_DEVICES:?one allocated GPU}"
: "${SGLANG_API_KEY:?private random key}"
[[ "$SGLANG_API_KEY" =~ ^[0-9a-fA-F]{32,128}$ ]] || exit 2
d=$(cd "$(dirname "$0")" && pwd)
pkg=$(mktemp -d)
trap 'rm -r -- "$pkg"' EXIT
mkdir "$pkg/q4_joint"
touch "$pkg/q4_joint/__init__.py"
cp "$d/grip_joint.py" "$pkg/q4_joint/joint.py"
port="${GRIP_PORT:-19385}"
case "$port" in
  19385|19387|19389) ;;
  *) exit 2 ;;
esac
# Reuse only the feature extractor, without registering the headless model.
sed '/^class Qwen4ExpForConditionalGeneration/,$d' "$d/headless.py" > "$pkg/q4_joint/features.py"
printf 'api-key: "%s"\n' "$SGLANG_API_KEY" >"$pkg/private.yaml"
unset SGLANG_API_KEY
export SGLANG_EXTERNAL_MODEL_PACKAGE=q4_joint
export PYTHONPATH="$pkg${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
export SGLANG_VLM_CACHE_SIZE_MB=0
python -m sglang.launch_server \
  --model-path "$Q4" --served-model-name Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port "$port" --tp-size 1 --context-length 32768 \
  --mem-fraction-static 0.85 --ple-offload-embedding --attention-backend triton \
  --sampling-backend pytorch --linear-attn-prefill-backend triton \
  --linear-attn-decode-backend triton --mamba-ssm-dtype float32 \
  --config "$pkg/private.yaml" --mm-preprocess-cache-size-mb 0 --disable-radix-cache \
  --chunked-prefill-size -1 --disable-decode-cuda-graph --disable-prefill-cuda-graph --trust-remote-code
