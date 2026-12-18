#!/usr/bin/env bash
# Version-specific SGLang external model. Use an allocated GPU and a private loopback endpoint.
set -euo pipefail
umask 077
: "${Q4:?Set Q4 to the local Qwen4-35B-A3B-FP8 directory}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one allocated GPU}"
: "${SGLANG_API_KEY:?Set SGLANG_API_KEY to a random hex token and share it only with local clients}"
[[ "$SGLANG_API_KEY" =~ ^[0-9a-fA-F]{32,128}$ ]] || exit 2
dir=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
mkdir "$tmp/headless_q4"
touch "$tmp/headless_q4/__init__.py"
cp "$dir/headless.py" "$dir/graph_experiment.py" "$dir/compact_server.py" "$tmp/headless_q4/"
printf 'api-key: "%s"\n' "$SGLANG_API_KEY" >"$tmp/private.yaml"
unset SGLANG_API_KEY
export SGLANG_EXTERNAL_MODEL_PACKAGE=headless_q4
export PYTHONPATH="$tmp${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
case ${1:-eager} in
 eager) extra=(--disable-prefill-cuda-graph) ;;
 breakable) extra=(--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 64 96 112 120 128 136 144 152 160 192 224 256 384 512) ;;
 *) echo "Expected eager or breakable" >&2; exit 2 ;;
esac
cache_opts=()
if [[ ${Q4_NO_IMAGE_CACHE:-0} == 1 ]]; then
  export SGLANG_VLM_CACHE_SIZE_MB=0
  cache_opts=(--mm-preprocess-cache-size-mb 0)
fi
entry=sglang.launch_server
if [[ ${Q4_COMPACT_TRANSPORT:-0} == 1 ]]; then
  entry=compact_server
  cp "$dir/compact_server.py" "$tmp/"
  cp "$dir/temporal.py" "$tmp/"
fi
python -m "$entry" \
  --model-path "$Q4" --served-model-name Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 19384 --tp-size 1 --context-length 32768 \
  --mem-fraction-static 0.85 --ple-offload-embedding --attention-backend triton \
  --sampling-backend pytorch --linear-attn-prefill-backend triton \
  --linear-attn-decode-backend triton --mamba-ssm-dtype float32 \
  --config "$tmp/private.yaml" --is-embedding "${cache_opts[@]}" --disable-radix-cache \
  --chunked-prefill-size -1 --disable-decode-cuda-graph "${extra[@]}" --trust-remote-code
