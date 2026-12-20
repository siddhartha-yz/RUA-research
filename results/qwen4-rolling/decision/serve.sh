#!/usr/bin/env bash
# Dedicated local-only SGLang. Use an idle GPU and a private existing directory.
set -euo pipefail
umask 077
: "${Q4:?Provide local Qwen4 weights}"
: "${CUDA_VISIBLE_DEVICES:?One unused device}"
: "${Q4_DECISION_WORK:?Provide an isolated private directory}"
: "${Q4_DECISION_PORT:?Select an unused loopback port}"
d=$(cd "$(dirname "$0")" && pwd)
w="$Q4_DECISION_WORK"
test -d "$w"
[[ "$Q4_DECISION_PORT" =~ ^[1-9][0-9]{3,4}$ ]]
mkdir -p "$w/q4_decision"
touch "$w/q4_decision/__init__.py"
cp "$d/serve_model.py" "$w/q4_decision/decision.py"
python - <<'PY'
import json,os,secrets
from pathlib import Path
p=Path(os.environ["Q4_DECISION_WORK"]) / "access.yaml"
p.write_text(json.dumps({"api-key":secrets.token_hex(32)}))
PY
export SGLANG_EXTERNAL_MODEL_PACKAGE=q4_decision
export PYTHONPATH="$w:${PYTHONPATH:-}"
export SGLANG_VLM_CACHE_SIZE_MB=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
graph=(--disable-decode-cuda-graph)
if [[ ${Q4_FAST_DECODE:-0} == 1 ]]; then
  # The native reasoning benchmark does not need any hidden-state hooks.
  unset SGLANG_EXTERNAL_MODEL_PACKAGE
  graph=(--cuda-graph-max-bs-decode 4 --max-running-requests 4)
fi
exec python -m sglang.launch_server --model-path "$Q4" --served-model-name Qwen4-35B-A3B-FP8 \
 --host 127.0.0.1 --port "$Q4_DECISION_PORT" --tp-size 1 --context-length 32768 \
 --mem-fraction-static 0.85 --ple-offload-embedding --attention-backend triton \
 --sampling-backend pytorch --linear-attn-prefill-backend triton \
 --linear-attn-decode-backend triton --mamba-ssm-dtype float32 \
 --config "$w/access.yaml" --mm-preprocess-cache-size-mb 0 --disable-radix-cache \
 --chunked-prefill-size -1 "${graph[@]}" --disable-prefill-cuda-graph --trust-remote-code
