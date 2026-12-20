#!/usr/bin/env bash
# Isolated local TP=1 inference, one client. No model files or installed packages are edited.
set -euo pipefail
umask 077
: "${Q4:?Set the Qwen4-35B-A3B-FP8 model directory}"
: "${Q4_DECISION_WORK:?Use a fresh private directory for this server}"
: "${Q4_DECISION_PORT:?Choose an unused loopback port}"
: "${CUDA_VISIBLE_DEVICES:?Use one available GPU}"
d=$(cd "$(dirname "$0")" && pwd)
w=$(cd "$Q4_DECISION_WORK" && pwd)
export Q4_DECISION_WORK="$w"
[[ "$Q4_DECISION_PORT" =~ ^[1-9][0-9]{3,4}$ ]]
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
python - <<'PY'
import json,os,secrets
from pathlib import Path
d=Path(os.environ['Q4_DECISION_WORK'])
assert d.stat().st_uid==os.getuid() and not d.stat().st_mode & 0o077
with (d/'access.yaml').open('x') as f:json.dump({'api-key':secrets.token_hex(32)},f)
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_VLM_CACHE_SIZE_MB=0
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
if [[ ${Q4_EVENT:-0} == 1 ]];then
  python "$d/stream_event.py"
  plug="$w/plugin"
  ep="$plug/stream_event-0.1.dist-info"
  mkdir -p "$ep"
  cp "$d/stream_event.py" "$plug/"
  printf 'Metadata-Version: 2.1\nName: stream-event\nVersion: 0.1\n' >"$ep/METADATA"
  printf '[sglang.srt.plugins]\nstream_event = stream_event:activate\n' >"$ep/entry_points.txt"
  export PYTHONPATH="$plug:${PYTHONPATH:-}" SGLANG_PLUGINS=stream_event
fi
exec python -m sglang.launch_server --model-path "$Q4" --served-model-name Qwen4-35B-A3B-FP8 \
 --host 127.0.0.1 --port "$Q4_DECISION_PORT" --tp-size 1 --context-length 32768 \
 --mem-fraction-static 0.85 --ple-offload-embedding --attention-backend triton \
 --sampling-backend pytorch --linear-attn-prefill-backend triton \
 --linear-attn-decode-backend triton --mamba-ssm-dtype float32 \
 --config "$w/access.yaml" --mm-preprocess-cache-size-mb 0 --enable-streaming-session \
 --chunked-prefill-size -1 --cuda-graph-max-bs-decode 4 --max-running-requests 4 \
 --disable-prefill-cuda-graph --trust-remote-code
