#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${Q4:?Model directory}"
: "${Q4_DECISION_WORK:?New private sidecar directory}"
: "${Q4_DECISION_PORT:?Local server port}"
: "${CUDA_VISIBLE_DEVICES:?One device}"
d=$(cd "$(dirname "$0")" && pwd)
source_dir="${DECISION_SRC:-$d/../decision}"
w=$(cd "$Q4_DECISION_WORK" && pwd)
export Q4_DECISION_WORK="$w"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_VLM_CACHE_SIZE_MB=0
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
python - <<'PY'
import json,os,secrets
from pathlib import Path
d=Path(os.environ["Q4_DECISION_WORK"])
assert d.stat().st_uid==os.getuid() and not d.stat().st_mode & 0o077
with (d/'access.yaml').open('x') as f:json.dump({'api-key':secrets.token_hex(32)},f)
PY
if [[ "${TEMPO_ORA:-0}" == 0 ]]; then
    python "$source_dir/stream_event.py"
fi
plug="$w/plugin"
ep="$plug/tempo_capture-0.1.dist-info"
mkdir -p "$ep"
cp "$source_dir/stream_event.py" "$d/capture.py" "$d/accepted_states.py" "$plug/"
if [[ "${TEMPO_SPEC_EVENT:-0}" == 1 ]]; then
    [[ "${TEMPO_MTP:-0}" == 1 && "${TEMPO_ORA:-0}" == 0 && "${Q4_EVENT:-0}" == 0 ]]
    cp "$d/spec_pause.py" "$plug/"
fi
printf 'Metadata-Version: 2.1\nName: tempo-capture\nVersion: 0.1\n' >"$ep/METADATA"
printf '[sglang.srt.plugins]\ntempo_capture = capture:activate\n' >"$ep/entry_points.txt"
export PYTHONPATH="$plug:${PYTHONPATH:-}" SGLANG_PLUGINS=tempo_capture
if [[ "${TEMPO_ORA:-0}" == 1 ]]; then
    exec python -m sglang.launch_server --model-path "$Q4" --served-model-name Ora-BF16 \
    --host 127.0.0.1 --port "$Q4_DECISION_PORT" --tp-size 1 --context-length 8192 \
    --mem-fraction-static 0.68 --attention-backend triton --sampling-backend pytorch \
    --linear-attn-prefill-backend triton --linear-attn-decode-backend triton \
    --mamba-ssm-dtype float32 --config "$w/access.yaml" --mm-preprocess-cache-size-mb 0 \
    --chunked-prefill-size -1 --cuda-graph-max-bs-decode 4 --max-running-requests 4 \
    --return-hidden-states-mode last --disable-prefill-cuda-graph
fi
args=(--enable-streaming-session --cuda-graph-max-bs-decode 4 --max-running-requests 4)
if [[ "${TEMPO_MTP:-0}" == 1 ]]; then
    [[ "${Q4_EVENT:-1}" == 0 ]]
    draft="${TEMPO_NDRAFT:-2}"
    slots=1
    # A streaming session parks its request row between turns. With only
    # one row, admission can stop before the next turn borrows that row.
    if [[ "${TEMPO_SPEC_EVENT:-0}" == 1 ]]; then
        slots=2
    fi
    args=(--cuda-graph-max-bs-decode 1 --max-running-requests "$slots" --speculative-algorithm NEXTN
          --speculative-num-steps "$draft" --speculative-eagle-topk 1 --speculative-num-draft-tokens "$((draft+1))")
    if [[ "${TEMPO_SPEC_EVENT:-0}" == 1 ]]; then
        args+=(--disable-overlap-schedule --enable-streaming-session)
    fi
fi
exec python -m sglang.launch_server --model-path "$Q4" --served-model-name Qwen4-35B-A3B-FP8 \
 --host 127.0.0.1 --port "$Q4_DECISION_PORT" --tp-size 1 --context-length "${TEMPO_CONTEXT:-32768}" \
 --mem-fraction-static "${T_STATIC:-0.85}" --ple-offload-embedding --attention-backend triton \
 --sampling-backend pytorch --linear-attn-prefill-backend triton \
 --linear-attn-decode-backend triton --mamba-ssm-dtype float32 \
 --config "$w/access.yaml" --mm-preprocess-cache-size-mb 0 "${args[@]}" \
 --chunked-prefill-size -1 \
 --return-hidden-states-mode last --disable-prefill-cuda-graph --trust-remote-code
