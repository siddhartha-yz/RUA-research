#!/usr/bin/env bash
# Priority 1 Resume Launcher (STRICT 4-GPU CAP = 2x TP=2): `seal -> run (2 shards) -> score-blind -> analyze`
#
# Picks up the already-collected `roots/` from `collect` cleanly under the hard 4-GPU policy
# (leaving at least 4/8 GPUs on `compute-node` free for labmates at all times!):
#   1. Runs `seal --allow-shortfall` (handles both exact 120 roots and shortfall/odd-suite 3-cycle derangement).
#   2. Enforces MAX_GPUS=4 hard cap + dynamic `nvidia-smi` idle-GPU check (`< 1024 MiB` on all 4 target GPUs).
#   3. Launches ONLY 2x TP=2 SGLang servers (default `(0,1):18200` and `(2,3):18210`) with `setsid` +
#      `trap cleanup EXIT INT TERM` killing ONLY owned PGIDs + fail-fast PID liveness checks.
#   4. Runs 2 parallel `run` workers (`--run-shard-idx 0/1 --run-num-shards 2`, balanced 50/50 across suites/phases,
#      keeping all 3 arms A/B/C of each root on the SAME replica and hard-verifying `G` prefix ID-for-ID parity!).
#   5. Immediately stops both SGLang servers to free all 4 GPUs, then runs CPU-only `score-blind -> analyze`.
set -euo pipefail

RUN_ID="v1_main"
CONFIG_PATH=""
EVAL_GPU_PAIRS="${EVAL_GPU_PAIRS:-0,1 2,3}"
PORT_BASE="${PORT_BASE:-18200}"
FORCE_RESEAL="${FORCE_RESEAL:-0}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-id)
      RUN_ID="$2"
      shift 2
      ;;
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --gpu-pairs)
      EVAL_GPU_PAIRS="$2"
      shift 2
      ;;
    --force-reseal)
      FORCE_RESEAL=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

BASE_DIR="${BASE_DIR:-${HOME}/data/neso-verify}"
PHASE12_DIR="${PHASE12_DIR:-${BASE_DIR}/phase12}"
P18_DIR="${P18_DIR:-${BASE_DIR}/phase18_causal_fork}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPTS_DIR}/.." && pwd)}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/configs/recheck_fork_v1.toml}"

SERVE_PY="${SERVE_PY:-${BASE_DIR}/envs/neso312/bin/python}"
LIBERO_PY="${LIBERO_PY:-${BASE_DIR}/bin/libero-python}"
MODEL_PATH="${MODEL_PATH:-${PHASE12_DIR}/models/Qwen3.8-27B-PEAR}"

MAX_GPUS=4
MAX_IDLE_MEM_MIB="${MAX_IDLE_MEM_MIB:-1024}"
ALLOW_GPU45="${ALLOW_GPU45:-0}"
SGLANG_MEM_FRAC="${SGLANG_MEM_FRAC:-0.82}"
SGLANG_CTX_LEN="${SGLANG_CTX_LEN:-65536}"

RUN_DIR="${REPO_ROOT}/results/recheck_fork_v1/${RUN_ID}"
LOG_DIR="${LOG_DIR:-${P18_DIR}/logs/${RUN_ID}_resume_4gpu_$(date +%Y%m%d_%H%M%S)}"

unset PYTORCH_CUDA_ALLOC_CONF http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_HOME="${CUDA_HOME:-${BASE_DIR}/cuda-home}"
export PATH="${CUDA_HOME}/bin:${BASE_DIR}/envs/neso312/bin:${PATH}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export LIBERO_PY_EXECUTABLE="$LIBERO_PY"

SITE_DIR=$("$SERVE_PY" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)
CU_LD=""
if [[ -n "$SITE_DIR" && -d "$SITE_DIR/nvidia/cu13/lib" ]]; then
  CU_LD="$SITE_DIR/nvidia/cu13/lib"
fi

# ---------------------------------------------------------------------------
# Hard 4-GPU Cap Guard + Dynamic Idle-GPU Check + Owned-PGID Cleanup
# ---------------------------------------------------------------------------

guard_gpu_policy() {
  local pairs_str="$1"
  read -r -a pair_arr <<< "$pairs_str"
  if (( ${#pair_arr[@]} != 2 )); then
    echo "FATAL: Priority 1 4-GPU resume requires exactly 2 TP=2 pairs (got ${#pair_arr[@]}: '${pairs_str}')." >&2
    exit 1
  fi
  local csv="${pairs_str// /,}"
  IFS=',' read -r -a gpu_arr <<< "$csv"
  declare -A uniq_gpus=()
  for g in "${gpu_arr[@]}"; do
    [[ -z "$g" ]] && continue
    if [[ "$ALLOW_GPU45" != "1" && ( "$g" == "4" || "$g" == "5" ) ]]; then
      echo "FATAL: GPU ${g} is blocked by default (set ALLOW_GPU45=1 only if idle & <=4 GPUs total). Got: '${pairs_str}'." >&2
      exit 1
    fi
    uniq_gpus["$g"]=1
  done
  if (( ${#uniq_gpus[@]} > MAX_GPUS )); then
    echo "FATAL: Hard 4-GPU cap violated! Requested ${#uniq_gpus[@]} GPUs > MAX_GPUS=${MAX_GPUS} ('${pairs_str}')." >&2
    exit 1
  fi
}

guard_gpu_policy "$EVAL_GPU_PAIRS"

SERVER_PGIDS=()
stop_owned_servers() {
  if (( ${#SERVER_PGIDS[@]} == 0 )); then
    return 0
  fi
  echo "[p1-4gpu] Stopping ${#SERVER_PGIDS[@]} owned SGLang server PGID(s): ${SERVER_PGIDS[*]}" >&2
  for pgid in "${SERVER_PGIDS[@]}"; do
    kill -TERM -- "-${pgid}" 2>/dev/null || true
  done
  sleep 3
  for pgid in "${SERVER_PGIDS[@]}"; do
    kill -KILL -- "-${pgid}" 2>/dev/null || true
  done
  SERVER_PGIDS=()
  sleep 2
}

cleanup() {
  local rc=$?
  stop_owned_servers
  exit "$rc"
}
trap cleanup EXIT INT TERM

check_gpus_idle() {
  local gpus_csv="${EVAL_GPU_PAIRS// /,}"
  if (( DRY_RUN == 1 )); then
    echo "[dry-run] nvidia-smi idle check skipped for 4 GPUs: ${gpus_csv} (threshold < ${MAX_IDLE_MEM_MIB} MiB)"
    return 0
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "FATAL: nvidia-smi not found!" >&2
    exit 1
  fi
  local smi_out
  smi_out="$(nvidia-smi --id="$gpus_csv" --query-gpu=index,memory.used --format=csv,noheader,nounits)"
  if [[ -z "$smi_out" ]]; then
    echo "FATAL: nvidia-smi returned empty output for GPUs: ${gpus_csv}" >&2
    exit 1
  fi
  local idx mem checked=0
  while IFS=',' read -r idx mem; do
    idx="${idx// /}"
    mem="${mem// /}"
    [[ -z "$idx" ]] && continue
    checked=$((checked + 1))
    if (( mem > MAX_IDLE_MEM_MIB )); then
      echo "FATAL: Target GPU ${idx} is NOT idle (${mem} MiB > ${MAX_IDLE_MEM_MIB} MiB). Aborting!" >&2
      exit 1
    fi
  done <<< "$smi_out"
  if (( checked == 0 || checked > MAX_GPUS )); then
    echo "FATAL: Unexpected GPU count from nvidia-smi (${checked}, max=${MAX_GPUS})!" >&2
    exit 1
  fi
  echo "[p1-4gpu] Verified ${checked} target GPUs (${gpus_csv}) are idle (< ${MAX_IDLE_MEM_MIB} MiB)."
}

wait_http_ok() {
  local url="$1"
  local label="$2"
  local pid="$3"
  local max_wait="${4:-420}"
  local waited=0
  while (( waited < max_wait )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "FATAL: ${label} (PID ${pid}) exited prematurely before becoming healthy!" >&2
      return 1
    fi
    if curl -fsS --noproxy "*" "$url" >/dev/null 2>&1; then
      echo "[ready] ${label} (${url}) after ${waited}s"
      return 0
    fi
    sleep 3
    waited=$((waited + 3))
  done
  echo "FATAL: Timed out waiting for ${label} (${url}) after ${max_wait}s" >&2
  return 1
}

# ---------------------------------------------------------------------------
# Stage 1: CPU-only `seal --allow-shortfall`
# ---------------------------------------------------------------------------

SEAL_CMD=(
  "$SERVE_PY" "${SCRIPTS_DIR}/run_recheck_fork_experiment.py"
  --config "$CONFIG_PATH"
  --run-id "$RUN_ID"
  --simulator-python "$LIBERO_PY"
  --worker-script "${SCRIPTS_DIR}/pear_libero_worker.py"
  seal --allow-shortfall
)

if (( DRY_RUN == 1 )); then
  printf '[dry-run] SEAL CMD:'
  printf ' %q' "${SEAL_CMD[@]}"
  printf '\n'
else
  mkdir -p "$LOG_DIR"
  if [[ "$FORCE_RESEAL" == "1" || ! -f "${RUN_DIR}/arm_key.private.json" || ! -f "${RUN_DIR}/sealed_manifest.json" ]]; then
    echo "=== [p1-4gpu] Running seal --allow-shortfall for run_id=${RUN_ID} ==="
    "${SEAL_CMD[@]}" 2>&1 | tee "${LOG_DIR}/seal.log"
  else
    echo "[p1-4gpu] Reusing existing sealed_manifest.json + arm_key.private.json in ${RUN_DIR}"
  fi
fi

# ---------------------------------------------------------------------------
# Stage 2: Launch 2x TP=2 SGLang Servers (STRICTLY 4 GPUs MAX)
# ---------------------------------------------------------------------------

check_gpus_idle
read -r -a PAIR_ARR <<< "$EVAL_GPU_PAIRS"
PORT0="$PORT_BASE"
PORT1="$((PORT_BASE + 10))"
URL0="http://127.0.0.1:${PORT0}"
URL1="http://127.0.0.1:${PORT1}"

if (( DRY_RUN == 1 )); then
  echo "[dry-run] setsid SGLang TP=2 pair=${PAIR_ARR[0]} port=${PORT0} model=${MODEL_PATH} (--reasoning-parser qwen3 --enable-custom-logit-processor --disable-overlap-schedule --sampling-backend pytorch)"
  echo "[dry-run] setsid SGLang TP=2 pair=${PAIR_ARR[1]} port=${PORT1} model=${MODEL_PATH} (--reasoning-parser qwen3 --enable-custom-logit-processor --disable-overlap-schedule --sampling-backend pytorch)"
else
  for i in 0 1; do
    pair="${PAIR_ARR[$i]}"
    port=$((PORT_BASE + 10 * i))
    setsid env \
      CUDA_VISIBLE_DEVICES="$pair" \
      PYTHONPATH="${SCRIPTS_DIR}${PYTHONPATH:+:$PYTHONPATH}" \
      LD_LIBRARY_PATH="${CU_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$SERVE_PY" -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --served-model-name Qwen3.8-27B-PEAR \
        --tp 2 \
        --host 127.0.0.1 --port "$port" \
        --context-length "$SGLANG_CTX_LEN" \
        --mem-fraction-static "$SGLANG_MEM_FRAC" \
        --attention-backend triton \
        --sampling-backend pytorch \
        --reasoning-parser qwen3 \
        --enable-custom-logit-processor \
        --disable-overlap-schedule \
        --trust-remote-code \
        > "${LOG_DIR}/sglang_p1_rep${i}_${pair//,/_}.log" 2>&1 < /dev/null &
    SERVER_PGIDS+=($!)
  done
  wait_http_ok "${URL0}/health" "P1 TP2 rep0 (${PAIR_ARR[0]})" "${SERVER_PGIDS[0]}" 420
  wait_http_ok "${URL1}/health" "P1 TP2 rep1 (${PAIR_ARR[1]})" "${SERVER_PGIDS[1]}" 420
fi

# ---------------------------------------------------------------------------
# Stage 3: 2 Parallel Balanced `run` Workers (50/50 split, 1 active req/replica)
# ---------------------------------------------------------------------------

RUN0_CMD=(
  "$SERVE_PY" "${SCRIPTS_DIR}/run_recheck_fork_experiment.py"
  --config "$CONFIG_PATH"
  --run-id "$RUN_ID"
  --simulator-python "$LIBERO_PY"
  --worker-script "${SCRIPTS_DIR}/pear_libero_worker.py"
  run --run-shard-idx 0 --run-num-shards 2 --base-url "$URL0"
)
RUN1_CMD=(
  "$SERVE_PY" "${SCRIPTS_DIR}/run_recheck_fork_experiment.py"
  --config "$CONFIG_PATH"
  --run-id "$RUN_ID"
  --simulator-python "$LIBERO_PY"
  --worker-script "${SCRIPTS_DIR}/pear_libero_worker.py"
  run --run-shard-idx 1 --run-num-shards 2 --base-url "$URL1"
)

if (( DRY_RUN == 1 )); then
  printf '[dry-run] RUN0 CMD:'; printf ' %q' "${RUN0_CMD[@]}"; printf '\n'
  printf '[dry-run] RUN1 CMD:'; printf ' %q' "${RUN1_CMD[@]}"; printf '\n'
else
  echo "=== [p1-4gpu] Launching 2 parallel balanced run workers (50/50) ==="
  "${RUN0_CMD[@]}" > "${LOG_DIR}/run_shard0.log" 2>&1 &
  W0_PID=$!
  "${RUN1_CMD[@]}" > "${LOG_DIR}/run_shard1.log" 2>&1 &
  W1_PID=$!
  RC0=0; wait "$W0_PID" || RC0=$?
  RC1=0; wait "$W1_PID" || RC1=$?
  if (( RC0 != 0 || RC1 != 0 )); then
    echo "FATAL: Priority 1 run workers failed (shard0_rc=${RC0}, shard1_rc=${RC1})!" >&2
    exit 1
  fi
fi

# Free all 4 GPUs immediately before CPU blind scoring & analysis!
stop_owned_servers

# ---------------------------------------------------------------------------
# Stage 4: Zero-GPU `score-blind -> analyze`
# ---------------------------------------------------------------------------

SCORE_CMD=(
  "$SERVE_PY" "${SCRIPTS_DIR}/run_recheck_fork_experiment.py"
  --config "$CONFIG_PATH"
  --run-id "$RUN_ID"
  score-blind
)
ANALYZE_CMD=(
  "$SERVE_PY" "${SCRIPTS_DIR}/run_recheck_fork_experiment.py"
  --config "$CONFIG_PATH"
  --run-id "$RUN_ID"
  analyze
)

if (( DRY_RUN == 1 )); then
  printf '[dry-run] SCORE CMD:'; printf ' %q' "${SCORE_CMD[@]}"; printf '\n'
  printf '[dry-run] ANALYZE CMD:'; printf ' %q' "${ANALYZE_CMD[@]}"; printf '\n'
else
  echo "=== [p1-4gpu] Running strictly blind scoring + paired analysis ==="
  "${SCORE_CMD[@]}" 2>&1 | tee "${LOG_DIR}/score_blind.log"
  "${ANALYZE_CMD[@]}" 2>&1 | tee "${LOG_DIR}/analyze.log"
fi

echo "P1_RESUME_4GPU_DONE_OK (run_id=${RUN_ID}, gpu_pairs='${EVAL_GPU_PAIRS}', dry_run=${DRY_RUN})"
