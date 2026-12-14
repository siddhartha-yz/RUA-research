#!/usr/bin/env bash
# Priority 2 Campaign Launcher: Phase 16D (v4_ep3 continuation) + Phase 16E (kl_beta=0.0 ablation)
#
# Runs sequentially on STRICTLY <=4 GPUs (default `0,1,2,3`: 4-GPU FSDP2 with `--grad-accum 3` =
# exact effective batch size 12 matching 6-GPU `grad_accum=2`; 2x TP=2 eval on `(0,1)` & `(2,3)`!):
#   1. Phase 16D (`v4_ep3` continuation):
#        - Resumes from `phase16/runs/v4_kl003_r16_ep2/lora/epoch_2` on `multisuite_455ep_v4_balanced.jsonl`
#        - Exact `v4_ep1/ep2` hyperparameters: r=16, alpha=32, frozen projector (496 LM pairs), RoPE=10^7,
#          max_seq_len=10240, grad_accum=2, logit_chunk_size=2048, lr=5e-5, warmup_ratio=0.05,
#          reasoning_effort=low, --epochs 3 --start-epoch 3 --kl-beta 0.02
#        - Auto-merges 496/496 LoRA pairs -> `phase16/models/pear27b_p16d_v4_kl002_ep3`
#        - 3-suite clean eval on 3x TP=2 `(0,1)/(2,3)/(6,7)`: Spatial 50ep, Object 30ep, Goal 30ep
#          (`Adaptive K=4`, `periodic W=2,M=4`, `PROMPT=plain`, `saw_ts_in_resp==0`).
#   2. Phase 16E (`kl_beta=0.0` single-factor controlled ablation vs `v4_ep2`):
#        - Exact same 2-stage LR & Adam trajectory as `v4_ep1 + v4_ep2` (differing ONLY in `kl_beta=0.0`):
#            Stage 16E-ep1: `--epochs 1 --start-epoch 1 --kl-beta 0.0` (cosine 5e-5 -> 5e-6)
#            Stage 16E-ep2: `--init-lora .../v4_kl000_r16_ep1/lora/epoch_1 --epochs 2 --start-epoch 2 --kl-beta 0.0`
#                           (exact 2nd-half cosine 2.94e-5 -> 5e-6 + Adam reset matching `v4_kl003_ep2`!)
#        - Auto-merges 496/496 LoRA pairs -> `phase16/models/pear27b_p16e_v4_kl000_ep2`
#        - Exact same 3-suite clean eval (`Spatial 50ep`, `Object 30ep`, `Goal 30ep`, `saw_ts_in_resp==0`).
#
# Safety & Hygiene:
#   - Hard GPU 4 & 5 guard (aborts immediately if 4 or 5 appears anywhere in GPU specs).
#   - Pre-run `nvidia-smi` free-GPU check (`< MAX_IDLE_MEM_MIB` on all 6 target GPUs before launch).
#   - `setsid` per SGLang server + `trap cleanup EXIT INT TERM` killing ONLY owned PGIDs.
#   - Supports `--only 16d | 16e | all` and `--dry-run` (local syntax & command verification).
set -euo pipefail

ONLY="all"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      ONLY="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$ONLY" != "all" && "$ONLY" != "16d" && "$ONLY" != "16e" ]]; then
  echo "ERROR: --only must be one of: all, 16d, 16e (got: $ONLY)" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Cluster Paths & Frozen Hyperparameters
# ---------------------------------------------------------------------------

BASE_DIR="${BASE_DIR:-${HOME}/data/neso-verify}"
PHASE12_DIR="${PHASE12_DIR:-${BASE_DIR}/phase12}"
PHASE16_DIR="${PHASE16_DIR:-${BASE_DIR}/phase16}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

SERVE_PY="${SERVE_PY:-${BASE_DIR}/envs/neso312/bin/python}"
TRAIN_PY="${TRAIN_PY:-${BASE_DIR}/qwen4-probe/venv/bin/python}"
EXTRA_SITE="${EXTRA_SITE:-${BASE_DIR}/runC/extra-site}"
LIBERO_PY="${LIBERO_PY:-${BASE_DIR}/bin/libero-python}"

BASE_MODEL="${BASE_MODEL:-${PHASE12_DIR}/models/Qwen3.8-27B-PEAR}"
DATA_JSONL="${DATA_JSONL:-${PHASE16_DIR}/data/multisuite_455ep_v4_balanced.jsonl}"
V4_EP2_LORA="${V4_EP2_LORA:-${PHASE16_DIR}/runs/v4_kl003_r16_ep2/lora/epoch_2}"

# Strictly MAX 4 GPUs (default 0,1,2,3 -> 4-GPU FSDP2 with grad_accum=3 = eff batch 12; 2x TP=2 eval)!
# GPUs 4 & 5 blocked by default unless explicitly reassigned via ALLOW_GPU45=1 within <=4 idle GPUs.
MAX_GPUS=4
ALLOW_GPU45="${ALLOW_GPU45:-0}"
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
EVAL_GPU_PAIRS="${EVAL_GPU_PAIRS:-0,1 2,3}"
EVAL_PORT_BASE="${EVAL_PORT_BASE:-18600}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29616}"
MAX_IDLE_MEM_MIB="${MAX_IDLE_MEM_MIB:-1024}"

SGLANG_MEM_FRAC="${SGLANG_MEM_FRAC:-0.82}"
SGLANG_CTX_LEN="${SGLANG_CTX_LEN:-65536}"
EVAL_CONCURRENCY_PER_PAIR="${EVAL_CONCURRENCY_PER_PAIR:-2}"
EVAL_TIMEOUT="${EVAL_TIMEOUT:-600}"

RUN_TAG="${RUN_TAG:-p2_ablation_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${PHASE16_DIR}/logs/${RUN_TAG}}"
RESULTS_ROOT="${RESULTS_ROOT:-${PHASE16_DIR}/results}"

unset PYTORCH_CUDA_ALLOC_CONF http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_HOME="${CUDA_HOME:-${BASE_DIR}/cuda-home}"
export PATH="${CUDA_HOME}/bin:${BASE_DIR}/envs/neso312/bin:${PATH}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export LIBERO_PY_EXECUTABLE="$LIBERO_PY"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# Resolve cu13 LD_LIBRARY_PATH strictly for SGLang serving (SERVE_PY), NEVER for qwen4-probe training!
SITE_DIR=$("$SERVE_PY" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)
CU_LD=""
if [[ -n "$SITE_DIR" && -d "$SITE_DIR/nvidia/cu13/lib" ]]; then
  CU_LD="$SITE_DIR/nvidia/cu13/lib"
fi

# ---------------------------------------------------------------------------
# Hard GPU 4 & 5 Guard + Owned-PGID Cleanup + Pre-Run Idle Check
# ---------------------------------------------------------------------------

guard_forbidden_gpus() {
  local spec="$1"
  local csv="${spec// /,}"
  IFS=',' read -r -a gpu_arr <<< "$csv"
  declare -A uniq_gpus=()
  for g in "${gpu_arr[@]}"; do
    [[ -z "$g" ]] && continue
    if [[ "$ALLOW_GPU45" != "1" && ( "$g" == "4" || "$g" == "5" ) ]]; then
      echo "FATAL: GPU ${g} is blocked by default (set ALLOW_GPU45=1 only if idle & <=4 GPUs total). Got: '$spec'." >&2
      exit 1
    fi
    uniq_gpus["$g"]=1
  done
  if (( ${#uniq_gpus[@]} == 0 || ${#uniq_gpus[@]} > MAX_GPUS )); then
    echo "FATAL: Hard 4-GPU cap violated! Requested ${#uniq_gpus[@]} GPUs (allowed 1..${MAX_GPUS}, got: '$spec'). Aborting." >&2
    exit 1
  fi
}

guard_forbidden_gpus "$TRAIN_GPUS"
guard_forbidden_gpus "$EVAL_GPU_PAIRS"

SERVER_PGIDS=()
stop_owned_servers() {
  if (( ${#SERVER_PGIDS[@]} == 0 )); then
    return 0
  fi
  echo "[p2-campaign] Stopping ${#SERVER_PGIDS[@]} owned SGLang server PGID(s): ${SERVER_PGIDS[*]}" >&2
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
  local gpus_csv="$1"
  if (( DRY_RUN == 1 )); then
    echo "[dry-run] nvidia-smi idle check skipped for GPUs: ${gpus_csv} (threshold < ${MAX_IDLE_MEM_MIB} MiB)"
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
  if (( checked == 0 )); then
    echo "FATAL: Parsed 0 GPUs from nvidia-smi output!" >&2
    exit 1
  fi
  echo "[p2-campaign] Verified ${checked} target GPUs (${gpus_csv}) are idle (< ${MAX_IDLE_MEM_MIB} MiB)."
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

run_cmd() {
  if (( DRY_RUN == 1 )); then
    printf '[dry-run] CMD:'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

# ---------------------------------------------------------------------------
# Reusable Helpers: 6-GPU FSDP2 LoRA Train, 496/496 Merge, 3-Suite Clean Eval
# ---------------------------------------------------------------------------

run_fsdp2_stage() {
  local stage_name="$1"
  local init_lora="$2"
  local start_epoch="$3"
  local total_epochs="$4"
  local kl_beta="$5"
  local save_lora_dir="$6"
  local summary_json="$7"
  local master_port="$8"

  check_gpus_idle "$TRAIN_GPUS"
  echo "=== [p2-campaign] Starting FSDP2 Train: ${stage_name} (start_ep=${start_epoch}/${total_epochs}, kl_beta=${kl_beta}) ==="
  local cmd=(
    env
    "CUDA_VISIBLE_DEVICES=${TRAIN_GPUS}"
    "PYTHONPATH=${EXTRA_SITE}:${SCRIPTS_DIR}"
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    "OMP_NUM_THREADS=4"
    "TOKENIZERS_PARALLELISM=false"
    "$TRAIN_PY" -m torch.distributed.run
    --standalone
    --nnodes=1
    --nproc_per_node=4
    --master_port="$master_port"
    "${SCRIPTS_DIR}/train_pear27b_fsdp2_lora.py"
    --model-path "$BASE_MODEL"
    --data-jsonl "$DATA_JSONL"
    --start-epoch "$start_epoch"
    --epochs "$total_epochs"
    --lora-rank 16
    --lora-alpha 32
    --max-seq-len 10240
    --grad-accum 3
    --logit-chunk-size 2048
    --lr 5e-5
    --warmup-ratio 0.05
    --min-lr-ratio 0.1
    --max-grad-norm 1.0
    --kl-beta "$kl_beta"
    --reasoning-effort low
    --seed 42
    --save-lora-dir "$save_lora_dir"
    --summary-json "$summary_json"
  )
  if [[ -n "$init_lora" ]]; then
    cmd+=(--init-lora "$init_lora")
  fi
  if (( DRY_RUN == 1 )); then
    run_cmd "${cmd[@]}"
  else
    mkdir -p "$LOG_DIR" "$(dirname "$summary_json")" "$save_lora_dir"
    "${cmd[@]}" 2>&1 | tee "${LOG_DIR}/train_${stage_name}.log"
  fi
}

run_merge_496() {
  local label="$1"
  local lora_dir="$2"
  local out_model_dir="$3"
  local merge_json="$4"

  echo "=== [p2-campaign] Merging 496/496 LoRA -> ${out_model_dir} (${label}) ==="
  local cmd=(
    env
    "PYTHONPATH=${EXTRA_SITE}:${SCRIPTS_DIR}"
    "$TRAIN_PY" "${SCRIPTS_DIR}/merge_pear27b_lora.py"
    --base-model "$BASE_MODEL"
    --lora-dir "$lora_dir"
    --output-dir "$out_model_dir"
    --expected-pairs 496
    --overwrite
    --summary-json "$merge_json"
  )
  if (( DRY_RUN == 1 )); then
    run_cmd "${cmd[@]}"
  else
    mkdir -p "$LOG_DIR" "$(dirname "$merge_json")"
    "${cmd[@]}" 2>&1 | tee "${LOG_DIR}/merge_${label}.log"
  fi
}

run_3suite_clean_eval() {
  local label="$1"
  local model_dir="$2"
  local served_name="$3"
  local eval_out_root="$4"

  check_gpus_idle "${EVAL_GPU_PAIRS// /,}"
  echo "=== [p2-campaign] Starting 3-Suite Clean Eval on 2x TP=2 (MAX 4 GPUs) (${label}): ${model_dir} ==="
  read -r -a PAIR_ARR <<< "$EVAL_GPU_PAIRS"
  if (( ${#PAIR_ARR[@]} != 2 )); then
    echo "FATAL: 4-GPU eval expects exactly 2 TP=2 pairs (got ${#PAIR_ARR[@]}: '${EVAL_GPU_PAIRS}')" >&2
    exit 1
  fi
  local base_urls=()
  local idx=0

  if (( DRY_RUN == 1 )); then
    for pair in "${PAIR_ARR[@]}"; do
      local port=$((EVAL_PORT_BASE + 10 * idx))
      echo "[dry-run] setsid SGLang TP=2 pair=${pair} port=${port} model=${model_dir} served=${served_name}"
      base_urls+=("http://127.0.0.1:${port}")
      idx=$((idx + 1))
    done
  else
    mkdir -p "$LOG_DIR" "$eval_out_root"
    for pair in "${PAIR_ARR[@]}"; do
      local port=$((EVAL_PORT_BASE + 10 * idx))
      setsid env \
        CUDA_VISIBLE_DEVICES="$pair" \
        LD_LIBRARY_PATH="${CU_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$SERVE_PY" -m sglang.launch_server \
          --model-path "$model_dir" \
          --served-model-name "$served_name" \
          --tp 2 \
          --host 127.0.0.1 --port "$port" \
          --context-length "$SGLANG_CTX_LEN" \
          --mem-fraction-static "$SGLANG_MEM_FRAC" \
          --attention-backend triton \
          --sampling-backend pytorch \
          --reasoning-parser qwen3 \
          --trust-remote-code \
          > "${LOG_DIR}/sglang_${label}_rep${idx}_${pair//,/_}.log" 2>&1 < /dev/null &
      SERVER_PGIDS+=($!)
      base_urls+=("http://127.0.0.1:${port}")
      idx=$((idx + 1))
    done
    for i in "${!base_urls[@]}"; do
      wait_http_ok "${base_urls[$i]}/health" "${served_name} rep${i} (${PAIR_ARR[$i]})" "${SERVER_PGIDS[$i]}" 420
    done
  fi

  _run_one_suite() {
    local suite="$1"
    local trials="$2"
    local tag="$3"
    local url="$4"
    local out_dir="${eval_out_root}/${tag}"
    local cmd=(
      "$SERVE_PY" "${SCRIPTS_DIR}/run_chunk_fold_sweep.py"
      --backend pear
      --base-urls "$url"
      --model "$served_name"
      --output "$out_dir"
      --suite "$suite"
      --task-ids "0,1,2,3,4,5,6,7,8,9"
      --trials "$trials"
      --simulator-python "$LIBERO_PY"
      --visual-window 2
      --fold-mode periodic
      --fold-period 4
      --chunk-mode adaptive
      --chunk-k 4
      --max-turns 35
      --max-tokens 4096
      --temperature 0.6
      --top-p 0.95
      --reasoning-effort low
      --concurrency "$EVAL_CONCURRENCY_PER_PAIR"
      --timeout "$EVAL_TIMEOUT"
      --resume
    )
    if (( DRY_RUN == 1 )); then
      run_cmd "${cmd[@]}"
    else
      "${cmd[@]}" > "${LOG_DIR}/${label}_${tag}.log" 2>&1
      "$SERVE_PY" - "${out_dir}/sweep_summary.json" <<'PYEOF'
import json, sys
p = sys.argv[1]
d = json.loads(open(p, encoding="utf-8").read())
saw = int(d.get("saw_ts_in_resp", -1))
assert saw == 0, f"ZERO-ORACLE VIOLATION in {p}: saw_ts_in_resp={saw}"
print(f"[zero-oracle OK] {p}: final_sr={d.get('final_sr')} succ={d.get('successes')}/{d.get('episodes')} saw_ts_in_resp={saw}")
PYEOF
      cp "${out_dir}/sweep_summary.json" "${eval_out_root}/${tag}.json"
    fi
  }

  # 4-GPU schedule (#387): Spatial (50ep) on pair 0 + Object (30ep) on pair 1 in parallel, then Goal (30ep) cleanly on pair 0!
  if (( DRY_RUN == 1 )); then
    _run_one_suite "libero_spatial" "0,1,2,3,4" "eval_spatial_50ep_k4" "${base_urls[0]}"
    _run_one_suite "libero_object"  "0,1,2"     "eval_object_30ep_k4"  "${base_urls[1]}"
    _run_one_suite "libero_goal"    "0,1,2"     "eval_goal_30ep_k4"    "${base_urls[0]}"
  else
    _run_one_suite "libero_spatial" "0,1,2,3,4" "eval_spatial_50ep_k4" "${base_urls[0]}" &
    local pid_sp=$!
    _run_one_suite "libero_object"  "0,1,2"     "eval_object_30ep_k4"  "${base_urls[1]}" &
    local pid_ob=$!
    local rc_sp=0 rc_ob=0
    wait "$pid_sp" || rc_sp=$?
    wait "$pid_ob" || rc_ob=$?
    if (( rc_sp != 0 || rc_ob != 0 )); then
      echo "FATAL: Spatial/Object eval failed (rc_sp=${rc_sp}, rc_ob=${rc_ob})!" >&2
      exit 1
    fi
    _run_one_suite "libero_goal"    "0,1,2"     "eval_goal_30ep_k4"    "${base_urls[0]}"
  fi

  stop_owned_servers
}

# ---------------------------------------------------------------------------
# Phase 16D: v4_ep3 Continuation (kl_beta=0.02)
# ---------------------------------------------------------------------------

if [[ "$ONLY" == "all" || "$ONLY" == "16d" ]]; then
  P16D_LORA_ROOT="${PHASE16_DIR}/runs/v4_kl002_r16_ep3/lora"
  P16D_MODEL_DIR="${PHASE16_DIR}/models/pear27b_p16d_v4_kl002_ep3"
  P16D_RES_DIR="${RESULTS_ROOT}/v4_kl002_ep3"

  run_fsdp2_stage \
    "p16d_v4_kl002_ep3" \
    "$V4_EP2_LORA" \
    3 \
    3 \
    0.02 \
    "$P16D_LORA_ROOT" \
    "${P16D_RES_DIR}/train_summary.json" \
    "$((MASTER_PORT_BASE + 1))"

  run_merge_496 \
    "p16d_v4_kl002_ep3" \
    "${P16D_LORA_ROOT}/epoch_3" \
    "$P16D_MODEL_DIR" \
    "${P16D_RES_DIR}/merge_summary.json"

  run_3suite_clean_eval \
    "p16d_v4_kl002_ep3" \
    "$P16D_MODEL_DIR" \
    "PEAR27B-P16D-V4-KL002-ep3" \
    "$P16D_RES_DIR"
fi

# ---------------------------------------------------------------------------
# Phase 16E: kl_beta=0.0 Single-Factor Controlled Ablation vs v4_ep2
# (Exact 2-stage LR & Adam trajectory matching v4_kl005_ep1 + v4_kl003_ep2!)
# ---------------------------------------------------------------------------

if [[ "$ONLY" == "all" || "$ONLY" == "16e" ]]; then
  P16E_EP1_LORA_ROOT="${PHASE16_DIR}/runs/v4_kl000_r16_ep1/lora"
  P16E_EP2_LORA_ROOT="${PHASE16_DIR}/runs/v4_kl000_r16_ep2/lora"
  P16E_MODEL_DIR="${PHASE16_DIR}/models/pear27b_p16e_v4_kl000_ep2"
  P16E_RES_DIR="${RESULTS_ROOT}/v4_kl000_ep2"

  # Stage 16E-ep1: matches v4_kl005_ep1 (epochs=1, start_epoch=1, lr=5e-5 -> 5e-6) with kl_beta=0.0
  run_fsdp2_stage \
    "p16e_v4_kl000_ep1" \
    "" \
    1 \
    1 \
    0.0 \
    "$P16E_EP1_LORA_ROOT" \
    "${P16E_RES_DIR}/train_ep1_summary.json" \
    "$((MASTER_PORT_BASE + 2))"

  # Stage 16E-ep2: matches v4_kl003_ep2 (init_lora=ep1, epochs=2, start_epoch=2, lr=2.94e-5 -> 5e-6) with kl_beta=0.0
  run_fsdp2_stage \
    "p16e_v4_kl000_ep2" \
    "${P16E_EP1_LORA_ROOT}/epoch_1" \
    2 \
    2 \
    0.0 \
    "$P16E_EP2_LORA_ROOT" \
    "${P16E_RES_DIR}/train_summary.json" \
    "$((MASTER_PORT_BASE + 3))"

  run_merge_496 \
    "p16e_v4_kl000_ep2" \
    "${P16E_EP2_LORA_ROOT}/epoch_2" \
    "$P16E_MODEL_DIR" \
    "${P16E_RES_DIR}/merge_summary.json"

  run_3suite_clean_eval \
    "p16e_v4_kl000_ep2" \
    "$P16E_MODEL_DIR" \
    "PEAR27B-P16E-V4-KL000-ep2" \
    "$P16E_RES_DIR"
fi

echo "P2_ABLATION_CAMPAIGN_DONE_OK (only=${ONLY}, dry_run=${DRY_RUN})"
