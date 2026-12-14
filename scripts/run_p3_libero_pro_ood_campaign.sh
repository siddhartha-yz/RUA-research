#!/usr/bin/env bash
# Priority 3 Campaign Launcher: Real OOD Perturbation Evaluation (`LIBERO-Pro` / `LIBERO-Plus` style)
#
# Orchestrates `scripts/run_libero_pro_ood.py` on STRICTLY <=4 GPUs (`2x TP=2` pairs, default `(0,1)` and `(2,3)`),
# comparing three models on strictly disjoint `trials 48,49`
# across `clean,lang_paraphrase,rgb_visual,obj_position,robot_init,compound_ood`:
#   1. `vanilla_xhigh_k1`:       Vanilla `Qwen3.8-27B-PEAR` (`fixed K=1`, `xhigh`, `max_tokens=16384`, `temp=1.0`)
#   2. `best_v4_adaptive_k4`:    `--best-v4-model` (default `pear27b_p16c_v4_kl003_ep2`, switchable to
#                                `pear27b_p16d_v4_kl002_ep3` if ep3 wins!) (`adaptive K=4`, `low`, `max_tokens=4096`, `temp=0.6`)
#   3. `p16e_kl000_adaptive_k4`: `pear27b_p16e_v4_kl000_ep2` (`adaptive K=4`, `low`, `max_tokens=4096`, `temp=0.6`)
#
# Safety & Hygiene:
#   - Hard GPU 4 & 5 guard + pre-run `nvidia-smi` free-GPU check (`< MAX_IDLE_MEM_MIB`).
#   - `setsid` per SGLang server + `trap cleanup EXIT INT TERM` killing ONLY owned PGIDs.
#   - Strictly enforces `--exclude-ranges "libero_spatial:0-31;libero_object:0-31;libero_goal:0-31"` and `saw_ts_in_resp==0`.
#   - Supports `--best-v4-model <path>`, `--kl000-model <path>`, `--only vanilla|best_v4|kl000|all`, and `--dry-run`.
set -euo pipefail

BASE_DIR="${BASE_DIR:-${HOME}/data/neso-verify}"
PHASE12_DIR="${PHASE12_DIR:-${BASE_DIR}/phase12}"
PHASE16_DIR="${PHASE16_DIR:-${BASE_DIR}/phase16}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

VANILLA_MODEL="${VANILLA_MODEL:-${PHASE12_DIR}/models/Qwen3.8-27B-PEAR}"
BEST_V4_MODEL="${BEST_V4_MODEL:-${PHASE16_DIR}/models/pear27b_p16c_v4_kl003_ep2}"
KL000_MODEL="${KL000_MODEL:-${PHASE16_DIR}/models/pear27b_p16e_v4_kl000_ep2}"
ONLY="all"
DRY_RUN=0

SUITES="${SUITES:-libero_spatial,libero_object,libero_goal}"
TASKS="${TASKS:-0-9}"
TRIALS="${TRIALS:-48,49}"
AXES="${AXES:-clean,lang_paraphrase,rgb_visual,obj_position,robot_init,compound_ood}"
EXCLUDE_RANGES="${EXCLUDE_RANGES:-libero_spatial:0-31;libero_object:0-31;libero_goal:0-31}"
OOD_SEED="${OOD_SEED:-20261214}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --best-v4-model)
      BEST_V4_MODEL="$2"
      shift 2
      ;;
    --kl000-model)
      KL000_MODEL="$2"
      shift 2
      ;;
    --vanilla-model)
      VANILLA_MODEL="$2"
      shift 2
      ;;
    --only)
      ONLY="$2"
      shift 2
      ;;
    --suites)
      SUITES="$2"
      shift 2
      ;;
    --tasks)
      TASKS="$2"
      shift 2
      ;;
    --trials)
      TRIALS="$2"
      shift 2
      ;;
    --axes)
      AXES="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$ONLY" != "all" && "$ONLY" != "vanilla" && "$ONLY" != "best_v4" && "$ONLY" != "kl000" ]]; then
  echo "ERROR: --only must be one of: all, vanilla, best_v4, kl000 (got: $ONLY)" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-${BASE_DIR}/envs/neso312/bin/python}"
LIBERO_PY="${LIBERO_PY:-${BASE_DIR}/bin/libero-python}"

# Strictly MAX 4 GPUs = 2x TP=2 pairs (default 0,1 and 2,3; GPUs 4 & 5 blocked by default unless ALLOW_GPU45=1 within <=4 idle GPUs!)
MAX_GPUS=4
ALLOW_GPU45="${ALLOW_GPU45:-0}"
EVAL_GPU_PAIRS="${EVAL_GPU_PAIRS:-0,1 2,3}"
PORT_BASE="${PORT_BASE:-18700}"
MAX_IDLE_MEM_MIB="${MAX_IDLE_MEM_MIB:-1024}"
SGLANG_MEM_FRAC="${SGLANG_MEM_FRAC:-0.82}"
SGLANG_CTX_LEN="${SGLANG_CTX_LEN:-65536}"
CONCURRENCY="${CONCURRENCY:-4}"
TIMEOUT_VANILLA="${TIMEOUT_VANILLA:-900}"
TIMEOUT_ADAPTIVE="${TIMEOUT_ADAPTIVE:-420}"

RUN_TAG="${RUN_TAG:-p3_ood_v1}"
OUT_ROOT="${OUT_ROOT:-${BASE_DIR}/results/libero_pro_ood/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-${OUT_ROOT}/logs}"

unset PYTORCH_CUDA_ALLOC_CONF http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_HOME="${CUDA_HOME:-${BASE_DIR}/cuda-home}"
export PATH="${CUDA_HOME}/bin:${BASE_DIR}/envs/neso312/bin:${PATH}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export LIBERO_PY_EXECUTABLE="$LIBERO_PY"

SITE_DIR=$("$PYTHON_BIN" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)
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
guard_forbidden_gpus "$EVAL_GPU_PAIRS"

SERVER_PGIDS=()
stop_owned_servers() {
  if (( ${#SERVER_PGIDS[@]} == 0 )); then
    return 0
  fi
  echo "[p3-ood] Stopping ${#SERVER_PGIDS[@]} owned SGLang server PGID(s): ${SERVER_PGIDS[*]}" >&2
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
  echo "[p3-ood] Verified ${checked} target GPUs (${gpus_csv}) are idle (< ${MAX_IDLE_MEM_MIB} MiB)."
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

run_one_model_ood() {
  local tag="$1"
  local model_dir="$2"
  local served_name="$3"
  local chunk_mode="$4"
  local chunk_k="$5"
  local reasoning_effort="$6"
  local max_tokens="$7"
  local temperature="$8"
  local timeout_sec="$9"

  check_gpus_idle
  echo "=== [p3-ood] Launching 2x TP=2 (MAX 4 GPUs) OOD Eval (${tag}): ${model_dir} ==="
  read -r -a PAIR_ARR <<< "$EVAL_GPU_PAIRS"
  local base_urls=()
  local idx=0

  if (( DRY_RUN == 1 )); then
    for pair in "${PAIR_ARR[@]}"; do
      local port=$((PORT_BASE + 10 * idx))
      echo "[dry-run] setsid SGLang TP=2 pair=${pair} port=${port} model=${model_dir} served=${served_name}"
      base_urls+=("http://127.0.0.1:${port}")
      idx=$((idx + 1))
    done
  else
    mkdir -p "$LOG_DIR" "${OUT_ROOT}/${tag}"
    for pair in "${PAIR_ARR[@]}"; do
      local port=$((PORT_BASE + 10 * idx))
      setsid env \
        CUDA_VISIBLE_DEVICES="$pair" \
        LD_LIBRARY_PATH="${CU_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$PYTHON_BIN" -m sglang.launch_server \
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
          > "${LOG_DIR}/sglang_${tag}_rep${idx}_${pair//,/_}.log" 2>&1 < /dev/null &
      SERVER_PGIDS+=($!)
      base_urls+=("http://127.0.0.1:${port}")
      idx=$((idx + 1))
    done
    for i in "${!base_urls[@]}"; do
      wait_http_ok "${base_urls[$i]}/health" "${served_name} rep${i} (${PAIR_ARR[$i]})" "${SERVER_PGIDS[$i]}" 420
    done
  fi

  local urls_csv
  urls_csv=$(IFS=','; echo "${base_urls[*]}")
  local cmd=(
    "$PYTHON_BIN" "${SCRIPTS_DIR}/run_libero_pro_ood.py"
    --base-urls "$urls_csv"
    --model "$served_name"
    --simulator-python "$LIBERO_PY"
    --output-dir "${OUT_ROOT}/${tag}"
    --suites "$SUITES"
    --tasks "$TASKS"
    --trials "$TRIALS"
    --axes "$AXES"
    --exclude-ranges "$EXCLUDE_RANGES"
    --ood-seed "$OOD_SEED"
    --visual-window 2
    --fold-mode periodic
    --fold-period 4
    --chunk-mode "$chunk_mode"
    --chunk-k "$chunk_k"
    --max-turns 35
    --max-tokens "$max_tokens"
    --temperature "$temperature"
    --top-p 0.95
    --reasoning-effort "$reasoning_effort"
    --timeout "$timeout_sec"
    --concurrency "$CONCURRENCY"
    --resume
  )
  if (( DRY_RUN == 1 )); then
    printf '[dry-run] CMD:'
    printf ' %q' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}" 2>&1 | tee "${LOG_DIR}/ood_${tag}.log"
    "$PYTHON_BIN" - "${OUT_ROOT}/${tag}/ood_summary.json" <<'PYEOF'
import json, sys
p = sys.argv[1]
d = json.loads(open(p, encoding="utf-8").read())
saw = int(d.get("saw_ts_in_resp", -1))
assert saw == 0, f"ZERO-ORACLE VIOLATION in {p}: saw_ts_in_resp={saw}"
print(f"[zero-oracle OK] {p}: total_episodes={d.get('total_episodes')} saw_ts_in_resp={saw}")
PYEOF
  fi

  stop_owned_servers
}

# ---------------------------------------------------------------------------
# Sequential 3-Model OOD Evaluation Matrix
# ---------------------------------------------------------------------------

if [[ "$ONLY" == "all" || "$ONLY" == "vanilla" ]]; then
  run_one_model_ood \
    "vanilla_xhigh_k1" \
    "$VANILLA_MODEL" \
    "PEAR27B-Vanilla-xhigh" \
    "fixed" \
    1 \
    "xhigh" \
    16384 \
    1.0 \
    "$TIMEOUT_VANILLA"
fi

if [[ "$ONLY" == "all" || "$ONLY" == "best_v4" ]]; then
  run_one_model_ood \
    "best_v4_adaptive_k4" \
    "$BEST_V4_MODEL" \
    "PEAR27B-BestV4-AdaptiveK4" \
    "adaptive" \
    4 \
    "low" \
    4096 \
    0.6 \
    "$TIMEOUT_ADAPTIVE"
fi

if [[ "$ONLY" == "all" || "$ONLY" == "kl000" ]]; then
  run_one_model_ood \
    "p16e_kl000_adaptive_k4" \
    "$KL000_MODEL" \
    "PEAR27B-P16E-KL000-AdaptiveK4" \
    "adaptive" \
    4 \
    "low" \
    4096 \
    0.6 \
    "$TIMEOUT_ADAPTIVE"
fi

# Cross-model comparison summary table
if (( DRY_RUN == 0 )); then
  "$PYTHON_BIN" - "$OUT_ROOT" <<'PYEOF'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
models = {}
for p in sorted(root.glob("*/ood_summary.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    assert int(d.get("saw_ts_in_resp", -1)) == 0, f"Zero-oracle violation in {p}"
    models[p.parent.name] = d

comp = {"schema": 1, "models": models}
(root / "p3_comparison_summary.json").write_text(json.dumps(comp, indent=2, sort_keys=True), encoding="utf-8")

lines = ["# Priority 3 Cross-Model OOD Robustness Comparison", ""]
lines.append("| Model | Axis | N | Final SR | SR@180s | SR@300s | Succ Eff TTS (s) | ΔSR vs Clean | McNemar p |")
lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for mname, d in models.items():
    for ax, st in (d.get("by_axis") or {}).items():
        pv = (d.get("paired_vs_clean") or {}).get(ax) or {}
        ds = f"{pv['delta_sr_ood_minus_clean']:+.4f}" if pv.get("delta_sr_ood_minus_clean") is not None else "—"
        ps = f"{pv['mcnemar_exact_p']:.4g}" if pv.get("mcnemar_exact_p") is not None else "—"
        ts = f"{st['succ_eff_tts_mean_sec']:.1f}" if st.get("succ_eff_tts_mean_sec") is not None else "—"
        lines.append(
            f"| `{mname}` | `{ax}` | {st['n']} | {st['final_sr']:.4f} | "
            f"{st['sr_at_wall_clock']['180s']:.4f} | {st['sr_at_wall_clock']['300s']:.4f} | {ts} | {ds} | {ps} |"
        )
(root / "p3_comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[p3-ood] Wrote {root / 'p3_comparison_summary.json'} and .md")
PYEOF
fi

echo "P3_LIBERO_PRO_OOD_CAMPAIGN_DONE_OK (only=${ONLY}, best_v4=${BEST_V4_MODEL}, dry_run=${DRY_RUN})"
