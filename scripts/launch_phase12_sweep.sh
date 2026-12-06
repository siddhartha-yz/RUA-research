#!/usr/bin/env bash
# Phase 12 Controlled Sweep Launcher: Multi-Pose Action Chunking + Bounded Visual State Folding
#
# Modes (set via MODE=...):
#   MODE=neso_sweep  - Spin up Neso-4B SGLang replicas (default GPUS="0,1,2,3") and run LIBERO-Spatial sweep.
#   MODE=pear_smoke  - Spin up 1x TP=2 PEAR-27B replica (default GPU_PAIRS="0,1") and run 2-ep smoke check.
#   MODE=pear_sweep  - Spin up 2-3x intra-NUMA TP=2 PEAR-27B replicas (default GPU_PAIRS="0,1 2,3 6,7")
#                      and run the full Phase 12 controlled sweep matrix with --resume & leaderboard summary.
#
# Safety:
#   - Hard GPU 5 guard (occupied by labmate): refuses to touch GPU 5 unless ALLOW_GPU5=1 is exported.
#   - Automatic EXIT trap kills all launched SGLang server PIDs cleanly.
#   - Strictly fair evaluation: PEAR uses verbatim PROMPT=plain (zero asset_cards); Neso uses Neso-masked MCP.
set -euo pipefail

MODE="${MODE:-pear_smoke}"
BASE_DIR="${BASE_DIR:-${HOME}/data/neso-verify}"
PHASE12_DIR="${PHASE12_DIR:-${BASE_DIR}/phase12}"
SCRIPTS_DIR="${SCRIPTS_DIR:-${PHASE12_DIR}/scripts}"
PYTHON_BIN="${PYTHON_BIN:-${BASE_DIR}/envs/neso312/bin/python}"
LIBERO_PY="${LIBERO_PY:-${BASE_DIR}/bin/libero-python}"
NESO_MASKED="${NESO_MASKED:-${BASE_DIR}/src/Neso-masked}"

NESO_MODEL="${NESO_MODEL:-${BASE_DIR}/models/Neso-4B}"
PEAR_MODEL="${PEAR_MODEL:-${PHASE12_DIR}/models/Qwen3.8-27B-PEAR}"

# GPU layouts (NEVER include GPU 5 unless ALLOW_GPU5=1)
GPUS="${GPUS:-0,1,2,3}"
GPU_PAIRS="${GPU_PAIRS:-0,1 2,3 6,7}"
SMOKE_GPU_PAIR="${SMOKE_GPU_PAIR:-0,1}"
ALLOW_GPU5="${ALLOW_GPU5:-0}"

SUITE="${SUITE:-libero_spatial}"
TASK_IDS="${TASK_IDS:-0,1,2,3,4,5,6,7,8,9}"
TRIALS="${TRIALS:-0,1}"
MAX_TURNS="${MAX_TURNS:-35}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TIMEOUT="${TIMEOUT:-300}"
CONCURRENCY_PER_REPLICA="${CONCURRENCY_PER_REPLICA:-2}"
PORT_BASE="${PORT_BASE:-18200}"
SGLANG_MEM_FRAC="${SGLANG_MEM_FRAC:-0.82}"
SGLANG_CTX_LEN="${SGLANG_CTX_LEN:-65536}"

# Default 6-cell controlled sweep matrix: "cell_name:chunk_mode:chunk_k:visual_window"
DEFAULT_CELLS=(
  "base_w0_k1:fixed:1:0"
  "fold_w4_k1:fixed:1:4"
  "fold_w2_k1:fixed:1:2"
  "chunk_w0_k2:fixed:2:0"
  "chunk_w0_k4:fixed:4:0"
  "adapt_w2_k4:adaptive:4:2"
)
if [[ -n "${CELLS_STR:-}" ]]; then
  read -r -a CELLS <<< "$CELLS_STR"
else
  CELLS=("${DEFAULT_CELLS[@]}")
fi

RUN_TAG="${RUN_TAG:-${MODE}_$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-${PHASE12_DIR}/results/${RUN_TAG}}"
LOG_DIR="${PHASE12_DIR}/logs/${RUN_TAG}"
mkdir -p "$OUT_ROOT" "$LOG_DIR"

unset PYTORCH_CUDA_ALLOC_CONF || true
export HF_HUB_OFFLINE=1
export CUDA_HOME="${CUDA_HOME:-${BASE_DIR}/cuda-home}"
export PATH="${CUDA_HOME}/bin:${BASE_DIR}/envs/neso312/bin:${PATH}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export LIBERO_PY_EXECUTABLE="$LIBERO_PY"

# Resolve cu13 LD_LIBRARY_PATH if present in neso312 site-packages
SITE_DIR=$("$PYTHON_BIN" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)
CU_LD=""
if [[ -n "$SITE_DIR" && -d "$SITE_DIR/nvidia/cu13/lib" ]]; then
  CU_LD="$SITE_DIR/nvidia/cu13/lib"
fi

SERVER_PIDS=()
cleanup() {
  local rc=$?
  echo "[launch_phase12_sweep] Cleaning up ${#SERVER_PIDS[@]} SGLang server(s)..." >&2
  for pid in "${SERVER_PIDS[@]}"; do
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in "${SERVER_PIDS[@]}"; do
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -9 "$pid" 2>/dev/null || true
  done
  exit "$rc"
}
trap cleanup EXIT INT TERM

guard_gpu5() {
  local spec="$1"
  if [[ "$ALLOW_GPU5" != "1" ]] && [[ ",${spec// /,}," == *",5,"* ]]; then
    echo "ERROR: GPU 5 is forbidden (occupied by labmate). Remove 5 from GPUS/GPU_PAIRS (got: $spec)." >&2
    exit 1
  fi
}

wait_http_ok() {
  local url="$1"
  local label="$2"
  local max_wait="${3:-300}"
  local waited=0
  while (( waited < max_wait )); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "[ready] $label ($url) after ${waited}s"
      return 0
    fi
    sleep 3
    waited=$((waited + 3))
  done
  echo "ERROR: Timed out waiting for $label ($url) after ${max_wait}s" >&2
  return 1
}

write_leaderboard() {
  local root_dir="$1"
  "$PYTHON_BIN" - "$root_dir" <<'PYEOF'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for p in sorted(root.glob("*/sweep_summary.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    cfg = d.get("config") or {}
    sr_w = d.get("sr_at_wall_clock") or {}
    sr_e = d.get("sr_at_effective_time") or {}
    rows.append({
        "cell": p.parent.name,
        "backend": cfg.get("backend"),
        "chunk_mode": cfg.get("chunk_mode"),
        "chunk_k": cfg.get("chunk_k"),
        "visual_window": cfg.get("visual_window"),
        "fold_mode": cfg.get("fold_mode", "sliding"),
        "fold_period": cfg.get("fold_period", 4),
        "max_tokens": cfg.get("max_tokens"),
        "episodes": d.get("episodes"),
        "successes": d.get("successes"),
        "final_sr": d.get("final_sr"),
        "sr_wall_60s": sr_w.get("60s"),
        "sr_wall_120s": sr_w.get("120s"),
        "sr_eff_60s": sr_e.get("60s"),
        "sr_eff_120s": sr_e.get("120s"),
        "sr_eff_180s": sr_e.get("180s"),
        "sr_eff_300s": sr_e.get("300s"),
        "mean_dcalls": d.get("mean_decision_calls"),
        "succ_mean_dcalls": d.get("succ_mean_decision_calls"),
        "avg_chunk": d.get("avg_chunk_size"),
        "mean_intr": d.get("mean_interrupts_triggered"),
        "mean_wall_s": d.get("mean_total_wall_sec"),
        "mean_eff_s": d.get("mean_effective_robot_time_sec"),
        "succ_mean_eff_s": d.get("mean_tts_effective_sec"),
        "succ_median_eff_s": d.get("median_tts_effective_sec"),
        "succ_mean_decode_s": d.get("succ_mean_decode_sec"),
        "succ_mean_ttft_s": d.get("succ_mean_prefill_ttft_sec"),
        "succ_mean_sim_phys_s": d.get("succ_mean_sim_physical_motion_sec"),
        "mean_llm_s": d.get("mean_llm_thinking_sec"),
        "mean_ttft_s": d.get("mean_prefill_ttft_sec"),
        "mean_decode_s": d.get("mean_decode_sec"),
        "mean_sim_phys_s": d.get("mean_sim_physical_motion_sec"),
        "wait_stall_ratio": d.get("mean_wait_stall_ratio"),
        "mean_out_toks": d.get("mean_total_output_tokens"),
        "mean_prefill_toks": d.get("mean_total_prefill_tokens"),
        "mean_imgs": d.get("mean_total_images_sent"),
        "mean_mutated_turns": d.get("mean_prefix_mutated_turns"),
        "mean_preserved_turns": d.get("mean_prefix_preserved_turns"),
        "mean_fold_events": d.get("mean_fold_events"),
        "truncated_episodes": d.get("truncated_episodes"),
        "parse_err_rate": d.get("parse_error_rate"),
    })

(root / "phase12_leaderboard.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
hdr = "| Cell | SR | SuccEff(s) | SuccDec(s) | SuccTTFT(s) | AllTTFT(s) | Mut/Pres | SR@120s/180s/300s | DCalls | Imgs | TruncEps |"
sep = "|---|---|---|---|---|---|---|---|---|---|---|"
lines = [hdr, sep]
for r in rows:
    lines.append(
        f"| {r['cell']} | {r['final_sr']} | {r['succ_mean_eff_s']} | {r['succ_mean_decode_s']} | "
        f"{r['succ_mean_ttft_s']} | {r['mean_ttft_s']} | {r['mean_mutated_turns']}/{r['mean_preserved_turns']} | "
        f"{r['sr_eff_120s']}/{r['sr_eff_180s']}/{r['sr_eff_300s']} | {r['mean_dcalls']} | {r['mean_imgs']} | {r['truncated_episodes']} |"
    )
md = "\n".join(lines) + "\n"
(root / "phase12_leaderboard.md").write_text(md, encoding="utf-8")
print(md)
PYEOF
}

BASE_URLS=()

case "$MODE" in
  neso_sweep)
    guard_gpu5 "$GPUS"
    IFS=',' read -r -a GPU_ARR <<< "$GPUS"
    idx=0
    for g in "${GPU_ARR[@]}"; do
      port=$((PORT_BASE + 10 * idx))
      CUDA_VISIBLE_DEVICES="$g" \
      LD_LIBRARY_PATH="${CU_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$PYTHON_BIN" -m sglang.launch_server \
          --model-path "$NESO_MODEL" \
          --served-model-name Neso-4B \
          --host 127.0.0.1 --port "$port" \
          --context-length "$SGLANG_CTX_LEN" \
          --mem-fraction-static "$SGLANG_MEM_FRAC" \
          --attention-backend triton \
          --sampling-backend pytorch \
          --tool-call-parser qwen3_coder \
          --reasoning-parser qwen3 \
          > "${LOG_DIR}/sglang_neso_gpu${g}.log" 2>&1 < /dev/null &
      SERVER_PIDS+=($!)
      BASE_URLS+=("http://127.0.0.1:${port}")
      idx=$((idx + 1))
    done

    for i in "${!BASE_URLS[@]}"; do
      wait_http_ok "${BASE_URLS[$i]}/health" "Neso-4B replica $i" 240
    done

    URLS_CSV=$(IFS=','; echo "${BASE_URLS[*]}")
    TOTAL_CONC=$(( ${#BASE_URLS[@]} * CONCURRENCY_PER_REPLICA ))
    for cell in "${CELLS[@]}"; do
      IFS=':' read -r cname cmode ck vw fmode fper <<< "$cell"
      fmode="${fmode:-sliding}"
      fper="${fper:-4}"
      echo "=== Running Neso-4B cell: ${cname} (mode=${cmode}, K=${ck}, W=${vw}, fold=${fmode}, M=${fper}) ==="
      PYTHONPATH="${NESO_MASKED}:${PYTHONPATH:-}" \
        "$PYTHON_BIN" "${SCRIPTS_DIR}/run_chunk_fold_sweep.py" \
          --backend neso \
          --base-urls "$URLS_CSV" \
          --model Neso-4B \
          --output "${OUT_ROOT}/${cname}" \
          --suite "$SUITE" \
          --task-ids "$TASK_IDS" \
          --trials "$TRIALS" \
          --simulator-python "$LIBERO_PY" \
          --visual-window "$vw" \
          --fold-mode "$fmode" \
          --fold-period "$fper" \
          --chunk-mode "$cmode" \
          --chunk-k "$ck" \
          --max-turns "$MAX_TURNS" \
          --max-tokens "$MAX_TOKENS" \
          --temperature "$TEMPERATURE" \
          --top-p "$TOP_P" \
          --concurrency "$TOTAL_CONC" \
          --timeout "$TIMEOUT" \
          --resume \
          2>&1 | tee "${LOG_DIR}/cell_${cname}.log"
    done
    write_leaderboard "$OUT_ROOT"
    ;;

  pear_smoke)
    guard_gpu5 "$SMOKE_GPU_PAIR"
    port="$PORT_BASE"
    CUDA_VISIBLE_DEVICES="$SMOKE_GPU_PAIR" \
    LD_LIBRARY_PATH="${CU_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$PYTHON_BIN" -m sglang.launch_server \
        --model-path "$PEAR_MODEL" \
        --served-model-name PEAR-27B \
        --tp 2 \
        --host 127.0.0.1 --port "$port" \
        --context-length "$SGLANG_CTX_LEN" \
        --mem-fraction-static "$SGLANG_MEM_FRAC" \
        --attention-backend triton \
          --sampling-backend pytorch \
        --reasoning-parser qwen3 \
        --trust-remote-code \
        > "${LOG_DIR}/sglang_pear_smoke.log" 2>&1 < /dev/null &
    SERVER_PIDS+=($!)
    wait_http_ok "http://127.0.0.1:${port}/health" "PEAR-27B TP2 smoke (${SMOKE_GPU_PAIR})" 420

    "$PYTHON_BIN" "${SCRIPTS_DIR}/run_chunk_fold_sweep.py" \
      --backend pear \
      --base-urls "http://127.0.0.1:${port}" \
      --model PEAR-27B \
      --output "${OUT_ROOT}/smoke_w0_k1" \
      --suite "$SUITE" \
      --task-ids "0,1" \
      --trials "0" \
      --simulator-python "$LIBERO_PY" \
      --visual-window 0 \
      --chunk-mode fixed \
      --chunk-k 1 \
      --max-turns "$MAX_TURNS" \
      --max-tokens "$MAX_TOKENS" \
      --temperature "$TEMPERATURE" \
      --top-p "$TOP_P" \
      --concurrency 2 \
      --timeout "$TIMEOUT" \
      2>&1 | tee "${LOG_DIR}/pear_smoke.log"
    write_leaderboard "$OUT_ROOT"
    ;;

  pear_sweep)
    guard_gpu5 "$GPU_PAIRS"
    read -r -a PAIR_ARR <<< "$GPU_PAIRS"
    idx=0
    for pair in "${PAIR_ARR[@]}"; do
      port=$((PORT_BASE + 10 * idx))
      CUDA_VISIBLE_DEVICES="$pair" \
      LD_LIBRARY_PATH="${CU_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$PYTHON_BIN" -m sglang.launch_server \
          --model-path "$PEAR_MODEL" \
          --served-model-name PEAR-27B \
          --tp 2 \
          --host 127.0.0.1 --port "$port" \
          --context-length "$SGLANG_CTX_LEN" \
          --mem-fraction-static "$SGLANG_MEM_FRAC" \
          --attention-backend triton \
          --sampling-backend pytorch \
          --reasoning-parser qwen3 \
          --trust-remote-code \
          > "${LOG_DIR}/sglang_pear_rep${idx}_${pair//,/_}.log" 2>&1 < /dev/null &
      SERVER_PIDS+=($!)
      BASE_URLS+=("http://127.0.0.1:${port}")
      idx=$((idx + 1))
    done

    for i in "${!BASE_URLS[@]}"; do
      wait_http_ok "${BASE_URLS[$i]}/health" "PEAR-27B TP2 replica $i (${PAIR_ARR[$i]})" 420
    done

    URLS_CSV=$(IFS=','; echo "${BASE_URLS[*]}")
    TOTAL_CONC=$(( ${#BASE_URLS[@]} * CONCURRENCY_PER_REPLICA ))
    for cell in "${CELLS[@]}"; do
      IFS=':' read -r cname cmode ck vw fmode fper <<< "$cell"
      fmode="${fmode:-sliding}"
      fper="${fper:-4}"
      echo "=== Running PEAR-27B cell: ${cname} (mode=${cmode}, K=${ck}, W=${vw}, fold=${fmode}, M=${fper}) ==="
      "$PYTHON_BIN" "${SCRIPTS_DIR}/run_chunk_fold_sweep.py" \
        --backend pear \
        --base-urls "$URLS_CSV" \
        --model PEAR-27B \
        --output "${OUT_ROOT}/${cname}" \
        --suite "$SUITE" \
        --task-ids "$TASK_IDS" \
        --trials "$TRIALS" \
        --simulator-python "$LIBERO_PY" \
        --visual-window "$vw" \
        --fold-mode "$fmode" \
        --fold-period "$fper" \
        --chunk-mode "$cmode" \
        --chunk-k "$ck" \
        --max-turns "$MAX_TURNS" \
        --max-tokens "$MAX_TOKENS" \
        --temperature "$TEMPERATURE" \
        --top-p "$TOP_P" \
        --concurrency "$TOTAL_CONC" \
        --timeout "$TIMEOUT" \
        --resume \
        2>&1 | tee "${LOG_DIR}/cell_${cname}.log"
    done
    write_leaderboard "$OUT_ROOT"
    ;;

  *)
    echo "ERROR: Unknown MODE='$MODE' (expected: neso_sweep | pear_smoke | pear_sweep)" >&2
    exit 1
    ;;
esac

echo "[launch_phase12_sweep] DONE. Outputs in: $OUT_ROOT"
