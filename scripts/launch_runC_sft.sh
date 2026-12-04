#!/usr/bin/env bash
# Full Run C Stage-1 Oracle-Free LoRA SFT Launcher for Qwen/Qwen3.5-4B on sanitized Neso-18K
# (10,782 oracle-free trajectories <=32K tokens, 0 task_success leaks, 0 stray <|im_end|>).
#
# Verified on 48GB RTX 4090 with --logit-chunk-size 2048 (~26.5 GiB peak VRAM, >22 GiB headroom).
#
# === Usage (example on 4 idle GPUs: 1,2,3,4) ===
#   GPUS=1,2,3,4 \
#   RUN_ROOT=${HOME}/data/neso-verify/runC \
#   OUT_DIR=${HOME}/data/neso-verify/runC/runs/runC-stage1-lora-sft \
#   bash scripts/launch_runC_sft.sh
#
# === Detached overnight launch ===
#   GPUS=1,2,3,4 setsid nohup bash scripts/launch_runC_sft.sh \
#     > ${HOME}/data/neso-verify/runC/logs/runC-stage1-sft.launcher.log 2>&1 < /dev/null &
#
# === Optional overrides ===
#   EPOCHS=2  LR=1e-4  WARMUP_RATIO=0.03  LORA_R=32  LORA_ALPHA=64  MAX_LEN=32768
#   GRAD_ACCUM=8  (auto-computed for target global batch ~32-48 if unset)
#   MAX_STEPS=-1  (set e.g. MAX_STEPS=5 for multi-GPU scaling test)
#   RESUME=latest (or explicit checkpoint dir)
#   MERGE_AFTER=1 (merges LoRA adapter into standalone BF16 HF model upon completion)

set -euo pipefail

: "${GPUS:?Set GPUS to comma-separated idle GPU IDs, e.g. GPUS=1,2,3,4}"
RUN_ROOT=${RUN_ROOT:-${HOME}/data/neso-verify/runC}
PYTHON_BIN=${PYTHON_BIN:-${HOME}/data/neso-verify/envs/neso312/bin/python}
if [ -z "${SFT_SITE:-}" ]; then
  if [ -d "$RUN_ROOT/extra-site" ]; then
    SFT_SITE="$RUN_ROOT/extra-site"
  else
    SFT_SITE="$RUN_ROOT/sft-site"
  fi
fi
SCRIPTS_DIR=${SCRIPTS_DIR:-$RUN_ROOT/scripts}
MODEL_DIR=${MODEL_DIR:-$RUN_ROOT/models/Qwen3.5-4B}
DATA_JSONL=${DATA_JSONL:-$RUN_ROOT/neso18k_clean/train_clean_le32k.jsonl}
IMAGE_ROOT=${IMAGE_ROOT:-$RUN_ROOT/neso18k_clean/images}
DS_CONFIG=${DS_CONFIG:-$SCRIPTS_DIR/ds_zero2.json}
OUT_DIR=${OUT_DIR:-$RUN_ROOT/runs/runC-stage1-lora-sft}
LOG_DIR=${LOG_DIR:-$RUN_ROOT/logs}

EPOCHS=${EPOCHS:-2}
MAX_STEPS=${MAX_STEPS:--1}
LR=${LR:-1e-4}
WARMUP_RATIO=${WARMUP_RATIO:-0.03}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
MAX_LEN=${MAX_LEN:-32768}
LOGIT_CHUNK=${LOGIT_CHUNK:-2048}
SAVE_STRATEGY=${SAVE_STRATEGY:-epoch}
SAVE_STEPS=${SAVE_STEPS:-200}
MASTER_PORT=${MASTER_PORT:-29585}
MERGE_AFTER=${MERGE_AFTER:-1}

# Count GPUs and pick grad_accum so effective global BS = NPROC * GRAD_ACCUM is ~32-48
IFS=',' read -ra GPU_ARR <<< "$GPUS"
NPROC=${#GPU_ARR[@]}
if [ -z "${GRAD_ACCUM:-}" ]; then
  if [ "$NPROC" -ge 6 ]; then
    GRAD_ACCUM=6   # 6 * 6 = 36
  elif [ "$NPROC" -ge 4 ]; then
    GRAD_ACCUM=8   # 4 * 8 = 32
  elif [ "$NPROC" -ge 2 ]; then
    GRAD_ACCUM=16  # 2 * 16 = 32
  else
    GRAD_ACCUM=32
  fi
fi
GLOBAL_BS=$((NPROC * GRAD_ACCUM))

mkdir -p "$OUT_DIR" "$LOG_DIR"
RUN_TAG=$(basename "$OUT_DIR")
TRAIN_LOG="$LOG_DIR/${RUN_TAG}.log"
VRAM_CSV="$LOG_DIR/${RUN_TAG}-vram.csv"

export CUDA_VISIBLE_DEVICES="$GPUS"
if [ -z "${CUDA_HOME:-}" ]; then
  if [ -d /usr/local/cuda ]; then
    export CUDA_HOME=/usr/local/cuda
  elif compgen -G "/usr/local/cuda-*" >/dev/null 2>&1; then
    export CUDA_HOME="$(ls -d /usr/local/cuda-* | sort -V | tail -n 1)"
  fi
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONPATH="$SFT_SITE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800

echo "=== [runC-sft] $(date -u '+%FT%TZ') ===" | tee -a "$TRAIN_LOG"
echo "GPUs=$GPUS (nproc=$NPROC) grad_accum=$GRAD_ACCUM global_bs=$GLOBAL_BS epochs=$EPOCHS max_steps=$MAX_STEPS lr=$LR warmup_ratio=$WARMUP_RATIO" | tee -a "$TRAIN_LOG"
echo "Model=$MODEL_DIR Data=$DATA_JSONL Out=$OUT_DIR" | tee -a "$TRAIN_LOG"

# Background nvidia-smi telemetry logger (every 10s, cleanly stopped on exit)
(
  echo "timestamp,index,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
  while true; do
    nvidia-smi --id="$GPUS" --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits || true
    sleep 10
  done
) > "$VRAM_CSV" 2>/dev/null &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

EXTRA_ARGS=()
if [ -n "${RESUME:-}" ]; then
  EXTRA_ARGS+=(--resume-from-checkpoint "$RESUME")
fi
if [ "${GC_OFFLOAD:-0}" = "1" ]; then
  EXTRA_ARGS+=(--gc-offload)
fi
if [ "$MAX_STEPS" -le 0 ]; then
  EXTRA_ARGS+=(--save-final)
fi

"$PYTHON_BIN" -m torch.distributed.run \
  --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  "$SCRIPTS_DIR/train_sft_runC.py" \
  --model "$MODEL_DIR" \
  --data "$DATA_JSONL" \
  --image-root "$IMAGE_ROOT" \
  --output-dir "$OUT_DIR" \
  --mode lora \
  --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" \
  --max-length "$MAX_LEN" \
  --logit-chunk-size "$LOGIT_CHUNK" \
  --num-epochs "$EPOCHS" \
  --max-steps "$MAX_STEPS" \
  --lr "$LR" \
  --warmup-ratio "$WARMUP_RATIO" \
  --grad-accum "$GRAD_ACCUM" \
  --save-strategy "$SAVE_STRATEGY" \
  --save-steps "$SAVE_STEPS" \
  --deepspeed "$DS_CONFIG" \
  "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$TRAIN_LOG"

# Optional post-SFT merge into standalone BF16 HF checkpoint for SGLang eval & Stage-2 RL
if [ "$MERGE_AFTER" = "1" ] && [ -d "$OUT_DIR/final" ] && [ -f "$OUT_DIR/final/adapter_config.json" ]; then
  MERGED_DIR="$OUT_DIR/merged_bf16"
  echo "=== [runC-sft] Merging LoRA adapter -> $MERGED_DIR ===" | tee -a "$TRAIN_LOG"
  CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" \
  PYTHONPATH="$RUN_ROOT/stage2/RoboHarness-RL:$SFT_SITE:${PYTHONPATH:-}" \
  "$PYTHON_BIN" -m roboharness_rl.rl.merge_lora \
    --base "$MODEL_DIR" --adapter "$OUT_DIR/final" --out "$MERGED_DIR" 2>&1 | tee -a "$TRAIN_LOG"

  cat <<EVAL_HINT | tee -a "$TRAIN_LOG"

=== Post-SFT 100-Episode Oracle-Masked LIBERO-Spatial Evaluation Command ===
# 1. Start SGLang on merged checkpoint (repeat per idle GPU g on ports 18000+10g / 18001+10g):
#   CUDA_VISIBLE_DEVICES=g $PYTHON_BIN -m sglang.launch_server \\
#     --model-path $MERGED_DIR --served-model-name Neso-4B-RunC-SFT \\
#     --host 127.0.0.1 --port \$((18000+10*g)) --context-length 65536 --attention-backend triton
# 2. Start Neso Codex adapter with --record-dir enabled (captures <think> + logprobs for Stage-2 RL!):
#   PYTHONPATH=${HOME}/data/neso-verify/src/Neso-masked $PYTHON_BIN -m tools.run_codex_adapter \\
#     --hf-checkpoint $MERGED_DIR --sglang-url http://127.0.0.1:\$((18000+10*g)) \\
#     --context-length 65536 --port \$((18001+10*g)) --record-dir $OUT_DIR/eval_records/gpu\$g
# 3. Evaluate on exact same 100 paired LIBERO-Spatial shards (Run B oracle-masked harness):
#   PYTHONPATH=${HOME}/data/neso-verify/src/Neso-masked LIBERO_PY_EXECUTABLE=${HOME}/data/neso-verify/bin/libero-python \\
#     $PYTHON_BIN -m tools.run_rollout --tasks ${HOME}/data/neso-verify/datasets/shards-100/shard-\${k}.jsonl \\
#     --output $OUT_DIR/eval_masked_100/shard-\${k} --adapter-url http://127.0.0.1:\$((18001+10*g)) \\
#     --codex codex \\
#     --model Neso --reasoning-effort medium --pipeline raw --concurrency 3 --timeout 600 --tool-timeout 300 < /dev/null
EVAL_HINT
fi
echo "=== [runC-sft] FINISHED $(date -u '+%FT%TZ') ===" | tee -a "$TRAIN_LOG"
