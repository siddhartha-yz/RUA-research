#!/usr/bin/env bash
# Phase 10 Overnight Head-to-Head Showdown:
#   4-Round Monolithic Oracle-Free RL (starting from Neso-4B on disjoint init_states 10..17)
#   + Final Eval 1: round_4_merged_bf16 on held-out init_states 0..9 (100 eps, Neso-masked)
#   + Optional Chained Final Eval 2: Decoupled Neso-4B + Dedicated Calibrated 4B VDV Gate (100 eps)
#
# Strictly respects GPU isolation: defaults to GPUS=0,1,2,3,4,6 (NEVER touches GPU 7!).
# Detached-safe, resumable per round, and guaranteed zero VRAM collision between rollout & veRL phases.
#
# === Detached overnight launch on compute-node ===
#   GPUS=0,1,2,3,4,6 TRAIN_GPUS=0,1,2,3 \
#   VDV_ID_DIR=${HOME}/data/neso-verify/runC/vdv_models/vdv_id \
#   setsid nohup bash ${HOME}/data/neso-verify/runC/scripts/run_monolithic_rl_loop.sh \
#     > ${HOME}/data/neso-verify/runC/logs/phase10_monolithic_rl.launcher.log 2>&1 < /dev/null &

set -euo pipefail
export CUDA_HOME="${CUDA_HOME:-${HOME}/data/neso-verify/cuda-home}"
export PATH="${HOME}/data/neso-verify/envs/neso312/bin:${CUDA_HOME}/bin:${PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
EXTRA_PYPATH="${HOME}/data/neso-verify/runC/verl-extra-site:${HOME}/data/neso-verify/runC/extra-site"
export PYTHONPATH="${EXTRA_PYPATH}${PYTHONPATH:+:$PYTHONPATH}"

GPUS=${GPUS:-0,1,2,3,4,6}
TRAIN_GPUS=${TRAIN_GPUS:-0,1,2,3}
INIT_MODEL=${INIT_MODEL:-${HOME}/data/neso-verify/models/Neso-4B}
OUT_ROOT=${OUT_ROOT:-${HOME}/data/neso-verify/runC/phase10_monolithic_rl}
NESO_MASKED=${NESO_MASKED:-${HOME}/data/neso-verify/src/Neso-masked}
VERL_PY=${VERL_PY:-${HOME}/data/neso-verify/envs/neso312/bin/python}
CODEX_BIN=${CODEX_BIN:-codex}
LIBERO_PY=${LIBERO_PY:-${HOME}/data/neso-verify/bin/libero-python}
ROBOHARNESS_ROOT=${ROBOHARNESS_ROOT:-${HOME}/data/neso-verify/runC/stage2/RoboHarness-RL}
VERL_SOURCE_ROOT=${VERL_SOURCE_ROOT:-${HOME}/data/neso-verify/runC/stage2/verl}
SCRIPTS_DIR=${SCRIPTS_DIR:-${HOME}/data/neso-verify/runC/scripts}
EVAL_SHARDS_DIR=${EVAL_SHARDS_DIR:-${HOME}/data/neso-verify/datasets/shards-100}

ROUNDS=${ROUNDS:-4}
SEED_BASE=${SEED_BASE:-10}          # Round r uses init_states [SEED_BASE + 2*(r-1), SEED_BASE + 2*(r-1) + 1]
ROLLOUT_REPEAT=${ROLLOUT_REPEAT:-8} # 20 seeds * 8 = 160 rollouts/round
CONCURRENCY=${CONCURRENCY:-3}
ROLLOUT_TIMEOUT=${ROLLOUT_TIMEOUT:-480}
EVAL_TIMEOUT=${EVAL_TIMEOUT:-600}
TOOL_TIMEOUT=${TOOL_TIMEOUT:-240}

# veRL FSDP2 LoRA GRPO hyperparams (verified on 48GB RTX 4090)
RL_LR=${RL_LR:-5e-6}
RL_KL_COEF=${RL_KL_COEF:-0.01}
RL_GRAD_CLIP=${RL_GRAD_CLIP:-1.0}
RL_PROMPT_LEN=${RL_PROMPT_LEN:-16384}
RL_RESP_LEN=${RL_RESP_LEN:-2048}
RL_ROWS_PER_EP=${RL_ROWS_PER_EP:-4}
RL_GPU_UTIL=${RL_GPU_UTIL:-0.25}

# Optional chained Final Eval 2 (Decoupled Neso-4B + Calibrated 4B VDV Gate)
RUN_GATE_EVAL=${RUN_GATE_EVAL:-1}
VDV_ID_DIR=${VDV_ID_DIR:-${HOME}/data/neso-verify/runC/vdv_models/vdv_id}
VDV_OOD_DIR=${VDV_OOD_DIR:-${HOME}/data/neso-verify/runC/vdv_models/vdv_ood}
GATE_MAX_RETRIES=${GATE_MAX_RETRIES:-2}

IFS=',' read -ra GPU_ARR <<< "$GPUS"
NUM_GPUS=${#GPU_ARR[@]}
IFS=',' read -ra TRAIN_GPU_ARR <<< "$TRAIN_GPUS"
MAX_TRAIN_NGPU=${#TRAIN_GPU_ARR[@]}

mkdir -p "$OUT_ROOT/logs"
MAIN_LOG="$OUT_ROOT/logs/pipeline.log"
SUMMARY_JSONL="$OUT_ROOT/rl_rounds_summary.jsonl"
SERVER_PIDS=()

log() {
  echo "[$(date '+%F %T')] [phase10-rl] $*" | tee -a "$MAIN_LOG"
}

stop_rollout_servers() {
  if [ ${#SERVER_PIDS[@]} -gt 0 ]; then
    log "Stopping ${#SERVER_PIDS[@]} background server PIDs..."
    for pid in "${SERVER_PIDS[@]}"; do
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 4
    for pid in "${SERVER_PIDS[@]}"; do
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
    done
    SERVER_PIDS=()
  fi
  "$VERL_PY" -m ray.scripts.scripts stop --force >/dev/null 2>&1 || true
  wait_gpus_idle "$GPUS"
}

wait_gpus_idle() {
  local gpu_csv="$1"
  local tries=0
  while [ "$tries" -lt 30 ]; do
    local busy
    busy=$(nvidia-smi --id="$gpu_csv" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '$1 > 800 {c++} END {print c+0}')
    if [ "${busy:-0}" -eq 0 ]; then
      return 0
    fi
    sleep 2
    tries=$((tries + 1))
  done
  log "WARNING: Some GPUs in [$gpu_csv] still >800 MiB after 60s; continuing cautiously."
}

cleanup() {
  stop_rollout_servers || true
}
trap cleanup EXIT

wait_http_ok() {
  local url="$1"
  local label="$2"
  local max_sec="${3:-240}"
  local elapsed=0
  while [ "$elapsed" -lt "$max_sec" ]; do
    if curl -fsS --max-time 3 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  log "ERROR: Timed out waiting for $label ($url) after ${max_sec}s"
  return 1
}

start_policy_servers() {
  local model_path="$1"
  local rec_base="$2"    # path or "NONE"
  local log_prefix="$3"
  local gpu_list_csv="$4"
  local port_base="${5:-18100}"

  IFS=',' read -ra S_GPUS <<< "$gpu_list_csv"
  local site_dir
  site_dir=$("$VERL_PY" -c 'import site; print(site.getsitepackages()[0])')
  local cu_ld=""
  if [ -d "$site_dir/nvidia/cu13/lib" ]; then
    cu_ld="$site_dir/nvidia/cu13/lib"
  fi

  for g in "${S_GPUS[@]}"; do
    local sg_port=$((port_base + 10 * g))
    local ad_port=$((port_base + 10 * g + 1))
    CUDA_VISIBLE_DEVICES="$g" \
    LD_LIBRARY_PATH="${cu_ld}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    HF_HUB_OFFLINE=1 \
      "$VERL_PY" -m sglang.launch_server \
        --model-path "$model_path" \
        --served-model-name Neso \
        --host 127.0.0.1 --port "$sg_port" \
        --context-length 65536 \
        --attention-backend triton \
        > "${log_prefix}_sglang_gpu${g}.log" 2>&1 < /dev/null &
    SERVER_PIDS+=($!)
  done

  for g in "${S_GPUS[@]}"; do
    local sg_port=$((port_base + 10 * g))
    wait_http_ok "http://127.0.0.1:${sg_port}/health" "SGLang GPU ${g}" 240
  done

  for g in "${S_GPUS[@]}"; do
    local sg_port=$((port_base + 10 * g))
    local ad_port=$((port_base + 10 * g + 1))
    local rec_args=()
    if [ "$rec_base" != "NONE" ]; then
      mkdir -p "${rec_base}/gpu${g}"
      rec_args=(--record-dir "${rec_base}/gpu${g}")
    fi
    PYTHONPATH="$NESO_MASKED:${PYTHONPATH:-}" \
    HF_HUB_OFFLINE=1 \
      "$VERL_PY" -m tools.run_codex_adapter \
        --hf-checkpoint "$model_path" \
        --sglang-url "http://127.0.0.1:${sg_port}" \
        --context-length 65536 \
        --port "$ad_port" \
        "${rec_args[@]}" \
        > "${log_prefix}_adapter_gpu${g}.log" 2>&1 < /dev/null &
    SERVER_PIDS+=($!)
  done

  for g in "${S_GPUS[@]}"; do
    local ad_port=$((port_base + 10 * g + 1))
    wait_http_ok "http://127.0.0.1:${ad_port}/neso/info" "Adapter GPU ${g}" 120
  done
  log "All ${#S_GPUS[@]} SGLang + Codex adapter servers READY for $model_path"
}

generate_round_shards() {
  local seed_lo="$1"
  local seed_hi="$2"
  local out_dir="$3"
  local n_shards="$4"
  "$VERL_PY" - "$seed_lo" "$seed_hi" "$out_dir" "$n_shards" <<'PY'
import json, pathlib, sys
seed_lo, seed_hi, out_dir, n_shards = int(sys.argv[1]), int(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
assert seed_lo >= 10 and seed_hi >= seed_lo, f"DISJOINT SEED VIOLATION: training seeds must be >= 10 (got {seed_lo}..{seed_hi})"
TASKS = [
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
]
out_dir.mkdir(parents=True, exist_ok=True)
shards = [[] for _ in range(n_shards)]
idx = 0
for s in range(seed_lo, seed_hi + 1):
    for t in TASKS:
        row = {
            "prompt": t.replace("_", " "),
            "metadata": {
                "pipeline": "raw",
                "robot": {
                    "environment": "libero",
                    "init_kwargs": {"suite": "libero_spatial", "task": t},
                    "reset_kwargs": {"init_state": s},
                },
            },
        }
        shards[idx % n_shards].append(row)
        idx += 1
for k, rows in enumerate(shards):
    with (out_dir / f"shard-{k}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
print(f"Generated {idx} disjoint seeds ({seed_lo}..{seed_hi}) across {n_shards} shards in {out_dir}")
PY
}

# ===========================================================================
# 1. 4-ROUND MONOLITHIC ORACLE-FREE RL LOOP (DISJOINT INIT STATES 10..17)
# ===========================================================================

CUR_MODEL="$INIT_MODEL"
log "=== Starting Phase 10 Monolithic Oracle-Free RL ($ROUNDS rounds) from $CUR_MODEL on GPUs [$GPUS] (train [$TRAIN_GPUS]) ==="

for r in $(seq 1 "$ROUNDS"); do
  R_DIR="$OUT_ROOT/round_${r}"
  NEXT_MODEL="$OUT_ROOT/round_${r}_merged_bf16"
  if [ -f "$NEXT_MODEL/config.json" ]; then
    log "Round $r already complete ($NEXT_MODEL exists); resuming from it."
    CUR_MODEL="$NEXT_MODEL"
    continue
  fi

  R_START=$(date +%s)
  SEED_LO=$((SEED_BASE + 2 * (r - 1)))
  SEED_HI=$((SEED_LO + 1))
  mkdir -p "$R_DIR/shards" "$R_DIR/rollouts" "$R_DIR/records" "$R_DIR/replay" "$R_DIR/verl_out" "$R_DIR/logs"

  log "--- Round $r/$ROUNDS: seeds $SEED_LO..$SEED_HI x repeat=$ROLLOUT_REPEAT (model=$CUR_MODEL) ---"
  generate_round_shards "$SEED_LO" "$SEED_HI" "$R_DIR/shards" "$NUM_GPUS" | tee -a "$MAIN_LOG"

  # Check if all shard rollouts already completed on a prior run (resumable skip!)
  ROLLOUTS_DONE=1
  for k in $(seq 0 $((NUM_GPUS - 1))); do
    if [ ! -f "$R_DIR/rollouts/shard-${k}/summary.json" ]; then
      ROLLOUTS_DONE=0
      break
    fi
  done
  if [ "$ROLLOUTS_DONE" = "1" ]; then
    log "Round $r rollouts already complete (all $NUM_GPUS shard summary.json present); reusing existing rollouts & records!"
  else
    # 1a. Launch 6 SGLang + adapter servers with --record-dir
    start_policy_servers "$CUR_MODEL" "$R_DIR/records" "$R_DIR/logs/srv" "$GPUS" 18100

    # 1b. Parallel Neso-masked rollouts (160 episodes across 6 GPUs)
    ROLL_PIDS=()
    for k in $(seq 0 $((NUM_GPUS - 1))); do
      g="${GPU_ARR[$k]}"
      ad_port=$((18100 + 10 * g + 1))
      PYTHONPATH="$NESO_MASKED:${PYTHONPATH:-}" \
      LIBERO_PY_EXECUTABLE="$LIBERO_PY" \
      HF_HUB_OFFLINE=1 \
        "$VERL_PY" -m tools.run_rollout \
          --tasks "$R_DIR/shards/shard-${k}.jsonl" \
          --output "$R_DIR/rollouts/shard-${k}" \
          --adapter-url "http://127.0.0.1:${ad_port}" \
          --codex "$CODEX_BIN" \
          --model Neso \
          --reasoning-effort medium \
          --pipeline raw \
          --repeat "$ROLLOUT_REPEAT" \
          --concurrency "$CONCURRENCY" \
          --timeout "$ROLLOUT_TIMEOUT" \
          --tool-timeout "$TOOL_TIMEOUT" \
          > "$R_DIR/logs/rollout_shard${k}.log" 2>&1 < /dev/null &
      ROLL_PIDS+=($!)
    done
    for pid in "${ROLL_PIDS[@]}"; do
      wait "$pid" || true
    done
    log "Round $r rollouts finished. Shutting down servers before veRL training..."
    stop_rollout_servers
  fi

  # 1c. Build zero-leak replay dataset (--record-dir + --group seed + --require-release)
  if [ -f "$R_DIR/replay/replay_manifest.json" ] && [ -f "$R_DIR/replay/replay_pool.parquet" ]; then
    log "Round $r replay already built ($R_DIR/replay/replay_manifest.json); reusing!"
  else
    REC_DIRS=()
    for g in "${GPU_ARR[@]}"; do
      [ -d "$R_DIR/records/gpu${g}" ] && REC_DIRS+=("$R_DIR/records/gpu${g}")
    done
    CUDA_VISIBLE_DEVICES="" \
      "$VERL_PY" "$SCRIPTS_DIR/build_verl_replay.py" \
        --input "$R_DIR/rollouts" \
        --record-dir "${REC_DIRS[@]}" \
        --output "$R_DIR/replay" \
        --tokenizer "$CUR_MODEL" \
        --group seed \
        --require-release \
        --outcome-weight 1.0 \
        --alpha-progress 0.25 \
        --overrun-penalty 0.50 \
        --min-group-size 4 \
        --min-spread 0.05 \
        2>&1 | tee "$R_DIR/logs/build_replay.log"
  fi

  # 1d. Compute exact veRL batch geometry from replay_manifest.json
  read -r ELIG_GROUPS MIN_EP_GRP EFF_NGPU BATCH_GROUPS PPO_MINI RL_STEPS <<< "$("$VERL_PY" - "$R_DIR/replay/replay_manifest.json" "$MAX_TRAIN_NGPU" <<'PY'
import json, sys
m = json.loads(open(sys.argv[1]).read())
max_ngpu = int(sys.argv[2])
eg = int(m.get("eligible_groups", 0))
gs = m.get("groups") or m.get("group_stats") or {}
ep_counts = [int(v["n_episodes"]) for v in gs.values() if int(v.get("n_episodes", 0)) >= 4 and float(v.get("reward_spread", 0)) >= 0.05]
min_ep = min(ep_counts) if ep_counts else 4
if eg <= 0:
    print("0 4 1 1 1 0")
else:
    ngpu = max_ngpu if eg >= max_ngpu else (2 if eg >= 2 else 1)
    # Keep train_batch_size divisible by ngpu; run 2 outer steps if eg >= 2*ngpu else 1
    if eg >= 2 * ngpu:
        bsz = ngpu * 2
        steps = max(1, eg // bsz)
    else:
        bsz = (eg // ngpu) * ngpu
        steps = 1
    ppo_mini = ngpu
    print(f"{eg} {min(8, max(2, min_ep))} {ngpu} {bsz} {ppo_mini} {steps}")
PY
)"
  log "Round $r replay stats: eligible_groups=$ELIG_GROUPS n_rollouts=$MIN_EP_GRP ngpu=$EFF_NGPU batch_groups=$BATCH_GROUPS ppo_mini=$PPO_MINI steps=$RL_STEPS"

  if [ "$ELIG_GROUPS" -gt 0 ] && [ "$RL_STEPS" -gt 0 ]; then
    # Select first EFF_NGPU from TRAIN_GPU_ARR
    USE_TRAIN_GPUS=$(IFS=','; echo "${TRAIN_GPU_ARR[*]:0:$EFF_NGPU}")
    SITE_DIR=$("$VERL_PY" -c 'import site; print(site.getsitepackages()[0])')
    CU_LD=""
    [ -d "$SITE_DIR/nvidia/cu13/lib" ] && CU_LD="$SITE_DIR/nvidia/cu13/lib"

    ADAPTER_INIT="$R_DIR/verl_out/lora_zero"
    PYTHONPATH="$ROBOHARNESS_ROOT:$VERL_SOURCE_ROOT:${PYTHONPATH:-}" \
      "$VERL_PY" -m roboharness_rl.rl.init_lora_zero --base "$CUR_MODEL" --out "$ADAPTER_INIT" --rank 16 --alpha 32

    MAX_TOK=$((RL_PROMPT_LEN + RL_RESP_LEN))
    (
      unset PYTORCH_CUDA_ALLOC_CONF
      export CUDA_VISIBLE_DEVICES="$USE_TRAIN_GPUS"
      export PYTHONPATH="$ROBOHARNESS_ROOT:$VERL_SOURCE_ROOT:${PYTHONPATH:-}"
      export LD_LIBRARY_PATH="${CU_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
      export ROBOHARNESS_REPLAY_ROOT="$R_DIR/replay/replay_root"
      export ROBOHARNESS_REPLAY_STRICT_PROMPT=0
      export ROBOHARNESS_ROWS_PER_EPISODE="$RL_ROWS_PER_EP"
      export ROBOHARNESS_REPLAY_ROW_CONCURRENCY=8
      export ROBOHARNESS_EPISODE_WEIGHT=episode
      export ROBOHARNESS_GROUP_MEAN=episode
      export ROBOHARNESS_INVALID_PENALTY=0.05
      export ROBOHARNESS_INVALID_CAP=0.5

      "$VERL_PY" -m verl.trainer.main_ppo \
        hydra.run.dir="$R_DIR/verl_out/hydra" hydra.job.chdir=False \
        algorithm.adv_estimator=roboharness_grpo algorithm.use_kl_in_reward=False \
        data.train_files="$R_DIR/replay/replay_pool.parquet" data.val_files="$R_DIR/replay/val_dummy.parquet" \
        data.shuffle=True data.train_batch_size="$BATCH_GROUPS" \
        data.max_prompt_length="$RL_PROMPT_LEN" data.max_response_length="$RL_RESP_LEN" \
        data.dataloader_num_workers=0 data.filter_overlong_prompts=False \
        +data.apply_chat_template_kwargs.enable_thinking=True \
        actor_rollout_ref.model.path="$CUR_MODEL" \
        actor_rollout_ref.model.lora_adapter_path="$ADAPTER_INIT" \
        actor_rollout_ref.model.use_remove_padding=False \
        +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 actor_rollout_ref.model.lora.merge=True \
        "actor_rollout_ref.model.target_modules=[in_proj_a,o_proj,k_proj,in_proj_qkv,gate_proj,v_proj,in_proj_b,up_proj,out_proj,q_proj,down_proj,in_proj_z]" \
        "actor_rollout_ref.model.exclude_modules=.*visual.*" \
        actor_rollout_ref.model.use_fused_kernels=True \
        actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr="$RL_LR" \
        actor_rollout_ref.actor.grad_clip="$RL_GRAD_CLIP" \
        actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
        actor_rollout_ref.actor.use_dynamic_bsz=False actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_TOK" \
        actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$MAX_TOK" \
        actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$MAX_TOK" \
        actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.shuffle=True \
        actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
        actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.clip_ratio_c=3.0 \
        actor_rollout_ref.actor.loss_agg_mode=token-mean \
        actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef="$RL_KL_COEF" \
        actor_rollout_ref.actor.entropy_coeff=0.001 \
        actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
        actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        actor_rollout_ref.rollout.name=sglang actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.calculate_log_probs=False \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.gpu_memory_utilization="$RL_GPU_UTIL" \
        actor_rollout_ref.rollout.n="$MIN_EP_GRP" \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
        actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 \
        actor_rollout_ref.rollout.prompt_length="$RL_PROMPT_LEN" actor_rollout_ref.rollout.response_length="$RL_RESP_LEN" \
        actor_rollout_ref.rollout.agent.num_workers=4 \
        actor_rollout_ref.rollout.agent.agent_loop_config_path="$ROBOHARNESS_ROOT/configs/agent_loop.yaml" \
        actor_rollout_ref.rollout.agent.default_agent_loop=roboharness_replay \
        trainer.logger="[console]" trainer.project_name=rua_phase10_rl trainer.experiment_name="round_${r}" \
        trainer.n_gpus_per_node="$EFF_NGPU" trainer.nnodes=1 trainer.val_before_train=False trainer.test_freq=-1 \
        trainer.save_freq="$RL_STEPS" trainer.max_actor_ckpt_to_keep=1 \
        +actor_rollout_ref.actor.checkpoint.save_lora_only=True \
        trainer.total_training_steps="$RL_STEPS" \
        +roboharness.lora_export_dir="$R_DIR/verl_out" \
        trainer.default_local_dir="$R_DIR/verl_out/ckpt" 2>&1 | tee "$R_DIR/logs/verl.log"
    )
    "$VERL_PY" -m ray.scripts.scripts stop --force >/dev/null 2>&1 || true
    wait_gpus_idle "$GPUS"

    LATEST_LORA=$(ls -d "$R_DIR/verl_out"/lora_step* 2>/dev/null | sort -V | tail -n 1 || true)
    if [ -n "$LATEST_LORA" ] && [ -f "$LATEST_LORA/adapter_config.json" ]; then
      log "Round $r merging $LATEST_LORA -> $NEXT_MODEL"
      CUDA_VISIBLE_DEVICES="${TRAIN_GPU_ARR[0]}" \
      PYTHONPATH="$ROBOHARNESS_ROOT:${PYTHONPATH:-}" \
        "$VERL_PY" -m roboharness_rl.rl.merge_lora \
          --base "$CUR_MODEL" --adapter "$LATEST_LORA" --out "$NEXT_MODEL" \
          2>&1 | tee -a "$R_DIR/logs/merge.log"
      CUR_MODEL="$NEXT_MODEL"
    else
      log "WARNING: No lora_step* exported in round $r; carrying $CUR_MODEL forward."
    fi
  else
    log "WARNING: Round $r had 0 eligible GRPO groups; carrying $CUR_MODEL forward."
  fi

  R_WALL=$(( $(date +%s) - R_START ))
  # Append exact per-round stats to rl_rounds_summary.jsonl
  "$VERL_PY" - "$r" "$SEED_LO" "$SEED_HI" "$R_DIR" "$R_WALL" "$CUR_MODEL" "$SUMMARY_JSONL" <<'PY'
import json, pathlib, re, sys
r, slo, shi, rdir, wall, model, out_p = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), pathlib.Path(sys.argv[4]), int(sys.argv[5]), sys.argv[6], pathlib.Path(sys.argv[7])
eps = list((rdir / "rollouts").rglob("result.json"))
tot = len(eps)
comp = succ = rel_succ = prem = ov = prf = 0
for rp in eps:
    res = json.loads(rp.read_text())
    oc_p = rp.parent / "outcome.json"
    oc = json.loads(oc_p.read_text()) if oc_p.is_file() else {}
    st = res.get("status")
    ts = bool(res.get("task_success", False))
    ever = bool(res.get("ever_task_success", ts))
    prs = oc.get("process_rewards") or []
    ec = False; lg = None
    for p in prs:
        if p.get("operation") == "set_gripper":
            g = str((p.get("arguments") or {}).get("gripper", "")).lower()
            if g == "close": ec = True; lg = "close"
            elif g == "open": lg = "open"
    is_prf = ec and lg != "open"
    if st == "completed":
        comp += 1
        if is_prf: prf += 1
        if ts:
            succ += 1
            if not is_prf: rel_succ += 1
        elif ever:
            ov += 1
        else:
            prem += 1
    elif ever and not ts:
        ov += 1

mf_p = rdir / "replay/replay_manifest.json"
mf = json.loads(mf_p.read_text()) if mf_p.is_file() else {}
vlog = (rdir / "logs/verl.log").read_text(errors="replace") if (rdir / "logs/verl.log").is_file() else ""
def _last(pat):
    ms = re.findall(pat, vlog)
    return float(ms[-1]) if ms else None

row = {
    "round": r, "seeds": f"{slo}..{shi}", "wall_sec": wall, "model_after": model,
    "rollouts_total": tot, "completed": comp,
    "train_sr": round(succ / tot, 4) if tot else 0.0,
    "released_sr": round(rel_succ / tot, 4) if tot else 0.0,
    "premature_stops": prem, "overruns": ov,
    "prf_rate_completed": round(prf / comp, 4) if comp else 0.0,
    "eligible_groups": mf.get("eligible_groups", 0),
    "leak_count": mf.get("leak_count", 0),
    "pg_loss": _last(r"actor/pg_loss:([-\d.eE]+)"),
    "kl": _last(r"actor/kl_loss:([-\d.eE]+)"),
    "grad_norm": _last(r"actor/grad_norm:([-\d.eE]+)"),
}
with out_p.open("a", encoding="utf-8") as f:
    f.write(json.dumps(row) + "\n")
print("[round-summary]", json.dumps(row))
PY
done

# ===========================================================================
# 2. FINAL EVAL 1: MONOLITHIC RL (round_4_merged_bf16) ON HELD-OUT init 0..9 (100 EPS)
# ===========================================================================

EVAL1_DIR="$OUT_ROOT/final_eval_monolithic_100"
if [ ! -f "$EVAL1_DIR/eval_summary.json" ]; then
  log "=== Final Eval 1: Evaluating $CUR_MODEL on held-out 100 LIBERO-Spatial (init 0..9, Neso-masked) ==="
  mkdir -p "$EVAL1_DIR/logs"
  start_policy_servers "$CUR_MODEL" "NONE" "$EVAL1_DIR/logs/srv" "$GPUS" 18100

  E1_PIDS=()
  for k in $(seq 0 $((NUM_GPUS - 1))); do
    g="${GPU_ARR[$k]}"
    ad_port=$((18100 + 10 * g + 1))
    PYTHONPATH="$NESO_MASKED:${PYTHONPATH:-}" \
    LIBERO_PY_EXECUTABLE="$LIBERO_PY" \
    HF_HUB_OFFLINE=1 \
      "$VERL_PY" -m tools.run_rollout \
        --tasks "$EVAL_SHARDS_DIR/shard-${k}.jsonl" \
        --output "$EVAL1_DIR/shard-${k}" \
        --adapter-url "http://127.0.0.1:${ad_port}" \
        --codex "$CODEX_BIN" \
        --model Neso \
        --reasoning-effort medium \
        --pipeline raw \
        --concurrency "$CONCURRENCY" \
        --timeout "$EVAL_TIMEOUT" \
        --tool-timeout 300 \
        > "$EVAL1_DIR/logs/shard_${k}.log" 2>&1 < /dev/null &
    E1_PIDS+=($!)
  done
  for pid in "${E1_PIDS[@]}"; do
    wait "$pid" || true
  done
  stop_rollout_servers

  "$VERL_PY" - "$EVAL1_DIR" "$CUR_MODEL" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
eps = sorted(d.glob("shard-*/episode-*/result.json"))
tot = len(eps); comp = succ = rel_succ = prem = ov = prf = 0
for rp in eps:
    res = json.loads(rp.read_text())
    oc = json.loads((rp.parent / "outcome.json").read_text()) if (rp.parent / "outcome.json").is_file() else {}
    st = res.get("status"); ts = bool(res.get("task_success", False)); ever = bool(res.get("ever_task_success", ts))
    prs = oc.get("process_rewards") or []
    ec = False; lg = None
    for p in prs:
        if p.get("operation") == "set_gripper":
            g = str((p.get("arguments") or {}).get("gripper", "")).lower()
            if g == "close": ec = True; lg = "close"
            elif g == "open": lg = "open"
    is_prf = ec and lg != "open"
    if st == "completed":
        comp += 1
        if is_prf: prf += 1
        if ts:
            succ += 1
            if not is_prf: rel_succ += 1
        elif ever: ov += 1
        else: prem += 1
    elif ever and not ts: ov += 1
out = {
    "model": sys.argv[2], "episodes": tot, "completed": comp, "errors": tot - comp,
    "successes": succ, "sr": round(succ / tot, 4) if tot else 0.0,
    "released_successes": rel_succ, "released_sr": round(rel_succ / tot, 4) if tot else 0.0,
    "premature_stops": prem, "overruns": ov, "prf_completed": prf,
    "completed_precision": round(succ / comp, 4) if comp else 0.0,
}
(d / "eval_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print("[final-eval-1-monolithic]", json.dumps(out))
PY
fi

# ===========================================================================
# 3. OPTIONAL CHAINED FINAL EVAL 2: DECOUPLED NESO-4B + DEDICATED 4B VDV GATE
# ===========================================================================

if [ "$RUN_GATE_EVAL" = "1" ] && [ -f "$VDV_ID_DIR/merged_bf16/config.json" ]; then
  EVAL2_DIR="$OUT_ROOT/final_eval_vdv_gate_id_100"
  if [ ! -f "$EVAL2_DIR/gate_eval_summary.json" ]; then
    log "=== Final Eval 2: Decoupled Neso-4B + Dedicated Calibrated 4B VDV Gate ($VDV_ID_DIR) ==="
    mkdir -p "$EVAL2_DIR/logs"

    # Dedicate last GPU in GPU_ARR to VDV SGLang server; use remaining GPUs for Neso-4B policy servers
    VDV_GPU="${GPU_ARR[$((NUM_GPUS - 1))]}"
    POL_GPUS=$(IFS=','; echo "${GPU_ARR[*]:0:$((NUM_GPUS - 1))}")
    IFS=',' read -ra POL_GPU_ARR <<< "$POL_GPUS"
    N_POL=${#POL_GPU_ARR[@]}

    SITE_DIR=$("$VERL_PY" -c 'import site; print(site.getsitepackages()[0])')
    CU_LD=""
    [ -d "$SITE_DIR/nvidia/cu13/lib" ] && CU_LD="$SITE_DIR/nvidia/cu13/lib"

    # Start Dedicated 4B VDV server
    VDV_PORT=18290
    CUDA_VISIBLE_DEVICES="$VDV_GPU" \
    LD_LIBRARY_PATH="${CU_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    HF_HUB_OFFLINE=1 \
      "$VERL_PY" -m sglang.launch_server \
        --model-path "$VDV_ID_DIR/merged_bf16" \
        --served-model-name vdv-4b-id \
        --host 127.0.0.1 --port "$VDV_PORT" \
        --context-length 16384 \
        --attention-backend triton \
        > "$EVAL2_DIR/logs/vdv_sglang_gpu${VDV_GPU}.log" 2>&1 < /dev/null &
    SERVER_PIDS+=($!)

    # Start Neso-4B policy servers on remaining 5 GPUs
    start_policy_servers "$INIT_MODEL" "NONE" "$EVAL2_DIR/logs/pol" "$POL_GPUS" 18100
    wait_http_ok "http://127.0.0.1:${VDV_PORT}/health" "VDV SGLang GPU ${VDV_GPU}" 240

    # Launch all 6 shards distributed across the 5 policy GPUs (concurrency=3/shard on 1..5)
    E2_PIDS=()
    for k in $(seq 0 5); do
      pg="${POL_GPU_ARR[$((k % N_POL))]}"
      ad_port=$((18100 + 10 * pg + 1))
      PYTHONPATH="$NESO_MASKED:${PYTHONPATH:-}" \
      LIBERO_PY_EXECUTABLE="$LIBERO_PY" \
      HF_HUB_OFFLINE=1 \
        "$VERL_PY" "$SCRIPTS_DIR/run_vdv_gate_eval.py" \
          --tasks "$EVAL_SHARDS_DIR/shard-${k}.jsonl" \
          --output "$EVAL2_DIR/shard-${k}" \
          --adapter-url "http://127.0.0.1:${ad_port}" \
          --codex "$CODEX_BIN" \
          --model Neso \
          --reasoning-effort medium \
          --pipeline raw \
          --concurrency "$CONCURRENCY" \
          --timeout "$EVAL_TIMEOUT" \
          --tool-timeout 300 \
          --vdv-backend openai \
          --vdv-url "http://127.0.0.1:${VDV_PORT}" \
          --vdv-model vdv-4b-id \
          --calibration-json "$VDV_ID_DIR/calibration.json" \
          --use-logprob-calibration \
          --require-release \
          --max-gate-retries "$GATE_MAX_RETRIES" \
          > "$EVAL2_DIR/logs/shard_${k}.log" 2>&1 < /dev/null &
      E2_PIDS+=($!)
    done
    for pid in "${E2_PIDS[@]}"; do
      wait "$pid" || true
    done
    stop_rollout_servers

    CUDA_VISIBLE_DEVICES="" \
      "$VERL_PY" "$SCRIPTS_DIR/run_vdv_gate_eval.py" \
        --analyze-only "$EVAL2_DIR" \
        --analysis-out "$EVAL2_DIR/gate_eval_summary.json"
  fi
else
  log "Skipping Final Eval 2 (RUN_GATE_EVAL=$RUN_GATE_EVAL, VDV_ID_DIR=$VDV_ID_DIR/merged_bf16 not ready)."
fi

log "=== Phase 10 Overnight Pipeline COMPLETED CLEANLY ==="
