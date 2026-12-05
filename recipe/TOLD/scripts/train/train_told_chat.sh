#!/usr/bin/env bash
set -euo pipefail
set -x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOLD_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd -- "${TOLD_ROOT}/../.." && pwd)"
cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh"
  activate_train_env
fi

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}

# =========================================================================
# B4 Chat TOLD (IGD-STN, SFT + L_BT only)
#
# Goal:
#   SFT warmup → IGD-STN with fixed ref (warmup ckpt).
#
# Loss (Chat default):
#   L_total = L_SFT + L_BT
#   L_SFT = -E[log π_θ(y_T)]
#   L_BT  = -E[log σ(β(δ_w - δ_l))],  δ = clip(log π_θ - log π_ref, ±C)
#
# Active knobs: beta=5.0, delta_clip=3.0, STN neg sampling (tau=1.0, top_p=0.9, k_max=256)
# =========================================================================

VISIBLE_DEVICES=${1:-"0"}
MODEL_PATH=${2:-${MODEL_PATH:-"Qwen/Qwen2.5-1.5B-Instruct"}}
TOKENIZER_PATH=${TOKENIZER_PATH:-$(resolve_tokenizer_path "${MODEL_PATH}")}
SFT_MODEL_EXTRA_ARGS=()
ACTOR_MODEL_EXTRA_ARGS=()
if [[ "${TOKENIZER_PATH}" != "${MODEL_PATH}" ]]; then
  SFT_MODEL_EXTRA_ARGS+=(model.tokenizer_path="${TOKENIZER_PATH}")
  ACTOR_MODEL_EXTRA_ARGS+=(actor_rollout_ref.model.tokenizer_path="${TOKENIZER_PATH}")
  echo "[config] model.path=${MODEL_PATH} tokenizer.path=${TOKENIZER_PATH}"
fi

# Data source (reuse B1 10K/512 parquet directly by default)
TRAIN_SIZE=${TRAIN_SIZE:-10000}
VAL_SIZE=${VAL_SIZE:-512}
SEED=${SEED:-42}
DATA_CACHE_DIR=${DATA_CACHE_DIR:-"data/ultrafeedback_b1"}
TRAIN_FILE=${TRAIN_FILE:-"${DATA_CACHE_DIR}/b1_train_chosen_${TRAIN_SIZE}.parquet"}
VAL_FILE=${VAL_FILE:-"${DATA_CACHE_DIR}/b1_val_chosen_${VAL_SIZE}.parquet"}

# SFT warmup (match B1 defaults, but run only 1 epoch)
SFT_WARMUP_EPOCHS=${SFT_WARMUP_EPOCHS:-1}
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-500}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-5}
SFT_TRAIN_BATCH_SIZE=${SFT_TRAIN_BATCH_SIZE:-256}
SFT_MICRO_BATCH_SIZE=${SFT_MICRO_BATCH_SIZE:-4}
SFT_MAX_PROMPT_LEN=${SFT_MAX_PROMPT_LEN:-1024}
SFT_MAX_RESP_LEN=${SFT_MAX_RESP_LEN:-3072}
SFT_MAX_LENGTH=${SFT_MAX_LENGTH:-$((SFT_MAX_PROMPT_LEN + SFT_MAX_RESP_LEN))}
SFT_MAX_TOKEN_LEN_PER_GPU=${SFT_MAX_TOKEN_LEN_PER_GPU:-32768}
SFT_LR=${SFT_LR:-5e-6}
SFT_SYSTEM_PROMPT=${SFT_SYSTEM_PROMPT:-"You are a helpful assistant."}

# Runtime/tracking
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"B_chat_igdstn"}
WANDB_PROJECT=${WANDB_PROJECT:-"TOLD_CHAT"}
ENABLE_WANDB=${ENABLE_WANDB:-auto}

# TOLD loss knobs (SFT + L_BT)
BETA=${BETA:-0.1}
DELTA_CLIP=${DELTA_CLIP:-3.0}
DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}

STN_NEG_TEMP=${STN_NEG_TEMP:-1.0}
STN_NEG_TOP_P=${STN_NEG_TOP_P:-0.9}
STN_NEG_TOP_K_CAP=${STN_NEG_TOP_K_CAP:-256}

# Sequence/batch/optimizer
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
MAX_RESP_LEN=${MAX_RESP_LEN:-3072}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
PPO_MICRO_BATCH=${PPO_MICRO_BATCH:-4}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-3}

ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.4}
ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + MAX_RESP_LEN))}

LR=${LR:-5e-6}
OPT_BETAS=${OPT_BETAS:-"[0.9,0.95]"}
OPT_WEIGHT_DECAY=${OPT_WEIGHT_DECAY:-0.0}
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-100}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-cosine}
MIN_LR_RATIO=${MIN_LR_RATIO:-0.0}

# Mechanism snapshot/checkpoint behavior
MECH_SNAPSHOT_FREQ=${MECH_SNAPSHOT_FREQ:-50}
MECH_SAVE_FREQ=${MECH_SAVE_FREQ:-50}
ASYNC_EVAL_FREQ=${ASYNC_EVAL_FREQ:--1}
ASYNC_EVAL_CMD=${ASYNC_EVAL_CMD:-"OUT_DIR={default_local_dir}/metrics/async_eval_outputs RUN_ALPACA=0 RUN_ARENA=1 RUN_MT=1 bash recipe/TOLD/scripts/eval/eval_chat.sh {ckpt_dir}/actor step{step} && cp {default_local_dir}/metrics/async_eval_outputs/summary_step{step}.json {default_local_dir}/metrics/async_eval_step{step}.json"}
SAVE_FREQ=${SAVE_FREQ:-20}
CONTINUOUS_TRAINING=${CONTINUOUS_TRAINING:-1}
MILESTONES=${MILESTONES:-"400 800 1200 1600 2000"}

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-max_split_size_mb:256}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:256}
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}
unset PYTHONPATH || true

WORK_DIR=${WORK_DIR:-"$(pwd)"}
export HF_HOME=${HF_HOME:-"${WORK_DIR}/.cache/huggingface"}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-"${HF_HOME}/datasets"}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-"${HF_HOME}/transformers"}
export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-"${HF_HOME}/hub"}
mkdir -p "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${HUGGINGFACE_HUB_CACHE}"

N_GPUS_PER_NODE=$(python3 - <<'PY'
import torch
print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
)
if [[ -z "${N_GPUS_PER_NODE}" || "${N_GPUS_PER_NODE}" -le 0 ]]; then
  N_GPUS_PER_NODE=$(awk -F',' '{print NF}' <<<"${VISIBLE_DEVICES}")
fi

preflight_runtime() {
  python3 - <<'PY'
import importlib.util
import sys
import torch

missing = [pkg for pkg in ("hydra", "ray") if importlib.util.find_spec(pkg) is None]
if missing:
    print(f"[preflight] ERROR: missing packages in {sys.executable}: {missing}", file=sys.stderr)
    print("[preflight] Training must use verl_high, not verl_eval.", file=sys.stderr)
    sys.exit(1)

import recipe.TOLD.main  # noqa: F401

print(f"[preflight] python={sys.executable}")
print(f"[preflight] torch={torch.__version__} cuda={torch.version.cuda}")
print(f"[preflight] cuda_available={torch.cuda.is_available()} num_gpus={torch.cuda.device_count()}")
PY
}

prepare_chat_data() {
  local train_out="$1"
  local val_out="$2"

  if [[ -f "${train_out}" && -f "${val_out}" ]]; then
    echo "[data] Reusing B1 data files: ${train_out}, ${val_out}"
    return
  fi

  echo "[data] ERROR: expected B1 prepared files not found." >&2
  echo "[data] missing train: ${train_out}" >&2
  echo "[data] missing val:   ${val_out}" >&2
  echo "[data] Please run B1 first, or override TRAIN_FILE / VAL_FILE." >&2
  exit 1
}

to_sft_messages() {
  local input_file="$1"
  local output_file="$2"

  if [[ -f "${output_file}" ]]; then
    echo "[warmup] Reusing SFT messages file: ${output_file}"
    return
  fi

  python3 - <<'PY' "${input_file}" "${output_file}" "${SFT_SYSTEM_PROMPT}"
import sys
import pandas as pd

in_path, out_path, system_prompt = sys.argv[1:4]

def build_messages(prompt, response):
    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": str(prompt)})
    messages.append({"role": "assistant", "content": str(response)})
    return messages

df = pd.read_parquet(in_path)
df["messages"] = [build_messages(p, r) for p, r in zip(df["prompt"], df["target"])]
df.to_parquet(out_path, index=False)
print(f"[warmup] sft messages -> {out_path} rows={len(df)}")
PY
}

run_sft_warmup() {
  local sft_train_file="$1"
  local sft_val_file="$2"
  local sft_exp_name="${EXPERIMENT_NAME}_warmup"
  local sft_ckpt_root="checkpoints/${WANDB_PROJECT}/${sft_exp_name}"
  local sft_hf_dir="${sft_ckpt_root}/hf_merge"

  if [[ -f "${sft_hf_dir}/config.json" ]] && \
     ( ls "${sft_hf_dir}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${sft_hf_dir}/pytorch_model.bin" ]] ); then
    echo "[warmup] Reusing merged warmup model: ${sft_hf_dir}" >&2
    echo "${sft_hf_dir}"
    return
  fi

  if [[ "${SFT_WARMUP_EPOCHS}" == "0" ]]; then
    echo "[warmup] SFT_WARMUP_EPOCHS=0, skip warmup." >&2
    echo "${MODEL_PATH}"
    return
  fi

  local trainer_logger="[console]"
  case "${ENABLE_WANDB}" in
    1|true|TRUE|yes|YES) trainer_logger="[console,wandb]" ;;
    auto|AUTO|"")
      if [[ -n "${WANDB_API_KEY:-}" || "${WANDB_MODE:-}" == "offline" ]]; then
        trainer_logger="[console,wandb]"
      fi
      ;;
  esac

  echo "[warmup] running ${SFT_WARMUP_EPOCHS} epoch(s) SFT warmup from ${MODEL_PATH}" >&2
  torchrun --standalone --nnodes=1 --nproc-per-node=${N_GPUS_PER_NODE} \
    -m verl.trainer.sft_trainer \
    data.train_files="${sft_train_file}" \
    data.val_files="${sft_val_file}" \
    data.train_batch_size=${SFT_TRAIN_BATCH_SIZE} \
    data.micro_batch_size_per_gpu=${SFT_MICRO_BATCH_SIZE} \
    data.max_length=${SFT_MAX_LENGTH} \
    data.max_token_len_per_gpu=${SFT_MAX_TOKEN_LEN_PER_GPU} \
    data.truncation=right \
    data.messages_key=messages \
    model.path=${MODEL_PATH} \
    "${SFT_MODEL_EXTRA_ARGS[@]}" \
    model.use_remove_padding=True \
    engine.model_dtype=bf16 \
    +model.override_config.attn_implementation=flash_attention_2 \
    optim.lr=${SFT_LR} \
    optim.lr_scheduler_type=cosine \
    optim.min_lr_ratio=0.1 \
    trainer.logger="${trainer_logger}" \
    trainer.project_name=${WANDB_PROJECT} \
    trainer.experiment_name=${sft_exp_name} \
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.total_epochs=${SFT_WARMUP_EPOCHS} \
    trainer.save_freq=${SFT_SAVE_FREQ} \
    trainer.max_ckpt_to_keep=${SFT_MAX_CKPT} \
    trainer.resume_mode=auto \
    trainer.test_freq=-1 \
    2>&1 | tee "${sft_exp_name}.log" >&2

  local last_step_dir
  last_step_dir=$(ls -d "${sft_ckpt_root}"/global_step_* 2>/dev/null | sort -V | tail -n1 || true)
  if [[ -z "${last_step_dir}" ]]; then
    echo "[warmup] ERROR: no checkpoint produced in ${sft_ckpt_root}" >&2
    exit 1
  fi

  echo "[warmup] merge ${last_step_dir} -> ${sft_hf_dir}" >&2
  python3 -m verl.model_merger merge \
    --backend fsdp --local_dir "${last_step_dir}" --target_dir "${sft_hf_dir}" >&2

  if [[ ! -f "${sft_hf_dir}/config.json" ]]; then
    echo "[warmup] ERROR: merged warmup model missing config.json at ${sft_hf_dir}" >&2
    exit 1
  fi
  echo "${sft_hf_dir}"
}

resolve_latest_spin_model() {
  local ckpt_dir
  ckpt_dir=$(resolve_latest_spin_ckpt_dir) || return 1

  local actor_dir="${ckpt_dir}/actor"
  local merged_dir="${actor_dir}/hf_merge"

  if [[ -f "${merged_dir}/config.json" ]] && \
     ( ls "${merged_dir}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${merged_dir}/pytorch_model.bin" ]] ); then
    echo "${merged_dir}"
    return 0
  fi

  echo "[resume] Found existing checkpoint at ${ckpt_dir}, merging actor -> hf_merge" >&2
  python3 -m verl.model_merger merge \
    --backend fsdp --local_dir "${actor_dir}" --target_dir "${merged_dir}" >&2

  if [[ -f "${merged_dir}/config.json" ]] && \
     ( ls "${merged_dir}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${merged_dir}/pytorch_model.bin" ]] ); then
    echo "${merged_dir}"
    return 0
  fi

  return 1
}

resolve_latest_spin_ckpt_dir() {
  local spin_ckpt_root="checkpoints/${WANDB_PROJECT}/${EXPERIMENT_NAME}"
  local latest_step_file="${spin_ckpt_root}/latest_checkpointed_iteration.txt"
  local latest_step=""
  local ckpt_dir=""

  if [[ -f "${latest_step_file}" ]]; then
    latest_step=$(cat "${latest_step_file}" 2>/dev/null || true)
  fi

  if [[ -z "${latest_step}" ]]; then
    local latest_step_dir
    latest_step_dir=$(ls -d "${spin_ckpt_root}"/global_step_* 2>/dev/null | sort -V | tail -n1 || true)
    if [[ -n "${latest_step_dir}" ]]; then
      latest_step="${latest_step_dir##*_}"
    fi
  fi

  if [[ -z "${latest_step}" ]]; then
    return 1
  fi

  ckpt_dir="${spin_ckpt_root}/global_step_${latest_step}"
  if [[ ! -d "${ckpt_dir}/actor" ]]; then
    return 1
  fi

  echo "${ckpt_dir}"
}

run_spin_phase() {
  local phase_name="$1"
  local phase_total_steps="$2"
  local phase_save_freq="$3"
  local phase_model_path="$4"
  local phase_resume_ckpt_dir="${5:-}"
  local trainer_logger="[console]"
  local hydra_async_eval_cmd
  local -a resume_args

  if [[ -n "${phase_resume_ckpt_dir}" ]]; then
    resume_args=(trainer.resume_mode=resume_path "trainer.resume_from_path=${phase_resume_ckpt_dir}")
  else
    resume_args=(trainer.resume_mode=auto)
  fi

  hydra_async_eval_cmd=$(python3 - <<'PY' "${ASYNC_EVAL_CMD}"
import json
import sys

print(json.dumps(sys.argv[1]))
PY
)

  case "${ENABLE_WANDB}" in
    1|true|TRUE|yes|YES) trainer_logger="[console,wandb]" ;;
    0|false|FALSE|no|NO) trainer_logger="[console]" ;;
    auto|AUTO|"")
      if [[ -n "${WANDB_API_KEY:-}" || "${WANDB_MODE:-}" == "offline" ]]; then
        trainer_logger="[console,wandb]"
      fi
      ;;
    *)
      echo "[config] WARNING: unknown ENABLE_WANDB=${ENABLE_WANDB}, fallback to auto" >&2
      if [[ -n "${WANDB_API_KEY:-}" || "${WANDB_MODE:-}" == "offline" ]]; then
        trainer_logger="[console,wandb]"
      fi
      ;;
  esac

  echo "[phase] ${phase_name}: total_training_steps=${phase_total_steps}, save_freq=${phase_save_freq}, logger=${trainer_logger}, resume_ckpt_dir=${phase_resume_ckpt_dir:-auto}"

  python3 -u -m recipe.TOLD.main \
    data.train_files="['${TRAIN_FILE}']" \
    data.val_files="['${VAL_FILE}']" \
    data.prompt_key=prompt \
    data.response_key=target \
    data.train_batch_size=${GLOBAL_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LEN} \
    data.max_response_length=${MAX_RESP_LEN} \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=2 \
    data.truncation=error \
    data.shuffle=True \
    data.seed=${SEED} \
    actor_rollout_ref.model.path="${phase_model_path}" \
    "${ACTOR_MODEL_EXTRA_ARGS[@]}" \
    actor_rollout_ref.model.use_remove_padding=True \
    +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2 \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.optim.betas=${OPT_BETAS} \
    actor_rollout_ref.actor.optim.weight_decay=${OPT_WEIGHT_DECAY} \
    actor_rollout_ref.actor.optim.lr_scheduler_type=${LR_SCHEDULER_TYPE} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=${LR_WARMUP_STEPS} \
    actor_rollout_ref.actor.optim.min_lr_ratio=${MIN_LR_RATIO} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${GLOBAL_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH} \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.free_cache_engine=false \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${PPO_MICRO_BATCH} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${PPO_MICRO_BATCH} \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    algorithm.spin_beta=${BETA} \
    algorithm.spin_loss_type=sigmoid \
    algorithm.loss_type=told_sft_bt \
    algorithm.delta_clip=${DELTA_CLIP} \
    algorithm.disable_ref_sync=${DISABLE_REF_SYNC} \
    algorithm.ref_sync_freq=0 \
    +algorithm.stn_neg_sampling_temp=${STN_NEG_TEMP} \
    +algorithm.stn_neg_sampling_top_p=${STN_NEG_TOP_P} \
    +algorithm.stn_neg_sampling_top_k_cap=${STN_NEG_TOP_K_CAP} \
    reward_model.enable=false \
    trainer.logger=${trainer_logger} \
    "${resume_args[@]}" \
    trainer.project_name=${WANDB_PROJECT} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.total_epochs=${TRAIN_EPOCHS} \
    trainer.total_training_steps=${phase_total_steps} \
    trainer.save_freq=${phase_save_freq} \
    trainer.test_freq=-1 \
    +trainer.log_freq=1 \
    +trainer.mech_save_freq=${MECH_SAVE_FREQ} \
    +trainer.async_eval_freq=${ASYNC_EVAL_FREQ} \
    "+trainer.async_eval_cmd=${hydra_async_eval_cmd}" \
    +trainer.sample_save_freq=${MECH_SNAPSHOT_FREQ} \
    +trainer.sample_save_count=8 \
    trainer.val_before_train=False \
    2>&1 | tee "${EXPERIMENT_NAME}_${phase_name}.log"
}

preflight_runtime
prepare_chat_data "${TRAIN_FILE}" "${VAL_FILE}"

TRAIN_SFT_FILE="${TRAIN_FILE%.parquet}.messages.parquet"
VAL_SFT_FILE="${VAL_FILE%.parquet}.messages.parquet"
to_sft_messages "${TRAIN_FILE}" "${TRAIN_SFT_FILE}"
to_sft_messages "${VAL_FILE}" "${VAL_SFT_FILE}"
WARMUP_MODEL_PATH=$(run_sft_warmup "${TRAIN_SFT_FILE}" "${VAL_SFT_FILE}")

if EXISTING_SPIN_MODEL_PATH=$(resolve_latest_spin_model); then
  EXISTING_SPIN_CKPT_DIR=$(resolve_latest_spin_ckpt_dir || true)
  START_MODEL_PATH="${EXISTING_SPIN_MODEL_PATH}"
  echo "[resume] Using existing SPIN checkpoint model: ${START_MODEL_PATH}"
  if [[ -n "${EXISTING_SPIN_CKPT_DIR}" ]]; then
    echo "[resume] Will restore full trainer state from: ${EXISTING_SPIN_CKPT_DIR}"
  fi
else
  EXISTING_SPIN_CKPT_DIR=""
  START_MODEL_PATH="${WARMUP_MODEL_PATH}"
  echo "[resume] No existing SPIN checkpoint found, start from warmup/base: ${START_MODEL_PATH}"
fi

echo "[config] MODEL_PATH(base)=${MODEL_PATH}"
echo "[config] WARMUP_MODEL_PATH=${WARMUP_MODEL_PATH}"
echo "[config] TRAIN_FILE=${TRAIN_FILE}"
echo "[config] VAL_FILE=${VAL_FILE}"
echo "[config] HF_HOME=${HF_HOME}"
if [[ -z "${TOTAL_STEPS:-}" ]]; then
  # Derive total steps from epochs and effective batch.
  TOTAL_STEPS=$(( (TRAIN_SIZE * TRAIN_EPOCHS + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
fi
echo "[config] TOTAL_STEPS=${TOTAL_STEPS} SAVE_FREQ=${SAVE_FREQ} CONTINUOUS_TRAINING=${CONTINUOUS_TRAINING} MILESTONES=${MILESTONES}"
echo "[config] loss=SFT+L_BT beta=${BETA} delta_clip=${DELTA_CLIP} top_p=${STN_NEG_TOP_P} k_max=${STN_NEG_TOP_K_CAP} tau=${STN_NEG_TEMP}"
echo "[config] TRAIN_EPOCHS=${TRAIN_EPOCHS} rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN} rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}"

if [[ "${CONTINUOUS_TRAINING}" == "1" || "${CONTINUOUS_TRAINING}" == "true" || "${CONTINUOUS_TRAINING}" == "TRUE" ]]; then
  echo "[mode] continuous training: one process to TOTAL_STEPS=${TOTAL_STEPS}, save every SAVE_FREQ=${SAVE_FREQ}"
  run_spin_phase "continuous_step${TOTAL_STEPS}" "${TOTAL_STEPS}" "${SAVE_FREQ}" "${START_MODEL_PATH}" "${EXISTING_SPIN_CKPT_DIR}"
else
  echo "[mode] phased training with milestones: ${MILESTONES}"
  phase_idx=1
  PHASE_MODEL_PATH="${START_MODEL_PATH}"
  PHASE_RESUME_CKPT_DIR="${EXISTING_SPIN_CKPT_DIR}"
  for milestone in ${MILESTONES}; do
    if [[ "${milestone}" -gt "${TOTAL_STEPS}" ]]; then
      continue
    fi
    run_spin_phase "phase${phase_idx}_step${milestone}" "${milestone}" "${milestone}" "${PHASE_MODEL_PATH}" "${PHASE_RESUME_CKPT_DIR}"

    if NEXT_PHASE_MODEL_PATH=$(resolve_latest_spin_model); then
      PHASE_MODEL_PATH="${NEXT_PHASE_MODEL_PATH}"
      echo "[phase] next phase will start from: ${PHASE_MODEL_PATH}"
    fi
    PHASE_RESUME_CKPT_DIR=""

    phase_idx=$((phase_idx + 1))
  done
fi

echo "[done] B4 IGD-STN complete: ${EXPERIMENT_NAME}"
echo "[done] Checkpoints saved per SAVE_FREQ=${SAVE_FREQ} (or phased milestones when CONTINUOUS_TRAINING=0)."
