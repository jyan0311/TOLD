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

# Hugging Face cache
HF_CACHE_DIR=${HF_CACHE_DIR:-"${REPO_ROOT}/.cache/huggingface"}
export HF_HOME=${HF_CACHE_DIR}
export HF_DATASETS_CACHE=${HF_CACHE_DIR}/datasets
export HUGGINGFACE_HUB_CACHE=${HF_CACHE_DIR}/hub

# -----------------------------------------------------------------------------
# GAD-style Black-Box On-Policy Distillation on UltraFeedback (chat)
#
# Stage 0: download + normalize ultrafeedback (prompt/chosen -> prompt/target)
# Stage 1: optional SFT warmup
# Stage 2: online IGD distillation (`algorithm.loss_type=igd_distill`)
# -----------------------------------------------------------------------------

VISIBLE_DEVICES=${1:-"0"}
TRAIN_FILE=${2:-${TRAIN_FILE:-"data/ultrafeedback_b1/b1_train_chosen_10000.parquet"}}
VAL_FILE=${3:-${VAL_FILE:-"data/ultrafeedback_b1/b1_val_chosen_512.parquet"}}
MODEL_PATH=${4:-${MODEL_PATH:-"Qwen/Qwen2.5-1.5B"}}
TOKENIZER_PATH=${TOKENIZER_PATH:-$(resolve_tokenizer_path "${MODEL_PATH}")}
ACTOR_MODEL_EXTRA_ARGS=()
if [[ "${TOKENIZER_PATH}" != "${MODEL_PATH}" ]]; then
  ACTOR_MODEL_EXTRA_ARGS+=(actor_rollout_ref.model.tokenizer_path="${TOKENIZER_PATH}")
  echo "[config] model.path=${MODEL_PATH} actor_rollout_ref.model.tokenizer_path=${TOKENIZER_PATH}"
fi

# --- Core algorithm knobs ---
BETA=${BETA:-0.1}
IGD_LAMBDA_P=${IGD_LAMBDA_P:-0.3}
PEARSON_C=${PEARSON_C:-0.3}
PEARSON_CLIP=${PEARSON_CLIP:-3.0}
IGD_LOSS_FORM=${IGD_LOSS_FORM:-alpha_div}
LR=${LR:-5e-6}

DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
REF_SYNC_FREQ=${REF_SYNC_FREQ:-0}

ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-0.7}
ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-0.95}

MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-512}
MAX_RESP_LEN=${MAX_RESP_LEN:-2048}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
PPO_MICRO_BATCH=${PPO_MICRO_BATCH:-4}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-3}
TOTAL_STEPS=${TOTAL_STEPS:-}
SAVE_FREQ=${SAVE_FREQ:-20}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.4}
ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + MAX_RESP_LEN))}

# --- SFT warmup knobs ---
SFT_WARMUP_EPOCHS=${SFT_WARMUP_EPOCHS:-1}
SFT_WARMUP_LR=${SFT_WARMUP_LR:-1e-5}
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-200}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-1}
SFT_MAX_LENGTH=${SFT_MAX_LENGTH:-4096}
SFT_MAX_TOKEN_LEN_PER_GPU=${SFT_MAX_TOKEN_LEN_PER_GPU:-4096}
SFT_TRAIN_BATCH_SIZE=${SFT_TRAIN_BATCH_SIZE:-16}
SFT_MICRO_BATCH_SIZE=${SFT_MICRO_BATCH_SIZE:-4}
DATA_CACHE_DIR=${DATA_CACHE_DIR:-data/gad_ultrafeedback}

WANDB_PROJECT=${WANDB_PROJECT:-GAD_ultrafeedback}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-gad_ultrafeedback_b${BETA}_lp${IGD_LAMBDA_P}_${IGD_LOSS_FORM}}

SAVE_ROOT=${SAVE_ROOT:-${GAD_SAVE_ROOT}}
CKPT_ROOT=${CKPT_ROOT:-${SAVE_ROOT}/checkpoints/${WANDB_PROJECT}/${EXPERIMENT_NAME}}
LOG_ROOT=${LOG_ROOT:-${SAVE_ROOT}/logs}
mkdir -p "${LOG_ROOT}" "${CKPT_ROOT}" "${DATA_CACHE_DIR}" "${HF_DATASETS_CACHE}" "${HUGGINGFACE_HUB_CACHE}"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"

N_GPUS_PER_NODE=$(python3 - <<'PY'
import torch
print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
)
if [[ -z "${N_GPUS_PER_NODE}" || "${N_GPUS_PER_NODE}" -le 0 ]]; then
  N_GPUS_PER_NODE=$(awk -F',' '{print NF}' <<<"${VISIBLE_DEVICES}")
fi

python3 - <<'PY'
import importlib.util
import sys

missing = [pkg for pkg in ("hydra", "ray") if importlib.util.find_spec(pkg) is None]
if missing:
    print(f"[preflight] ERROR: missing packages in {sys.executable}: {missing}", file=sys.stderr)
    print("[preflight] Training must use verl_high, not verl_eval.", file=sys.stderr)
    sys.exit(1)
print(f"[preflight] python={sys.executable}")
PY

# -----------------------------------------------------------------------------
# Stage 0: download + normalize UltraFeedback
# -----------------------------------------------------------------------------
RAW_TRAIN_FILE="${TRAIN_FILE}"
RAW_VAL_FILE="${VAL_FILE}"

if [[ "${TRAIN_FILE}" =~ ^https?:// ]]; then
  LOCAL_TRAIN_RAW="${DATA_CACHE_DIR}/ultrafeedback_train_raw.parquet"
  if [[ ! -f "${LOCAL_TRAIN_RAW}" ]]; then
    python3 - <<PY "${TRAIN_FILE}" "${LOCAL_TRAIN_RAW}"
import sys, urllib.request, os
url, dst = sys.argv[1], sys.argv[2]
os.makedirs(os.path.dirname(dst), exist_ok=True)
urllib.request.urlretrieve(url, dst)
print(f"downloaded {url} -> {dst}")
PY
  fi
  RAW_TRAIN_FILE="${LOCAL_TRAIN_RAW}"
fi

if [[ "${VAL_FILE}" =~ ^https?:// ]]; then
  LOCAL_VAL_RAW="${DATA_CACHE_DIR}/ultrafeedback_val_raw.parquet"
  if [[ ! -f "${LOCAL_VAL_RAW}" ]]; then
    python3 - <<PY "${VAL_FILE}" "${LOCAL_VAL_RAW}"
import sys, urllib.request, os
url, dst = sys.argv[1], sys.argv[2]
os.makedirs(os.path.dirname(dst), exist_ok=True)
urllib.request.urlretrieve(url, dst)
print(f"downloaded {url} -> {dst}")
PY
  fi
  RAW_VAL_FILE="${LOCAL_VAL_RAW}"
fi

NORM_TRAIN_FILE="${DATA_CACHE_DIR}/ultrafeedback_train_normalized.parquet"
NORM_VAL_FILE="${DATA_CACHE_DIR}/ultrafeedback_val_normalized.parquet"

NORMALIZE_PY=$(cat <<'PYEOF'
import sys, os, pandas as pd
in_path, out_path = sys.argv[1], sys.argv[2]
df = pd.read_parquet(in_path)

def extract_assistant(chosen):
    if isinstance(chosen, list):
        for m in chosen:
            if isinstance(m, dict) and m.get("role") == "assistant":
                return str(m.get("content", ""))
    return str(chosen)

if "prompt" not in df.columns:
    raise KeyError("Expected 'prompt' column")

if "target" in df.columns:
    df["target"] = df["target"].astype(str)
elif "chosen" in df.columns:
    df["target"] = [extract_assistant(c) for c in df["chosen"]]
else:
    raise KeyError("Expected either 'target' or 'chosen' column")

df = df[["prompt", "target"]].copy()
df = df[df["target"].str.strip().astype(bool)].reset_index(drop=True)
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_parquet(out_path, index=False)
print(f"normalized {len(df)} rows -> {out_path}")
PYEOF
)

if [[ ! -f "${NORM_TRAIN_FILE}" ]]; then
  python3 -c "${NORMALIZE_PY}" "${RAW_TRAIN_FILE}" "${NORM_TRAIN_FILE}"
fi
if [[ ! -f "${NORM_VAL_FILE}" ]]; then
  python3 -c "${NORMALIZE_PY}" "${RAW_VAL_FILE}" "${NORM_VAL_FILE}"
fi

TRAIN_FILE="${NORM_TRAIN_FILE}"
VAL_FILE="${NORM_VAL_FILE}"

if [[ -z "${TOTAL_STEPS}" ]]; then
  train_rows=$(python3 - <<'PY' "${TRAIN_FILE}"
import pandas as pd
import sys
print(len(pd.read_parquet(sys.argv[1])))
PY
)
  TOTAL_STEPS=$(( (train_rows * TRAIN_EPOCHS + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
fi
echo "[config] TRAIN_EPOCHS=${TRAIN_EPOCHS} TOTAL_STEPS=${TOTAL_STEPS} rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN} rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}"

# -----------------------------------------------------------------------------
# Stage 1: optional SFT warmup
# -----------------------------------------------------------------------------
if [[ "${SFT_WARMUP_EPOCHS}" != "0" ]]; then
  SFT_EXP_NAME="${EXPERIMENT_NAME}_sftwarm"
  SFT_CKPT_ROOT="checkpoints/${WANDB_PROJECT}/${SFT_EXP_NAME}"
  SFT_HF_DIR="${SFT_CKPT_ROOT}/hf_merge"

  SFT_TRAIN_FILE="${TRAIN_FILE%.parquet}.sft_messages.parquet"
  SFT_VAL_FILE="${VAL_FILE%.parquet}.sft_messages.parquet"

  if [[ ! -f "${SFT_TRAIN_FILE}" ]]; then
    python3 - <<'PY' "${TRAIN_FILE}" "${SFT_TRAIN_FILE}" "prompt" "target"
import sys, pandas as pd
in_path, out_path, prompt_key, response_key = sys.argv[1:5]

def to_messages(prompt, response):
    if isinstance(prompt, list):
        messages = list(prompt)
    else:
        messages = [{"role": "user", "content": str(prompt)}]
    if isinstance(response, list) and response and isinstance(response[0], dict):
        messages.extend(response)
    else:
        messages.append({"role": "assistant", "content": str(response)})
    return messages

df = pd.read_parquet(in_path)
df["messages"] = [to_messages(p, r) for p, r in zip(df[prompt_key], df[response_key])]
df.to_parquet(out_path, index=False)
print(f"wrote {out_path} ({len(df)} rows)")
PY
  fi

  if [[ ! -f "${SFT_VAL_FILE}" ]]; then
    python3 - <<'PY' "${VAL_FILE}" "${SFT_VAL_FILE}" "prompt" "target"
import sys, pandas as pd
in_path, out_path, prompt_key, response_key = sys.argv[1:5]

def to_messages(prompt, response):
    if isinstance(prompt, list):
        messages = list(prompt)
    else:
        messages = [{"role": "user", "content": str(prompt)}]
    if isinstance(response, list) and response and isinstance(response[0], dict):
        messages.extend(response)
    else:
        messages.append({"role": "assistant", "content": str(response)})
    return messages

df = pd.read_parquet(in_path)
df["messages"] = [to_messages(p, r) for p, r in zip(df[prompt_key], df[response_key])]
df.to_parquet(out_path, index=False)
print(f"wrote {out_path} ({len(df)} rows)")
PY
  fi

  if [[ -f "${SFT_HF_DIR}/config.json" ]] && \
     ( ls "${SFT_HF_DIR}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${SFT_HF_DIR}/pytorch_model.bin" ]] ); then
    echo "[stage1] reuse merged SFT HF checkpoint at ${SFT_HF_DIR}"
  else
    torchrun --standalone --nnodes=1 --nproc-per-node=${N_GPUS_PER_NODE} \
      -m verl.trainer.sft_trainer \
      data.train_files="${SFT_TRAIN_FILE}" \
      data.val_files="${SFT_VAL_FILE}" \
      data.train_batch_size=${SFT_TRAIN_BATCH_SIZE} \
      data.micro_batch_size_per_gpu=${SFT_MICRO_BATCH_SIZE} \
      data.max_length=${SFT_MAX_LENGTH} \
      data.max_token_len_per_gpu=${SFT_MAX_TOKEN_LEN_PER_GPU} \
      data.truncation=right \
      data.messages_key=messages \
      model.path=${MODEL_PATH} \
      model.use_remove_padding=True \
      optim.lr=${SFT_WARMUP_LR} \
      trainer.logger='[console]' \
      trainer.project_name=${WANDB_PROJECT} \
      trainer.experiment_name=${SFT_EXP_NAME} \
      trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
      trainer.nnodes=1 \
      trainer.total_epochs=${SFT_WARMUP_EPOCHS} \
      trainer.save_freq=${SFT_SAVE_FREQ} \
      trainer.max_ckpt_to_keep=${SFT_MAX_CKPT} \
      trainer.resume_mode=auto \
      trainer.test_freq=-1 \
      2>&1 | tee ${SFT_EXP_NAME}.log

    LAST_STEP_DIR=$(ls -d ${SFT_CKPT_ROOT}/global_step_* 2>/dev/null | sort -V | tail -n1 || true)
    if [[ -z "${LAST_STEP_DIR}" ]]; then
      echo "[stage1] ERROR: no checkpoint produced in ${SFT_CKPT_ROOT}" >&2
      exit 1
    fi
    python3 -m verl.model_merger merge \
      --backend fsdp --local_dir "${LAST_STEP_DIR}" --target_dir "${SFT_HF_DIR}"
  fi

  MODEL_PATH="${SFT_HF_DIR}"
fi

# -----------------------------------------------------------------------------
# Stage 2: GAD-style online distillation via IGD
# -----------------------------------------------------------------------------

resolve_latest_gad_ckpt_dir() {
  local latest_file="${CKPT_ROOT}/latest_checkpointed_iteration.txt"
  local latest_step=""

  if [[ -f "${latest_file}" ]]; then
    latest_step=$(cat "${latest_file}" 2>/dev/null || true)
  fi

  if [[ -z "${latest_step}" ]]; then
    local latest_step_dir
    latest_step_dir=$(ls -d "${CKPT_ROOT}"/global_step_* 2>/dev/null | sort -V | tail -n1 || true)
    if [[ -n "${latest_step_dir}" ]]; then
      latest_step="${latest_step_dir##*_}"
    fi
  fi

  if [[ -z "${latest_step}" ]]; then
    return 1
  fi

  local ckpt_dir="${CKPT_ROOT}/global_step_${latest_step}"
  if [[ ! -d "${ckpt_dir}/actor" ]]; then
    return 1
  fi

  echo "${ckpt_dir}"
}

ensure_hf_merge_from_ckpt() {
  local ckpt_dir="$1"
  local actor_dir="${ckpt_dir}/actor"
  local merged_dir="${actor_dir}/hf_merge"
  if [[ -f "${merged_dir}/config.json" ]] && \
     ( ls "${merged_dir}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${merged_dir}/pytorch_model.bin" ]] ); then
    echo "${merged_dir}"
    return 0
  fi

  echo "[resume] hf_merge missing, merging ${actor_dir} -> ${merged_dir}" >&2
  python3 -m verl.model_merger merge \
    --backend fsdp --local_dir "${actor_dir}" --target_dir "${merged_dir}" >&2

  if [[ -f "${merged_dir}/config.json" ]] && \
     ( ls "${merged_dir}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${merged_dir}/pytorch_model.bin" ]] ); then
    echo "${merged_dir}"
    return 0
  fi

  return 1
}

RESUME_MODE="auto"
RESUME_FROM=""
if LATEST_CKPT_DIR=$(resolve_latest_gad_ckpt_dir); then
  RESUME_MODE="resume_path"
  RESUME_FROM="${LATEST_CKPT_DIR}"
  MODEL_PATH=$(ensure_hf_merge_from_ckpt "${LATEST_CKPT_DIR}")
  echo "[resume] continue from ${RESUME_FROM}"
  echo "[resume] actor model path ${MODEL_PATH}"
fi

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
  data.seed=42 \
  actor_rollout_ref.model.path=${MODEL_PATH} \
  "${ACTOR_MODEL_EXTRA_ARGS[@]}" \
  actor_rollout_ref.model.use_remove_padding=True \
  +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2 \
  actor_rollout_ref.actor.optim.lr=${LR} \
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
  actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE} \
  actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P} \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${PPO_MICRO_BATCH} \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${PPO_MICRO_BATCH} \
  actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
  algorithm.spin_beta=${BETA} \
  algorithm.spin_loss_type=sigmoid \
  algorithm.loss_type=igd_distill \
  +algorithm.igd_loss_form=${IGD_LOSS_FORM} \
  +algorithm.igd_lambda_pearson=${IGD_LAMBDA_P} \
  +algorithm.igd_pearson_c=${PEARSON_C} \
  +algorithm.igd_pearson_clip=${PEARSON_CLIP} \
  algorithm.ref_sync_freq=${REF_SYNC_FREQ} \
  algorithm.disable_ref_sync=${DISABLE_REF_SYNC} \
  reward_model.enable=false \
  trainer.logger=[console,wandb] \
  trainer.resume_mode=${RESUME_MODE} \
  ${RESUME_FROM:+trainer.resume_from_path=${RESUME_FROM}} \
  trainer.project_name=${WANDB_PROJECT} \
  trainer.experiment_name=${EXPERIMENT_NAME} \
  trainer.default_local_dir=${CKPT_ROOT} \
  trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
  trainer.nnodes=1 \
  trainer.total_epochs=${TRAIN_EPOCHS} \
  trainer.total_training_steps=${TOTAL_STEPS} \
  trainer.save_freq=${SAVE_FREQ} \
  trainer.test_freq=-1 \
  +trainer.log_freq=1 \
  +trainer.sample_save_freq=${SAVE_FREQ} \
  +trainer.sample_save_count=8 \
  trainer.val_before_train=False \
  2>&1 | tee "${LOG_ROOT}/${EXPERIMENT_NAME}.log"
