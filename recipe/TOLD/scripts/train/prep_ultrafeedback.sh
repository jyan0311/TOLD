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
fi

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}

# =========================================================================
# B1 Chat baseline (single-GPU friendly): UltraFeedback chosen + official SFT
#
# Data:
#   HuggingFaceH4/ultrafeedback_binarized
#   - train split: chosen only, sample TRAIN_SIZE rows (default 10k)
#   - val split: chosen only, sample VAL_SIZE rows (default 512)
#
# Key defaults (as requested):
#   model: Qwen2.5-1.5B-Instruct
#   max_sft_len: 4096
#   train_batch_size: 256
#   micro_batch_size_per_gpu: 4
#   lr: 5e-6, cosine decay
#   bf16, seed=42
#   official trainer: verl.trainer.sft_trainer
# =========================================================================

VISIBLE_DEVICES=${1:-"0"}
MODEL_PATH=${2:-${MODEL_PATH:-"Qwen/Qwen2.5-1.5B-Instruct"}}
TOKENIZER_PATH=${TOKENIZER_PATH:-$(resolve_tokenizer_path "${MODEL_PATH}")}
SFT_MODEL_EXTRA_ARGS=()
if [[ "${TOKENIZER_PATH}" != "${MODEL_PATH}" ]]; then
  SFT_MODEL_EXTRA_ARGS+=(model.tokenizer_path="${TOKENIZER_PATH}")
  echo "[config] model.path=${MODEL_PATH} model.tokenizer_path=${TOKENIZER_PATH}"
fi

HF_DATASET=${HF_DATASET:-"HuggingFaceH4/ultrafeedback_binarized"}
HF_DATASET_CONFIG=${HF_DATASET_CONFIG:-"default"}
TRAIN_SPLIT=${TRAIN_SPLIT:-"train_prefs"}
VAL_SPLIT=${VAL_SPLIT:-"test_prefs"}
TRAIN_SIZE=${TRAIN_SIZE:-10000}
VAL_SIZE=${VAL_SIZE:-512}
SEED=${SEED:-42}

DATA_CACHE_DIR=${DATA_CACHE_DIR:-"data/ultrafeedback_b1"}
mkdir -p "${DATA_CACHE_DIR}"
TRAIN_FILE=${TRAIN_FILE:-"${DATA_CACHE_DIR}/b1_train_chosen_${TRAIN_SIZE}.parquet"}
VAL_FILE=${VAL_FILE:-"${DATA_CACHE_DIR}/b1_val_chosen_${VAL_SIZE}.parquet"}

EXPERIMENT_NAME=${EXPERIMENT_NAME:-"B1_chat_sft_ultrafeedback"}
WANDB_PROJECT=${WANDB_PROJECT:-"TOLD_B1_CHAT"}

# SFT knobs
SFT_EPOCHS=${SFT_EPOCHS:-3}
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-500}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-5}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-256}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-4}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
MAX_RESP_LEN=${MAX_RESP_LEN:-3072}
MAX_SFT_LENGTH=${MAX_SFT_LENGTH:-$((MAX_PROMPT_LEN + MAX_RESP_LEN))}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-32768}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-"You are a helpful assistant."}
LR=${LR:-5e-6}
ENABLE_WANDB=${ENABLE_WANDB:-auto}

# Runtime / precision
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-max_split_size_mb:256}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:256}

# Hugging Face cache directories (default to current working directory)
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
import torch
import verl.trainer.sft_trainer  # noqa: F401

print(f"[preflight] torch={torch.__version__} cuda={torch.version.cuda}")
print(f"[preflight] cuda_available={torch.cuda.is_available()} num_gpus={torch.cuda.device_count()}")
PY
}

prepare_ultrafeedback() {
  local train_out="$1"
  local val_out="$2"

  if [[ -f "${train_out}" && -f "${val_out}" ]]; then
    echo "[data] Reusing prepared files: ${train_out}, ${val_out}"
    return
  fi

  python3 - <<'PY' "${HF_DATASET}" "${HF_DATASET_CONFIG}" "${TRAIN_SPLIT}" "${VAL_SPLIT}" "${TRAIN_SIZE}" "${VAL_SIZE}" "${SEED}" "${train_out}" "${val_out}"
import os
import random
import sys
import pandas as pd
from datasets import load_dataset

hf_dataset, hf_config, train_split, val_split, train_size, val_size, seed, train_out, val_out = sys.argv[1:]
train_size = int(train_size)
val_size = int(val_size)
seed = int(seed)


def load_split(name: str):
    # Try provided split first, then common fallbacks.
    tried = []
    for split in [name, "train_prefs", "test_prefs", "train", "test"]:
        if split in tried:
            continue
        tried.append(split)
        try:
            return load_dataset(hf_dataset, hf_config, split=split)
        except Exception:
            continue
    raise RuntimeError(f"Failed to load split from {hf_dataset}/{hf_config}. Tried: {tried}")


def normalize_prompt(x):
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, list):
        # If list of messages, prefer last user turn.
        for m in reversed(x):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content", "")).strip()
        return "\n".join(str(m.get("content", "")) for m in x if isinstance(m, dict)).strip()
    return str(x).strip()


def extract_chosen_target(chosen):
    if isinstance(chosen, list):
        for m in chosen:
            if isinstance(m, dict) and m.get("role") == "assistant":
                return str(m.get("content", "")).strip()
    return str(chosen).strip()


def to_df(ds):
    records = []
    for row in ds:
        prompt = normalize_prompt(row.get("prompt", ""))
        target = extract_chosen_target(row.get("chosen", ""))
        if prompt and target:
            records.append({"prompt": prompt, "target": target})
    return pd.DataFrame(records)

rng = random.Random(seed)

train_ds = load_split(train_split)
val_ds = load_split(val_split)

train_df = to_df(train_ds)
val_df = to_df(val_ds)

if train_size <= 0 or train_size >= len(train_df):
    train_size = len(train_df)

train_idx = list(range(len(train_df)))
rng.shuffle(train_idx)
train_df = train_df.iloc[train_idx[:train_size]].reset_index(drop=True)

if val_size <= 0 or val_size >= len(val_df):
    val_size = len(val_df)

if len(val_df) >= val_size:
    val_idx = list(range(len(val_df)))
    rng.shuffle(val_idx)
    val_df = val_df.iloc[val_idx[:val_size]].reset_index(drop=True)
else:
    # fallback: sample from remaining train pool if val split too small
    remain = train_df.iloc[val_size:].reset_index(drop=True)
    if len(remain) < val_size:
        val_size = min(val_size, len(remain))
    val_idx = list(range(len(remain)))
    rng.shuffle(val_idx)
    val_df = remain.iloc[val_idx[:val_size]].reset_index(drop=True)

os.makedirs(os.path.dirname(train_out), exist_ok=True)
os.makedirs(os.path.dirname(val_out), exist_ok=True)
train_df.to_parquet(train_out, index=False)
val_df.to_parquet(val_out, index=False)

print(f"[data] train -> {train_out} rows={len(train_df)}")
print(f"[data] val   -> {val_out} rows={len(val_df)}")
print(f"[data] sample prompt: {train_df['prompt'].iloc[0][:120]}")
print(f"[data] sample target: {train_df['target'].iloc[0][:120]}")
PY
}

to_sft_messages() {
  local input_file="$1"
  local output_file="$2"

  if [[ -f "${output_file}" ]]; then
    echo "[data] Reusing SFT messages file: ${output_file}"
    return
  fi

  python3 - <<'PY' "${input_file}" "${output_file}" "${SYSTEM_PROMPT}"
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
print(f"[data] sft messages -> {out_path} rows={len(df)}")
PY
}

run_sft() {
  local train_messages_file="$1"
  local val_messages_file="$2"
  local trainer_logger="[console]"

  case "${ENABLE_WANDB}" in
    1|true|TRUE|yes|YES)
      trainer_logger="[console,wandb]"
      ;;
    0|false|FALSE|no|NO)
      trainer_logger="[console]"
      ;;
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

  echo "[config] TRAINER_LOGGER=${trainer_logger} ENABLE_WANDB=${ENABLE_WANDB} WANDB_MODE=${WANDB_MODE:-unset}"

  torchrun --standalone --nnodes=1 --nproc-per-node=${N_GPUS_PER_NODE} \
    -m verl.trainer.sft_trainer \
    data.train_files="${train_messages_file}" \
    data.val_files="${val_messages_file}" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.micro_batch_size_per_gpu=${MICRO_BATCH_SIZE} \
    data.max_length=${MAX_SFT_LENGTH} \
    data.max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU} \
    data.truncation=right \
    data.messages_key=messages \
    model.path=${MODEL_PATH} \
    "${SFT_MODEL_EXTRA_ARGS[@]}" \
    model.use_remove_padding=True \
    engine.model_dtype=bf16 \
    +model.override_config.attn_implementation=flash_attention_2 \
    optim.lr=${LR} \
    optim.lr_scheduler_type=cosine \
    optim.min_lr_ratio=0.1 \
    trainer.logger="${trainer_logger}" \
    trainer.project_name=${WANDB_PROJECT} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.total_epochs=${SFT_EPOCHS} \
    trainer.save_freq=${SFT_SAVE_FREQ} \
    trainer.max_ckpt_to_keep=${SFT_MAX_CKPT} \
    trainer.resume_mode=auto \
    trainer.test_freq=-1 \
    2>&1 | tee "${EXPERIMENT_NAME}_sft.log"
}

preflight_runtime

prepare_ultrafeedback "${TRAIN_FILE}" "${VAL_FILE}"

TRAIN_SFT_FILE="${TRAIN_FILE%.parquet}.messages.parquet"
VAL_SFT_FILE="${VAL_FILE%.parquet}.messages.parquet"
to_sft_messages "${TRAIN_FILE}" "${TRAIN_SFT_FILE}"
to_sft_messages "${VAL_FILE}" "${VAL_SFT_FILE}"

echo "[config] MODEL_PATH=${MODEL_PATH}"
echo "[config] TRAIN_FILE=${TRAIN_FILE}"
echo "[config] VAL_FILE=${VAL_FILE}"
echo "[config] TRAIN_SFT_FILE=${TRAIN_SFT_FILE}"
echo "[config] VAL_SFT_FILE=${VAL_SFT_FILE}"
echo "[config] HF_HOME=${HF_HOME}"
echo "[config] SFT_EPOCHS=${SFT_EPOCHS} TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE} MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE}"
echo "[config] MAX_SFT_LENGTH=${MAX_SFT_LENGTH} MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU}"

echo "[run] official verl SFT trainer"
run_sft "${TRAIN_SFT_FILE}" "${VAL_SFT_FILE}"

echo "[done] SFT complete: ${EXPERIMENT_NAME}"
