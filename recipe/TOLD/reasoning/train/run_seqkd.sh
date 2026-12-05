#!/usr/bin/env bash
set -euo pipefail
set -x
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT=${REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)}
cd "${REPO_ROOT}"

# =========================================================================
# SFT Baseline: OpenR1-Math-8192-aligned setup on OpenR1 full data
#
# Usage:
#   bash recipe/TOLD/reasoning/run_seqkd.sh "0,1"
#   bash recipe/TOLD/reasoning/run_seqkd.sh "0,1,2,3" /path/to/data
#
# This script trains a pure SFT model as the baseline comparison for IGD-STN.
# =========================================================================

VISIBLE_DEVICES=${1:-"0,1"}
TRAIN_FILE=${2:-"${OPENR1_DATA:-${HF_HOME}/datasets/wh-zhu/train_openr1_8k}"}
MODEL_PATH=${3:-${MODEL_PATH:-"Qwen/Qwen2.5-3B"}}

# --- SFT knobs ---
SFT_EPOCHS=${SFT_EPOCHS:-1}
SFT_LR=${SFT_LR:-auto}
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-500}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-5}
MAX_SFT_LENGTH=${MAX_SFT_LENGTH:-8192}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-32768}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-8}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-"Please reason step by step, and put your final answer within \\boxed{}."}
AUTO_PATCH_CHAT_TEMPLATE=${AUTO_PATCH_CHAT_TEMPLATE:-1}
CUSTOM_CHAT_TEMPLATE=${CUSTOM_CHAT_TEMPLATE:-""}

# --- wandb ---
WANDB_PROJECT=${WANDB_PROJECT:-IGD_full}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-sft_baseline_openr1_10ep}

# --- paths ---
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$PWD}
LOG_DIR=${LOG_DIR:-${ARTIFACT_ROOT}/logs}
DATA_CACHE_DIR=${DATA_CACHE_DIR:-${ARTIFACT_ROOT}/data/train_openr1_8k}

N_GPUS_PER_NODE=$(awk -F',' '{print NF}' <<<"${VISIBLE_DEVICES}")

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-max_split_size_mb:256}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:256}

resolve_model_path() {
  local input_path="$1"
  if [[ -f "${input_path}/config.json" ]]; then
    echo "${input_path}"
    return
  fi
  if [[ -d "${input_path}/snapshots" ]]; then
    local latest_snapshot
    latest_snapshot=$(ls -d "${input_path}"/snapshots/* 2>/dev/null | sort -V | tail -n1 || true)
    if [[ -n "${latest_snapshot}" && -f "${latest_snapshot}/config.json" ]]; then
      echo "${latest_snapshot}"
      return
    fi
  fi
  echo "${input_path}"
}

MODEL_PATH=$(resolve_model_path "${MODEL_PATH}")

ensure_tokenizer_chat_template() {
  local model_path="$1"
  local out_dir="$2"
  local custom_template="$3"

  python3 - <<'PY' "$model_path" "$out_dir" "$custom_template"
import json
import os
import shutil
import sys

model_path, out_dir, custom_template = sys.argv[1:4]
tok_cfg_path = os.path.join(model_path, "tokenizer_config.json")

if not os.path.isfile(tok_cfg_path):
    print(model_path)
    raise SystemExit(0)

try:
    tok_cfg = json.load(open(tok_cfg_path))
except Exception:
    print(model_path)
    raise SystemExit(0)

if tok_cfg.get("chat_template"):
    print(model_path)
    raise SystemExit(0)

default_template = """{% for message in messages %}{% if message['role'] == 'system' %}<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{{ message['content'] | trim }}<|eot_id|>{% elif message['role'] == 'user' %}<|start_header_id|>user<|end_header_id|>\n\n{{ message['content'] | trim }}<|eot_id|>{% elif message['role'] == 'assistant' %}<|start_header_id|>assistant<|end_header_id|>\n\n{{ message['content'] | trim }}<|eot_id|>{% endif %}{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"""
template = custom_template if custom_template else default_template

patched_dir = os.path.join(out_dir, "patched_tokenizer")
if os.path.exists(patched_dir):
    shutil.rmtree(patched_dir)
shutil.copytree(model_path, patched_dir)

patched_tok_cfg = os.path.join(patched_dir, "tokenizer_config.json")
tok_cfg = json.load(open(patched_tok_cfg))
tok_cfg["chat_template"] = template
with open(patched_tok_cfg, "w") as f:
    json.dump(tok_cfg, f, indent=2, ensure_ascii=False)

print(patched_dir)
PY
}

if [[ "${SFT_LR}" == "auto" ]]; then
  case "${MODEL_PATH}" in
    *Qwen2.5-1.5B*|*Qwen2.5-1.5b*) SFT_LR="1e-4" ;;
    *Qwen2.5-3B*|*Qwen2.5-3b*) SFT_LR="8e-5" ;;
    *Qwen3.5-0.8B*|*Qwen3.5-0.8b*|*Qwen3-0.8B*) SFT_LR="1e-4" ;;
    *Qwen3.5-4B*|*Qwen3.5-4b*|*Qwen3-4B*) SFT_LR="5e-5" ;;
    *Llama3.2-1B*|*Llama-3.2-1B*|*Llama3.2-1b*|*Llama-3.2-1b*) SFT_LR="8e-5" ;;
    *Llama3.2-3B*|*Llama-3.2-3B*|*Llama3.2-3b*|*Llama-3.2-3b*) SFT_LR="5e-5" ;;
    *)
      echo "[config] WARNING: unknown model family for auto lr, fallback to 8e-5: ${MODEL_PATH}" >&2
      SFT_LR="8e-5"
      ;;
  esac
fi

echo "[config] MODEL_PATH=${MODEL_PATH}"
echo "[config] SFT_LR=${SFT_LR}"
echo "[config] SYSTEM_PROMPT=${SYSTEM_PROMPT}"

mkdir -p "${DATA_CACHE_DIR}"
mkdir -p "${LOG_DIR}"

TOKENIZER_PATH="${MODEL_PATH}"
if [[ "${AUTO_PATCH_CHAT_TEMPLATE}" == "1" ]]; then
  TOKENIZER_PATCH_ROOT="${DATA_CACHE_DIR}/tokenizer_patch/${EXPERIMENT_NAME}"
  mkdir -p "${TOKENIZER_PATCH_ROOT}"
  TOKENIZER_PATH="$(ensure_tokenizer_chat_template "${MODEL_PATH}" "${TOKENIZER_PATCH_ROOT}" "${CUSTOM_CHAT_TEMPLATE}")"
fi

echo "[config] TOKENIZER_PATH=${TOKENIZER_PATH}"

# ---------------------------------------------------------------------------
# Stage 0: Normalize data (same as IGD script)
# ---------------------------------------------------------------------------
NORM_TRAIN_FILE="${DATA_CACHE_DIR}/openr1_full_normalized.parquet"

if [[ -f "${NORM_TRAIN_FILE}" ]]; then
  echo "[stage0] reuse normalized file: ${NORM_TRAIN_FILE}"
else
  echo "[stage0] normalizing: ${TRAIN_FILE} -> ${NORM_TRAIN_FILE}"
  python3 - <<'PY' "${TRAIN_FILE}" "${NORM_TRAIN_FILE}"
import sys, os, glob, pandas as pd, numpy as np

src, out_path = sys.argv[1], sys.argv[2]

if os.path.isdir(src):
    files = sorted(glob.glob(os.path.join(src, "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
elif os.path.isfile(src):
    df = pd.read_parquet(src)
else:
    raise FileNotFoundError(f"data path not found: {src}")

print(f"loaded {len(df)} rows, columns={list(df.columns)}")

# Normalize prompt/target from messages list to strings if needed
if "prompt" in df.columns and "target" in df.columns:
    sample_p = df["prompt"].iloc[0]
    if hasattr(sample_p, "tolist"):
        sample_p = sample_p.tolist()
    if isinstance(sample_p, list):
        print("converting messages format -> string")
        def extract_prompt(p):
            if hasattr(p, "tolist"):
                p = p.tolist()
            if isinstance(p, list):
                msgs = [m for m in p if m.get("role") in ("user", "system")]
                return msgs
            return p
        def extract_target(t):
            if hasattr(t, "tolist"):
                t = t.tolist()
            if isinstance(t, list):
                for m in t:
                    if m.get("role") == "assistant":
                        return m["content"]
                return str(t)
            return t
        df["prompt"] = df["prompt"].map(extract_prompt)
        df["target"] = df["target"].map(extract_target)

os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_parquet(out_path, index=False)
print(f"normalized {len(df)} rows -> {out_path}")
PY
fi

TRAIN_FILE="${NORM_TRAIN_FILE}"

# ---------------------------------------------------------------------------
# Stage 1: Convert to messages format for SFT trainer
# ---------------------------------------------------------------------------
SFT_TRAIN_FILE="${TRAIN_FILE%.parquet}.sft_messages_sys.parquet"

if [[ -f "${SFT_TRAIN_FILE}" ]]; then
  echo "[stage1] SFT train file already converted: ${SFT_TRAIN_FILE}"
else
  echo "[stage1] Converting prompt/target → messages for SFT trainer"
  python3 - <<'PY' "${TRAIN_FILE}" "${SFT_TRAIN_FILE}" "prompt" "target" "${SYSTEM_PROMPT}"
import sys, pandas as pd

in_path, out_path, prompt_key, response_key, system_prompt = sys.argv[1:6]

def to_messages(prompt, response):
    if isinstance(prompt, list):
        messages = [dict(m) for m in prompt]
    else:
        messages = [{"role": "user", "content": str(prompt)}]
    messages = [m for m in messages if m.get("role") != "system"]
    messages = [{"role": "system", "content": system_prompt}, *messages]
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

# ---------------------------------------------------------------------------
# Stage 2: Run SFT training
# ---------------------------------------------------------------------------
SFT_CKPT_ROOT="${ARTIFACT_ROOT}/checkpoints/${WANDB_PROJECT}/${EXPERIMENT_NAME}"
SFT_HF_DIR="${SFT_CKPT_ROOT}/hf_merge"

if [[ -f "${SFT_HF_DIR}/config.json" ]] && \
   ( ls "${SFT_HF_DIR}"/model*.safetensors 2>/dev/null | grep -q . || \
     [[ -f "${SFT_HF_DIR}/pytorch_model.bin" ]] ); then
  echo "[stage2] reuse merged SFT HF checkpoint at ${SFT_HF_DIR}"
else
  echo "[stage2] running ${SFT_EPOCHS} epoch(s) SFT training"

  torchrun --standalone --nnodes=1 --nproc-per-node=${N_GPUS_PER_NODE} \
    -m verl.trainer.sft_trainer \
    data.train_files="${SFT_TRAIN_FILE}" \
    data.val_files="${SFT_TRAIN_FILE}" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.micro_batch_size_per_gpu=${MICRO_BATCH_SIZE} \
    data.max_length=${MAX_SFT_LENGTH} \
    data.max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU} \
    data.truncation=right \
    data.messages_key=messages \
    model.path=${MODEL_PATH} \
    model.tokenizer_path=${TOKENIZER_PATH} \
    model.use_remove_padding=True \
    engine.model_dtype=bf16 \
    +model.override_config.attn_implementation=flash_attention_2 \
    optim.lr=${SFT_LR} \
    optim.lr_scheduler_type=cosine \
    optim.min_lr_ratio=0.1 \
    trainer.logger='[console,wandb]' \
    trainer.project_name=${WANDB_PROJECT} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.total_epochs=${SFT_EPOCHS} \
    trainer.save_freq=${SFT_SAVE_FREQ} \
    trainer.max_ckpt_to_keep=${SFT_MAX_CKPT} \
    trainer.resume_mode=auto \
    trainer.test_freq=-1 \
    2>&1 | tee "${LOG_DIR}/${EXPERIMENT_NAME}.log"

  # --- Merge FSDP checkpoint to HF format ---
  LAST_STEP_DIR=$(ls -d ${SFT_CKPT_ROOT}/global_step_* 2>/dev/null | sort -V | tail -n1 || true)
  if [[ -z "${LAST_STEP_DIR}" ]]; then
    echo "[stage2] ERROR: no checkpoint produced in ${SFT_CKPT_ROOT}" >&2
    exit 1
  fi
  echo "[stage2] merging FSDP ckpt ${LAST_STEP_DIR} -> ${SFT_HF_DIR}"
  python3 -m verl.model_merger merge \
    --backend fsdp --local_dir "${LAST_STEP_DIR}" --target_dir "${SFT_HF_DIR}"
fi

echo ""
echo "============================================"
echo " SFT Baseline Training Complete"
echo " Epochs: ${SFT_EPOCHS}"
echo " Model: ${SFT_HF_DIR}"
echo " To evaluate:"
echo "   bash recipe/TOLD/reasoning/run_eval_hpd.sh hpd ${SFT_HF_DIR}"
echo "============================================"
