#!/usr/bin/env bash
set -euo pipefail
set -x

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT=${REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)}
cd "${REPO_ROOT}"


# -----------------------------------------------------------------------------
# GAD-style Black-Box On-Policy Distillation on OpenR1 (reasoning)
#
# This script reuses SPIN_VERL's IGD implementation (`algorithm.loss_type=igd_distill`)
# to realize discriminator-free on-policy distillation in the spirit of GAD.
#
# Pipeline:
#   Stage 0: normalize OpenR1 parquet(s) to prompt/target string columns
#   Stage 1: optional SFT warmup -> merged HF checkpoint
#   Stage 2: online IGD distillation with student rollout enabled
# -----------------------------------------------------------------------------

VISIBLE_DEVICES=${1:-"0,1"}
TRAIN_FILE=${2:-"${ARTIFACT_ROOT:-$PWD}/data/train_openr1_8k/train_openr1_8k_normalized_full.parquet"}
VAL_FILE=${3:-"${TRAIN_FILE}"}
MODEL_PATH=${4:-${MODEL_PATH:-"Qwen/Qwen2.5-3B"}}

# --- Core algorithm knobs ---
BETA=${BETA:-5}
IGD_LAMBDA_P=${IGD_LAMBDA_P:-0.3}
PEARSON_C=${PEARSON_C:-0.3}
PEARSON_CLIP=${PEARSON_CLIP:-3.0}
IGD_LOSS_FORM=${IGD_LOSS_FORM:-alpha_div}
LR=${LR:-5e-6}

# Ref sync behavior
DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
REF_SYNC_FREQ=${REF_SYNC_FREQ:-0}

# Rollout behavior (must keep rollout on for on-policy distillation)
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-0.7}
ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-0.95}

# Context
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-512}
MAX_RESP_LEN=${MAX_RESP_LEN:-8192}

# --- SFT warmup knobs ---
SFT_WARMUP_EPOCHS=${SFT_WARMUP_EPOCHS:-1}
SFT_WARMUP_LR=${SFT_WARMUP_LR:-auto}
# Stage2 GAD epochs (default 3)
IGD_TOTAL_EPOCHS=${IGD_TOTAL_EPOCHS:-3}
# vLLM KV budget for Stage2 (3B needs a cap)
ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-16384}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.2}
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-500}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-5}
SFT_MAX_LENGTH=${SFT_MAX_LENGTH:-8192}
SFT_MAX_TOKEN_LEN_PER_GPU=${SFT_MAX_TOKEN_LEN_PER_GPU:-12288}
SFT_TRAIN_BATCH_SIZE=${SFT_TRAIN_BATCH_SIZE:-8}
SFT_MICRO_BATCH_SIZE=${SFT_MICRO_BATCH_SIZE:-2}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-"Please reason step by step, and put your final answer within \\boxed{}."}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$PWD}
LOG_DIR=${LOG_DIR:-${ARTIFACT_ROOT}/logs}
DATA_CACHE_DIR=${DATA_CACHE_DIR:-${ARTIFACT_ROOT}/data/gad_openr1}

WANDB_PROJECT=${WANDB_PROJECT:-GAD_openr1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-gad_openr1_b${BETA}_lp${IGD_LAMBDA_P}_${IGD_LOSS_FORM}}

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-max_split_size_mb:256}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:256}

N_GPUS_PER_NODE=$(python3 - <<'PY'
import torch
print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
)
if [[ -z "${N_GPUS_PER_NODE}" || "${N_GPUS_PER_NODE}" -le 0 ]]; then
  N_GPUS_PER_NODE=$(awk -F',' '{print NF}' <<<"${VISIBLE_DEVICES}")
fi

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

# Llama Base has no chat_template; SFT trainer requires apply_chat_template.
# Reuse/build prepared chatml dir (symlink weights; same logic as run_sft_then_igd.sh).
PREPARED_MODELS_DIR=${PREPARED_MODELS_DIR:-"${ARTIFACT_ROOT}/checkpoints/IGD_sft_then_igd/_prepared_models"}
MODEL_PATH=$(python3 - <<'PY' "${MODEL_PATH}" "${PREPARED_MODELS_DIR}"
import json, os, shutil, sys

src, prepared_root = sys.argv[1], sys.argv[2]

def has_chat_template(d):
    if os.path.isfile(os.path.join(d, "chat_template.jinja")):
        return True
    tc = os.path.join(d, "tokenizer_config.json")
    if os.path.isfile(tc):
        try:
            with open(tc) as f:
                return bool(json.load(f).get("chat_template"))
        except Exception:
            return False
    return False

if has_chat_template(src):
    print(src)
    sys.exit(0)

LLAMA3_TEMPLATE = (
    "{{- bos_token }}"
    "{%- for message in messages %}"
    "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' "
    "+ message['content'] | trim + '<|eot_id|>' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
    "{%- endif %}"
)

name = os.path.basename(os.path.normpath(src)) + "_chatml"
dst = os.path.join(prepared_root, name)
os.makedirs(dst, exist_ok=True)

for fn in os.listdir(src):
    s = os.path.join(src, fn)
    if not os.path.isfile(s):
        continue
    d = os.path.join(dst, fn)
    if fn.endswith(".safetensors") or fn.endswith(".bin"):
        if not os.path.exists(d):
            os.symlink(os.path.abspath(s), d)
    else:
        shutil.copy2(s, d)

tc = os.path.join(dst, "tokenizer_config.json")
with open(tc) as f:
    cfg = json.load(f)
if not cfg.get("chat_template"):
    cfg["chat_template"] = LLAMA3_TEMPLATE
    with open(tc, "w") as f:
        json.dump(cfg, f, indent=2)

print(dst)
PY
)
echo "[config] MODEL_PATH=${MODEL_PATH}"

if [[ "${SFT_WARMUP_LR}" == "auto" ]]; then
  case "${MODEL_PATH}" in
    *Qwen2.5-1.5B*|*Qwen2.5-1.5b*) SFT_WARMUP_LR="1e-4" ;;
    *Qwen2.5-3B*|*Qwen2.5-3b*) SFT_WARMUP_LR="8e-5" ;;
    *Qwen3.5-0.8B*|*Qwen3.5-0.8b*|*Qwen3-0.8B*) SFT_WARMUP_LR="1e-4" ;;
    *Qwen3.5-4B*|*Qwen3.5-4b*|*Qwen3-4B*) SFT_WARMUP_LR="5e-5" ;;
    *Llama_32_1B*|*Llama3.2-1B*|*Llama-3.2-1B*|*Llama3.2-1b*|*Llama-3.2-1b*) SFT_WARMUP_LR="8e-5" ;;
    *Llama_32_3B*|*Llama3.2-3B*|*Llama-3.2-3B*|*Llama3.2-3b*|*Llama-3.2-3b*) SFT_WARMUP_LR="5e-5" ;;
    *)
      echo "[config] WARNING: unknown model family for auto warmup lr, fallback to 8e-5: ${MODEL_PATH}" >&2
      SFT_WARMUP_LR="8e-5"
      ;;
  esac
fi

mkdir -p "${DATA_CACHE_DIR}" "${LOG_DIR}"

# -----------------------------------------------------------------------------
# Stage 0: normalize OpenR1 data
# -----------------------------------------------------------------------------
RAW_TRAIN_FILE="${TRAIN_FILE}"
if [[ "${TRAIN_FILE}" =~ ^https?:// ]]; then
  LOCAL_RAW="${DATA_CACHE_DIR}/openr1_raw.parquet"
  if [[ ! -f "${LOCAL_RAW}" ]]; then
    python3 - <<PY "${TRAIN_FILE}" "${LOCAL_RAW}"
import sys, urllib.request, os
url, dst = sys.argv[1], sys.argv[2]
os.makedirs(os.path.dirname(dst), exist_ok=True)
urllib.request.urlretrieve(url, dst)
print(f"downloaded {url} -> {dst}")
PY
  fi
  RAW_TRAIN_FILE="${LOCAL_RAW}"
fi

NORM_TRAIN_FILE="${DATA_CACHE_DIR}/train_openr1_8k_normalized_full.parquet"
if [[ ! -f "${NORM_TRAIN_FILE}" ]]; then
  python3 - <<'PY' "${RAW_TRAIN_FILE}" "${NORM_TRAIN_FILE}"
import sys, os, glob, numpy as np, pandas as pd
in_path, out_path = sys.argv[1], sys.argv[2]

if os.path.isdir(in_path):
    files = sorted(glob.glob(os.path.join(in_path, "*.parquet")))
    assert files, f"No parquet files found in {in_path}"
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
else:
    df = pd.read_parquet(in_path)

def _extract_role(msgs, role):
    if isinstance(msgs, (list, np.ndarray)):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == role:
                return str(m.get("content", ""))
    return None

def norm_prompt(p):
    if isinstance(p, str):
        return p
    user = _extract_role(p, "user")
    return user if user is not None else str(p)

def norm_target(t):
    if isinstance(t, str):
        return t
    asst = _extract_role(t, "assistant")
    return asst if asst is not None else str(t)

if "prompt" in df.columns:
    df["prompt"] = [norm_prompt(p) for p in df["prompt"]]
if "target" in df.columns:
    df["target"] = [norm_target(t) for t in df["target"]]

os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_parquet(out_path, index=False)
print(f"normalized {len(df)} rows -> {out_path}")
PY
fi

TRAIN_FILE="${NORM_TRAIN_FILE}"
VAL_FILE="${NORM_TRAIN_FILE}"

# -----------------------------------------------------------------------------
# Stage 1: optional SFT warmup
# -----------------------------------------------------------------------------
if [[ "${SFT_WARMUP_EPOCHS}" != "0" ]]; then
  SFT_EXP_NAME="${EXPERIMENT_NAME}_sftwarm"
  SFT_CKPT_ROOT="${ARTIFACT_ROOT}/checkpoints/${WANDB_PROJECT}/${SFT_EXP_NAME}"
  SFT_HF_DIR="${SFT_CKPT_ROOT}/hf_merge"

  SFT_TRAIN_FILE="${TRAIN_FILE%.parquet}.sft_messages.parquet"
  SFT_VAL_FILE="${VAL_FILE%.parquet}.sft_messages.parquet"

  if [[ ! -f "${SFT_TRAIN_FILE}" ]]; then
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

  if [[ ! -f "${SFT_VAL_FILE}" ]]; then
    cp "${SFT_TRAIN_FILE}" "${SFT_VAL_FILE}"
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
      optim.lr_scheduler_type=cosine \
      optim.min_lr_ratio=0.1 \
      trainer.logger='[console,wandb]' \
      trainer.project_name=${WANDB_PROJECT} \
      trainer.experiment_name=${SFT_EXP_NAME} \
      trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
      trainer.nnodes=1 \
      trainer.total_epochs=${SFT_WARMUP_EPOCHS} \
      trainer.save_freq=${SFT_SAVE_FREQ} \
      trainer.max_ckpt_to_keep=${SFT_MAX_CKPT} \
      trainer.resume_mode=auto \
      trainer.test_freq=-1 \
      2>&1 | tee "${LOG_DIR}/${SFT_EXP_NAME}.log"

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
python3 -u -m recipe.TOLD.main \
  data.train_files="['${TRAIN_FILE}']" \
  data.val_files="['${VAL_FILE}']" \
  data.prompt_key=prompt \
  data.response_key=target \
  data.train_batch_size=32 \
  data.max_prompt_length=${MAX_PROMPT_LEN} \
  data.max_response_length=${MAX_RESP_LEN} \
  data.filter_overlong_prompts=True \
  data.filter_overlong_prompts_workers=2 \
  data.truncation=error \
  data.shuffle=True \
  data.seed=42 \
  actor_rollout_ref.model.path=${MODEL_PATH} \
  actor_rollout_ref.model.use_remove_padding=True \
  +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2 \
  actor_rollout_ref.actor.optim.lr=${LR} \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.free_cache_engine=false \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION} \
  actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN} \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE} \
  actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P} \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
  algorithm.spin_beta=${BETA} \
  algorithm.spin_loss_type=sigmoid \
  algorithm.training_mode=rollout \
  algorithm.loss_mode=gad \
  algorithm.igd_loss_form=${IGD_LOSS_FORM} \
  algorithm.igd_lambda_pearson=${IGD_LAMBDA_P} \
  algorithm.igd_pearson_c=${PEARSON_C} \
  algorithm.igd_pearson_clip=${PEARSON_CLIP} \
  algorithm.ref_sync_freq=${REF_SYNC_FREQ} \
  algorithm.disable_ref_sync=${DISABLE_REF_SYNC} \
  reward_model.enable=false \
  trainer.logger=[console,wandb] \
  trainer.resume_mode=auto \
  trainer.project_name=${WANDB_PROJECT} \
  trainer.experiment_name=${EXPERIMENT_NAME} \
  trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
  trainer.nnodes=1 \
  trainer.total_epochs=${IGD_TOTAL_EPOCHS} \
  trainer.save_freq=300 \
  trainer.test_freq=300 \
  +trainer.log_freq=1 \
  +trainer.sample_save_freq=300 \
  +trainer.sample_save_count=8 \
  trainer.val_before_train=False \
  2>&1 | tee "${LOG_DIR}/${EXPERIMENT_NAME}.log"
