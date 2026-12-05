#!/usr/bin/env bash
set -euo pipefail
set -x
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}
# =========================================================================
# SFT (1 epoch) -> SeqKD + token-level BT  (two-stage, single runner)
#
#   Stage 0: normalize OpenR1 parquet (messages -> prompt/target strings)
#   Stage 1: 1-epoch SFT warmup (verl sft_trainer) + FSDP -> HF merge
#   Stage 2: SeqKD + BT training (recipe.TOLD.main)
#
# Loss: L_total = L_SFT + L_BT,  beta=0.1 by default
# =========================================================================
export CONDA_ENV="${CONDA_ENV:-verl_high}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# train/ -> reasoning/ -> TOLD/ -> recipe/ -> $VERL_ROOT
REPO_ROOT=${REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)}
cd "${REPO_ROOT}"

# Unified HF cache (use $HOME so it resolves correctly on the cluster, not a hardcoded /home/<user>).
CACHE_ROOT=${CACHE_ROOT:-${HF_HOME:-$REPO_ROOT/.cache/huggingface}}
export HF_HOME=${HF_HOME:-"${CACHE_ROOT}"}

VISIBLE_DEVICES=${1:-"0,1"}
# Default dataset: normalized OpenR1 parquet (~45k rows).
TRAIN_FILE=${2:-"${ARTIFACT_ROOT:-$PWD}/data/train_openr1_8k/train_openr1_8k_normalized_full.parquet"}
# Default model: locally-cached meta-llama/Llama-3.2-3B (base).
MODEL_PATH=${3:-${MODEL_PATH:-"${CACHE_ROOT}/Llama_32_3B"}}

WANDB_PROJECT=${WANDB_PROJECT:-TOLD}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-told_seqkd_bt_llama32_3b_openr1}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-"Please reason step by step, and put your final answer within \\boxed{}."}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-$PWD}
LOG_DIR=${LOG_DIR:-${ARTIFACT_ROOT}/logs}
DATA_CACHE_DIR=${DATA_CACHE_DIR:-${ARTIFACT_ROOT}/data/train_openr1_8k}

# --- Stage 1 SFT knobs (from run_sft.sh; max_length raised for long openr1 CoT) ---
SFT_EPOCHS=${SFT_EPOCHS:-1}
SFT_TRAIN_BATCH_SIZE=${SFT_TRAIN_BATCH_SIZE:-16}
SFT_MICRO_BATCH_SIZE=${SFT_MICRO_BATCH_SIZE:-4}
SFT_LR=${SFT_LR:-1e-6}
SFT_MAX_LENGTH=${SFT_MAX_LENGTH:-8192}
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-500}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-3}

# --- Stage 2: SeqKD + token-level BT ---
BETA=${BETA:-0.1}
LAMBDA_SFT=${LAMBDA_SFT:-1.0}
LAMBDA_BT=${LAMBDA_BT:-1.0}
LR=${LR:-5e-6}
IGD_TOTAL_EPOCHS=${IGD_TOTAL_EPOCHS:-5}
IGD_SAVE_FREQ=${IGD_SAVE_FREQ:-500}
IGD_MAX_CKPT=${IGD_MAX_CKPT:-3}
DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
REF_SYNC_FREQ=${REF_SYNC_FREQ:-0}
STN_NEG_TEMP=${STN_NEG_TEMP:-1.0}
STN_NEG_TOP_P=${STN_NEG_TOP_P:-0.9}
STN_NEG_TOP_K_CAP=${STN_NEG_TOP_K_CAP:-256}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-512}
MAX_RESP_LEN=${MAX_RESP_LEN:-8192}
IGD_RESUME_MODE=${IGD_RESUME_MODE:-auto}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.2}
ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-}
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}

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

# Resolve a HF snapshot dir if MODEL_PATH points at a hub cache folder.
resolve_model_path() {
  local input_path="$1"
  if [[ -f "${input_path}/config.json" ]]; then echo "${input_path}"; return; fi
  if [[ -d "${input_path}/snapshots" ]]; then
    local latest
    latest=$(ls -d "${input_path}"/snapshots/* 2>/dev/null | sort -V | tail -n1 || true)
    if [[ -n "${latest}" && -f "${latest}/config.json" ]]; then echo "${latest}"; return; fi
  fi
  echo "${input_path}"
}
MODEL_PATH=$(resolve_model_path "${MODEL_PATH}")

# ---------------------------------------------------------------------------
# Ensure the model has a chat_template. Base Llama-3.2-3B ships WITHOUT one,
# but verl SFT (messages_key) and the SPIN rollout both call apply_chat_template.
# If missing, build a prepared dir: symlink the big weights (no 6GB copy) and
# inject the standard Llama-3 chat template into tokenizer_config.json.
# ---------------------------------------------------------------------------
PREPARED_MODELS_DIR=${PREPARED_MODELS_DIR:-"${ARTIFACT_ROOT}/checkpoints/${WANDB_PROJECT}/_prepared_models"}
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

# Standard Llama-3 chat template (uses tokens present in Llama-3.2 base vocab).
LLAMA3_TEMPLATE = (
    "{{- bos_token }}"
    "{%- for message in messages %}"
    "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' "
    "+ message['content'] | trim + '<|eot_id|>' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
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
            os.symlink(os.path.abspath(s), d)  # link big weights, don't copy
    else:
        shutil.copy2(s, d)  # small files: copy so we can edit tokenizer_config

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
echo "[config] CACHE_ROOT=${CACHE_ROOT}  HF_HOME=${HF_HOME}"
echo "[config] N_GPUS_PER_NODE=${N_GPUS_PER_NODE}"
echo "[config] ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION}  ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-<model_default>}  ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS}"
mkdir -p "${DATA_CACHE_DIR}" "${LOG_DIR}"

# ---------------------------------------------------------------------------
# Stage 0: normalize raw dataset (messages-list schema -> prompt/target strings)
# ---------------------------------------------------------------------------
NORM_TRAIN_FILE="${DATA_CACHE_DIR}/train_openr1_8k_normalized_full.parquet"
if [[ -f "${NORM_TRAIN_FILE}" ]]; then
  echo "[stage0] normalized file exists, skip: ${NORM_TRAIN_FILE}"
else
  echo "[stage0] normalizing ${TRAIN_FILE} -> ${NORM_TRAIN_FILE}"
  python3 - <<'PY' "${TRAIN_FILE}" "${NORM_TRAIN_FILE}"
import sys, os, glob, numpy as np, pandas as pd
in_path, out_path = sys.argv[1], sys.argv[2]
if os.path.isdir(in_path):
    files = sorted(glob.glob(os.path.join(in_path, "*.parquet")))
    assert files, f"No parquet files found in {in_path}"
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
else:
    df = pd.read_parquet(in_path)
print(f"loaded {len(df)} rows. columns={df.columns.tolist()}")

def _role(msgs, role):
    if isinstance(msgs, (list, np.ndarray)):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == role:
                return str(m.get("content", ""))
    return None

def norm_prompt(p):
    if isinstance(p, str): return p
    u = _role(p, "user"); return u if u is not None else str(p)

def norm_target(t):
    if isinstance(t, str): return t
    a = _role(t, "assistant"); return a if a is not None else str(t)

def norm_system(p):
    if isinstance(p, str): return ""
    return _role(p, "system") or ""

if "prompt" in df.columns:
    df["system_prompt"] = [norm_system(p) for p in df["prompt"]]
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

# ---------------------------------------------------------------------------
# Stage 1: 1-epoch SFT warmup (params from run_sft.sh) + merge to HF
# ---------------------------------------------------------------------------
SFT_EXP_NAME="${EXPERIMENT_NAME}_sft${SFT_EPOCHS}ep"
SFT_CKPT_ROOT="${ARTIFACT_ROOT}/checkpoints/${WANDB_PROJECT}/${SFT_EXP_NAME}"
SFT_HF_DIR="${SFT_CKPT_ROOT}/hf_merge"
SFT_TRAIN_FILE="${TRAIN_FILE%.parquet}.sft_messages.parquet"

if [[ -f "${SFT_TRAIN_FILE}" ]]; then
  echo "[stage1] SFT messages file exists, skip: ${SFT_TRAIN_FILE}"
else
  echo "[stage1] converting prompt/target -> messages"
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

if [[ -f "${SFT_HF_DIR}/config.json" ]] && \
   ( ls "${SFT_HF_DIR}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${SFT_HF_DIR}/pytorch_model.bin" ]] ); then
  echo "[stage1] reuse merged SFT HF checkpoint at ${SFT_HF_DIR}"
else
  echo "[stage1] running ${SFT_EPOCHS} epoch(s) SFT (verl sft_trainer)"
  torchrun --standalone --nnodes=1 --nproc-per-node=${N_GPUS_PER_NODE} \
    -m verl.trainer.sft_trainer \
    data.train_files="${SFT_TRAIN_FILE}" \
    data.val_files="${SFT_TRAIN_FILE}" \
    data.train_batch_size=${SFT_TRAIN_BATCH_SIZE} \
    data.micro_batch_size_per_gpu=${SFT_MICRO_BATCH_SIZE} \
    data.max_length=${SFT_MAX_LENGTH} \
    data.truncation=right \
    data.messages_key=messages \
    model.path=${MODEL_PATH} \
    model.use_remove_padding=True \
    optim.lr=${SFT_LR} \
    trainer.logger='[console,wandb]' \
    trainer.project_name=${WANDB_PROJECT} \
    trainer.experiment_name=${SFT_EXP_NAME} \
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.total_epochs=${SFT_EPOCHS} \
    trainer.save_freq=${SFT_SAVE_FREQ} \
    trainer.max_ckpt_to_keep=${SFT_MAX_CKPT} \
    trainer.test_freq=-1 \
    2>&1 | tee "${LOG_DIR}/${SFT_EXP_NAME}.log"

  LAST_STEP_DIR=$(ls -d ${SFT_CKPT_ROOT}/global_step_* 2>/dev/null | sort -V | tail -n1 || true)
  if [[ -z "${LAST_STEP_DIR}" ]]; then
    echo "[stage1] ERROR: no checkpoint produced in ${SFT_CKPT_ROOT}" >&2
    exit 1
  fi
  echo "[stage1] merging FSDP ckpt ${LAST_STEP_DIR} -> ${SFT_HF_DIR}"
  python3 -m verl.model_merger merge \
    --backend fsdp --local_dir "${LAST_STEP_DIR}" --target_dir "${SFT_HF_DIR}"
fi

# Stage 2 initializes from the SFT'd HF model.
MODEL_PATH="${SFT_HF_DIR}"

# ---------------------------------------------------------------------------
# Stage 2: SeqKD + token-level BT (recipe.TOLD.main)
# ---------------------------------------------------------------------------
echo "[stage2] init model = ${MODEL_PATH}"
stage2_cmd=(python3 -u -m recipe.TOLD.main \
  data.train_files="['${TRAIN_FILE}']" \
  data.val_files="['${VAL_FILE}']" \
  data.prompt_key=prompt \
  data.response_key=target \
  data.train_batch_size=64 \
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
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.free_cache_engine=false \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION} \
  actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS} \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
  algorithm.spin_beta=${BETA} \
  algorithm.spin_loss_type=sigmoid \
  algorithm.training_mode=stn \
  algorithm.loss_mode=told \
  algorithm.lambda_sft=${LAMBDA_SFT} \
  algorithm.lambda_bt=${LAMBDA_BT} \
  algorithm.ref_sync_freq=${REF_SYNC_FREQ} \
  algorithm.disable_ref_sync=${DISABLE_REF_SYNC} \
  algorithm.stn_neg_sampling_temp=${STN_NEG_TEMP} \
  algorithm.stn_neg_sampling_top_p=${STN_NEG_TOP_P} \
  algorithm.stn_neg_sampling_top_k_cap=${STN_NEG_TOP_K_CAP} \
  reward_model.enable=false \
  trainer.logger=[console,wandb] \
  trainer.resume_mode=${IGD_RESUME_MODE} \
  trainer.project_name=${WANDB_PROJECT} \
  trainer.experiment_name=${EXPERIMENT_NAME} \
  trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
  trainer.nnodes=1 \
  trainer.total_epochs=${IGD_TOTAL_EPOCHS} \
  trainer.save_freq=${IGD_SAVE_FREQ} \
  trainer.max_actor_ckpt_to_keep=${IGD_MAX_CKPT} \
  trainer.test_freq=10000 \
  +trainer.log_freq=1 \
  trainer.val_before_train=False)

if [[ -n "${ROLLOUT_MAX_MODEL_LEN}" ]]; then
  stage2_cmd+=(actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN})
fi

"${stage2_cmd[@]}" 2>&1 | tee "${LOG_DIR}/${EXPERIMENT_NAME}.log"
