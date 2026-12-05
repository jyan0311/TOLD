#!/usr/bin/env bash
set -euo pipefail
set -x
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}
# =========================================================================
# IGD-STN-Asymmetric + train_openr1_8k (FULL data + 1 epoch SFT warmup)
#
# Pipeline (与 run_igd_stn_asym_openr1_2k_sft.sh 完全一致，唯一区别：不抽样):
#   Stage 0: 把本地 wh-zhu/train_openr1_8k 数据集（多个 parquet）合并 + 规范化
#            (prompt/target messages list -> string) -> 单个 parquet（全量 ~45K）
#   Stage 1: 1 epoch SFT warmup（verl sft_trainer），保存 FSDP ckpt 并 merge 成 HF
#   Stage 2: 以上一步 HF 目录为初始权重，跑 igd_stn_asym 主流程
#
# 算法侧超参与 _2k_sft.sh 完全一致；wandb project 用独立 IGD_full 以便区分。
# =========================================================================
export CONDA_ENV="verl_high"
VISIBLE_DEVICES=${1:-"0,1"}
# 数据源: 本地 wh-zhu/train_openr1_8k 目录（含 3 个 parquet），
# 也可以传入单个 parquet 文件或一个 URL。
TRAIN_FILE=${2:-"${OPENR1_DATA}"}
VAL_FILE=${3:-"${TRAIN_FILE}"}
MODEL_PATH=${4:-${MODEL_PATH:-"${MODEL_PATH:-Qwen/Qwen2.5-3B}"}}

# --- Core algorithm knobs (与 2K 脚本一致) ---
# TOLD loss (SFT + L_BT)
BETA=${BETA:-5.0}
DELTA_CLIP=${DELTA_CLIP:-3.0}
DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
LR=${LR:-5e-6}

# STN negative sampling
STN_NEG_TEMP=${STN_NEG_TEMP:-1.0}
STN_NEG_TOP_P=${STN_NEG_TOP_P:-0.9}
STN_NEG_TOP_K_CAP=${STN_NEG_TOP_K_CAP:-256}

# Max context
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-512}
MAX_RESP_LEN=${MAX_RESP_LEN:-8192}

# --- SFT warmup knobs (与 2K 一致) ---
SFT_WARMUP_EPOCHS=${SFT_WARMUP_EPOCHS:-1}
SFT_WARMUP_LR=${SFT_WARMUP_LR:-auto}
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-500}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-5}
SFT_MAX_LENGTH=${SFT_MAX_LENGTH:-8192}
SFT_MAX_TOKEN_LEN_PER_GPU=${SFT_MAX_TOKEN_LEN_PER_GPU:-12288}
SFT_TRAIN_BATCH_SIZE=${SFT_TRAIN_BATCH_SIZE:-8}
SFT_MICRO_BATCH_SIZE=${SFT_MICRO_BATCH_SIZE:-2}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-"Please reason step by step, and put your final answer within \\boxed{}."}
DATA_CACHE_DIR=${DATA_CACHE_DIR:-data/train_openr1_8k}

# --- wandb project: 独立 project 用于全量训练 ---
WANDB_PROJECT=${WANDB_PROJECT:-IGD_full}

EXPERIMENT_NAME=${EXPERIMENT_NAME:-told_openr1_sft_b${BETA}_clip${DELTA_CLIP}}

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

if [[ "${SFT_WARMUP_LR}" == "auto" ]]; then
  case "${MODEL_PATH}" in
    *Qwen2.5-1.5B*|*Qwen2.5-1.5b*) SFT_WARMUP_LR="1e-4" ;;
    *Qwen2.5-3B*|*Qwen2.5-3b*) SFT_WARMUP_LR="8e-5" ;;
    *Llama3.2-1B*|*Llama-3.2-1B*|*Llama3.2-1b*|*Llama-3.2-1b*) SFT_WARMUP_LR="8e-5" ;;
    *Llama3.2-3B*|*Llama-3.2-3B*|*Llama3.2-3b*|*Llama-3.2-3b*) SFT_WARMUP_LR="5e-5" ;;
    *)
      echo "[config] WARNING: unknown model family for auto warmup lr, fallback to 8e-5: ${MODEL_PATH}" >&2
      SFT_WARMUP_LR="8e-5"
      ;;
  esac
fi

echo "[config] MODEL_PATH=${MODEL_PATH}"
echo "[config] SFT_WARMUP_LR=${SFT_WARMUP_LR}"
echo "[config] SYSTEM_PROMPT=${SYSTEM_PROMPT}"
echo "[config] DISABLE_REF_SYNC=${DISABLE_REF_SYNC}"
echo "[config] loss=SFT+L_BT BETA=${BETA} DELTA_CLIP=${DELTA_CLIP}"

mkdir -p "${DATA_CACHE_DIR}"

# ---------------------------------------------------------------------------
# Stage 0: 规范化（不抽样）
#   - TRAIN_FILE 支持：URL / 单个 parquet / 包含多个 parquet 的目录
#   - 把新 schema (prompt/target 为 messages list) 规范化为 string 字段
#     · prompt        ← 最后一条 user message 的 content
#     · target        ← 第一条 assistant message 的 content
#     · system_prompt ← 第一条 system message 的 content (可选，保留供参考)
# ---------------------------------------------------------------------------
RAW_TRAIN_FILE="${TRAIN_FILE}"
if [[ "${TRAIN_FILE}" =~ ^https?:// ]]; then
  LOCAL_RAW="${DATA_CACHE_DIR}/openr1_raw.parquet"
  if [[ ! -f "${LOCAL_RAW}" ]]; then
    echo "[stage0] downloading dataset -> ${LOCAL_RAW}"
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

if [[ -f "${NORM_TRAIN_FILE}" ]]; then
  echo "[stage0] normalized full file already exists, skipping: ${NORM_TRAIN_FILE}"
else
  echo "[stage0] normalizing (full) ${RAW_TRAIN_FILE} -> ${NORM_TRAIN_FILE}"
  python3 - <<'PY' "${RAW_TRAIN_FILE}" "${NORM_TRAIN_FILE}"
import sys, os, glob, numpy as np, pandas as pd
in_path, out_path = sys.argv[1], sys.argv[2]

# Load: support directory (multiple parquets) or single file
if os.path.isdir(in_path):
    files = sorted(glob.glob(os.path.join(in_path, "*.parquet")))
    assert files, f"No parquet files found in {in_path}"
    print(f"loading {len(files)} parquet file(s) from {in_path}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
else:
    df = pd.read_parquet(in_path)
print(f"loaded {len(df)} rows. columns={df.columns.tolist()}")

# Normalize prompt/target (which may be list-of-messages in new schema)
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

def norm_system(p):
    if isinstance(p, str):
        return ""
    return _extract_role(p, "system") or ""

if "prompt" in df.columns:
    df["system_prompt"] = [norm_system(p) for p in df["prompt"]]
    df["prompt"] = [norm_prompt(p) for p in df["prompt"]]
if "target" in df.columns:
    df["target"] = [norm_target(t) for t in df["target"]]

os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_parquet(out_path, index=False)
print(f"normalized {len(df)} rows -> {out_path}")
print("prompt[0][:200] =", str(df['prompt'].iloc[0])[:200])
print("target[0][:200] =", str(df['target'].iloc[0])[:200])
PY
fi

# 用规范化后的本地全量文件作为后续两阶段的 TRAIN/VAL 输入
TRAIN_FILE="${NORM_TRAIN_FILE}"
VAL_FILE="${NORM_TRAIN_FILE}"

# ---------------------------------------------------------------------------
# Stage 1: 1 epoch SFT warmup（verl 自带 SFT 框架）
#   - 将 prompt/target 转换为 messages 格式
#   - 使用 torchrun -m verl.trainer.sft_trainer
#   - SFT trainer 直接保存 FSDP ckpt，再 merge 成 HF 目录
# ---------------------------------------------------------------------------
if [[ "${SFT_WARMUP_EPOCHS}" != "0" ]]; then
  SFT_EXP_NAME="${EXPERIMENT_NAME}_sftwarm"
  SFT_CKPT_ROOT="checkpoints/${WANDB_PROJECT}/${SFT_EXP_NAME}"
  SFT_HF_DIR="${SFT_CKPT_ROOT}/hf_merge"

  # --- 数据格式转换: prompt/target → messages ---
  SFT_TRAIN_FILE="${TRAIN_FILE%.parquet}.sft_messages.parquet"
  SFT_VAL_FILE="${VAL_FILE%.parquet}.sft_messages.parquet"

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

  if [[ -f "${SFT_VAL_FILE}" ]]; then
    echo "[stage1] SFT val file already converted: ${SFT_VAL_FILE}"
  else
    python3 - <<'PY' "${VAL_FILE}" "${SFT_VAL_FILE}" "prompt" "target" "${SYSTEM_PROMPT}"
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

  # --- 检测合并好的 HF 模型，若已存在则跳过 SFT ---
  if [[ -f "${SFT_HF_DIR}/config.json" ]] && \
     ( ls "${SFT_HF_DIR}"/model*.safetensors 2>/dev/null | grep -q . || \
       [[ -f "${SFT_HF_DIR}/pytorch_model.bin" ]] ); then
    echo "[stage1] reuse merged SFT HF checkpoint at ${SFT_HF_DIR}"
  else
    # --- 运行 verl SFT trainer ---
    echo "[stage1] running ${SFT_WARMUP_EPOCHS} epoch(s) of SFT warmup (verl sft_trainer)"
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
      2>&1 | tee ${SFT_EXP_NAME}.log

    # --- 将 FSDP 分片 ckpt 合并为 HF 格式 ---
    LAST_STEP_DIR=$(ls -d ${SFT_CKPT_ROOT}/global_step_* 2>/dev/null | sort -V | tail -n1 || true)
    if [[ -z "${LAST_STEP_DIR}" ]]; then
      echo "[stage1] ERROR: no checkpoint produced in ${SFT_CKPT_ROOT}" >&2
      exit 1
    fi
    echo "[stage1] merging FSDP ckpt ${LAST_STEP_DIR} -> ${SFT_HF_DIR}"
    python3 -m verl.model_merger merge \
      --backend fsdp --local_dir "${LAST_STEP_DIR}" --target_dir "${SFT_HF_DIR}"
  fi
  MODEL_PATH="${SFT_HF_DIR}"
fi

# ---------------------------------------------------------------------------
# Stage 2: IGD-STN-Asymmetric 主流程（与 _2k_sft.sh 完全一致；
#          只是 wandb project 用 ${WANDB_PROJECT}，experiment_name 不同）
# ---------------------------------------------------------------------------
python3 -u -m recipe.TOLD.main \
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
  actor_rollout_ref.rollout.gpu_memory_utilization=0.2 \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
  algorithm.spin_beta=${BETA} \
  algorithm.spin_loss_type=sigmoid \
  +algorithm.loss_type=told_sft_bt \
  +algorithm.delta_clip=${DELTA_CLIP} \
  +algorithm.ref_sync_freq=0 \
  +algorithm.disable_ref_sync=${DISABLE_REF_SYNC} \
  +algorithm.stn_neg_sampling_temp=${STN_NEG_TEMP} \
  +algorithm.stn_neg_sampling_top_p=${STN_NEG_TOP_P} \
  +algorithm.stn_neg_sampling_top_k_cap=${STN_NEG_TOP_K_CAP} \
  reward_model.enable=false \
  trainer.logger=[console,wandb] \
  trainer.resume_mode=auto \
  trainer.project_name=${WANDB_PROJECT} \
  trainer.experiment_name=${EXPERIMENT_NAME} \
  trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
  trainer.nnodes=1 \
  trainer.total_epochs=3 \
  trainer.save_freq=500 \
  trainer.test_freq=10000 \
  +trainer.log_freq=1 \
  +trainer.sample_save_freq=10000 \
  +trainer.sample_save_count=8 \
  trainer.val_before_train=False \
  2>&1 | tee ${EXPERIMENT_NAME}.log
