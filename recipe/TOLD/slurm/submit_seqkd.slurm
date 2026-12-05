#!/usr/bin/env bash
#SBATCH --job-name=told_seqkd_sft_3b
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=lp31
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=20G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export PS1=${PS1:-}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT=${REPO_ROOT:-"${SLURM_SUBMIT_DIR:-}"}
if [[ -z "${REPO_ROOT}" ]]; then
  REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
fi
if [[ ! -f "${REPO_ROOT}/recipe/TOLD/scripts/train/train_seqkd.sh" ]]; then
  echo "ERROR: cannot locate repo root from REPO_ROOT=${REPO_ROOT}" >&2
  echo "ERROR: expected file ${REPO_ROOT}/recipe/TOLD/scripts/train/train_seqkd.sh" >&2
  exit 1
fi
cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh"
fi

CONDA_ENV_PATH=${CONDA_ENV_PATH:-${CONDA_TRAIN_PATH}}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}

WANDB_PROJECT=${WANDB_PROJECT:-TOLD_B1_CHAT}
WANDB_NAME=${WANDB_NAME:-B1_chat_sft_ultrafeedback_3b}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${WANDB_NAME}}
WANDB_API_KEY=${WANDB_API_KEY:-}
WANDB_API_KEY_FILE=${WANDB_API_KEY_FILE:-}
ENABLE_WANDB=${ENABLE_WANDB:-auto}

WORK_DIR=${WORK_DIR:-"${SLURM_SUBMIT_DIR:-$(pwd)}"}
HF_HOME=${HF_HOME:-"${WORK_DIR}/.cache/huggingface"}
HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-"${HF_HOME}/datasets"}
TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-"${HF_HOME}/transformers"}
HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-"${HF_HOME}/hub"}

# Training defaults (override as env vars if needed)
TRAIN_SIZE=${TRAIN_SIZE:-10000}
VAL_SIZE=${VAL_SIZE:-512}
HF_DATASET=${HF_DATASET:-HuggingFaceH4/ultrafeedback_binarized}
HF_DATASET_CONFIG=${HF_DATASET_CONFIG:-default}
TRAIN_SPLIT=${TRAIN_SPLIT:-train_prefs}
VAL_SPLIT=${VAL_SPLIT:-test_prefs}
B1_FULL_DATA=${B1_FULL_DATA:-1}
SFT_EPOCHS=${SFT_EPOCHS:-3}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-256}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-4}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
MAX_RESP_LEN=${MAX_RESP_LEN:-3072}
MAX_SFT_LENGTH=${MAX_SFT_LENGTH:-$((MAX_PROMPT_LEN + MAX_RESP_LEN))}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-32768}
LR=${LR:-5e-6}
SEED=${SEED:-42}
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-500}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-5}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-"You are a helpful assistant."}

# Optional: run chat benchmark after training (requires separate judge model resources)
RUN_CHAT_EVAL=${RUN_CHAT_EVAL:-0}
JUDGE_MODEL=${JUDGE_MODEL:-Qwen/Qwen3-30B-A3-Instruct-2507}
CHAT_EVAL_TAG=${CHAT_EVAL_TAG:-${EXPERIMENT_NAME}}

mkdir -p "${WORK_DIR}/logs"

set +u
if [[ -n "${CONDA_EXE:-}" ]]; then
  eval "$("${CONDA_EXE}" shell.bash hook)"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
  echo "ERROR: conda initialization script not found." >&2
  exit 1
fi
conda activate "${CONDA_ENV_PATH}"
set -u

unset PYTHONPATH
export PYTHONNOUSERSITE=1

if [[ "${B1_FULL_DATA}" == "1" ]]; then
  echo "[info] B1_FULL_DATA=1: consume all valid rows after preprocessing filter"
  TRAIN_SIZE=-1
  VAL_SIZE=-1
fi

if [[ -z "${WANDB_API_KEY}" && -n "${WANDB_API_KEY_FILE}" && -f "${WANDB_API_KEY_FILE}" ]]; then
  WANDB_API_KEY=$(tr -d '[:space:]' < "${WANDB_API_KEY_FILE}")
fi
if [[ -n "${WANDB_API_KEY}" ]]; then
  export WANDB_API_KEY
  wandb login --relogin "${WANDB_API_KEY}" >/dev/null 2>&1 || true
fi

export WANDB_PROJECT
export EXPERIMENT_NAME
export TRAIN_SIZE
export VAL_SIZE
export HF_DATASET
export HF_DATASET_CONFIG
export TRAIN_SPLIT
export VAL_SPLIT
export B1_FULL_DATA
export SFT_EPOCHS
export TRAIN_BATCH_SIZE
export MICRO_BATCH_SIZE
export MAX_PROMPT_LEN
export MAX_RESP_LEN
export MAX_SFT_LENGTH
export MAX_TOKEN_LEN_PER_GPU
export LR
export SEED
export SFT_SAVE_FREQ
export SFT_MAX_CKPT
export SYSTEM_PROMPT
export ENABLE_WANDB
export HF_HOME
export HF_DATASETS_CACHE
export TRANSFORMERS_CACHE
export HUGGINGFACE_HUB_CACHE

mkdir -p "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${HUGGINGFACE_HUB_CACHE}"

echo "[info] Host: $(hostname)"
echo "[info] VISIBLE_DEVICES=${VISIBLE_DEVICES}"
echo "[info] CONDA_ENV_PATH=${CONDA_ENV_PATH}"
echo "[info] MODEL_PATH=${MODEL_PATH}"
echo "[info] WANDB_PROJECT=${WANDB_PROJECT}"
echo "[info] EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "[info] ENABLE_WANDB=${ENABLE_WANDB}"
echo "[info] HF_HOME=${HF_HOME}"
echo "[info] TRAIN_SIZE=${TRAIN_SIZE}, VAL_SIZE=${VAL_SIZE}"
echo "[info] HF_DATASET=${HF_DATASET}/${HF_DATASET_CONFIG} TRAIN_SPLIT=${TRAIN_SPLIT} VAL_SPLIT=${VAL_SPLIT} B1_FULL_DATA=${B1_FULL_DATA}"
echo "[info] SFT_EPOCHS=${SFT_EPOCHS}, TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}, MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE}"
echo "[info] MAX_PROMPT_LEN=${MAX_PROMPT_LEN}, MAX_RESP_LEN=${MAX_RESP_LEN}"
echo "[info] MAX_SFT_LENGTH=${MAX_SFT_LENGTH}, MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU}"
echo "[info] LR=${LR}, SFT_SAVE_FREQ=${SFT_SAVE_FREQ}, SFT_MAX_CKPT=${SFT_MAX_CKPT}"

nvidia-smi || true
python -c "import torch; print('[info] torch cuda:', torch.cuda.is_available(), 'num_gpus:', torch.cuda.device_count())"

RUN_RECORD_DIR="checkpoints/${WANDB_PROJECT}/${EXPERIMENT_NAME}/run_records"
mkdir -p "${RUN_RECORD_DIR}"
RUN_RECORD_FILE="${RUN_RECORD_DIR}/submit_${SLURM_JOB_ID:-manual}_$(date +%Y%m%d_%H%M%S).env"
{
  echo "timestamp=$(date --iso-8601=seconds)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=${SLURM_JOB_ID:-}"
  echo "repo_root=${REPO_ROOT}"
  echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status_porcelain_begin"
  git status --porcelain 2>/dev/null || true
  echo "git_status_porcelain_end"
  echo "CONDA_ENV_PATH=${CONDA_ENV_PATH}"
  echo "VISIBLE_DEVICES=${VISIBLE_DEVICES}"
  echo "MODEL_PATH=${MODEL_PATH}"
  echo "WANDB_PROJECT=${WANDB_PROJECT}"
  echo "EXPERIMENT_NAME=${EXPERIMENT_NAME}"
  echo "TRAIN_SIZE=${TRAIN_SIZE}"
  echo "VAL_SIZE=${VAL_SIZE}"
  echo "HF_DATASET=${HF_DATASET}"
  echo "HF_DATASET_CONFIG=${HF_DATASET_CONFIG}"
  echo "TRAIN_SPLIT=${TRAIN_SPLIT}"
  echo "VAL_SPLIT=${VAL_SPLIT}"
  echo "B1_FULL_DATA=${B1_FULL_DATA}"
  echo "SFT_EPOCHS=${SFT_EPOCHS}"
  echo "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}"
  echo "MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE}"
  echo "MAX_PROMPT_LEN=${MAX_PROMPT_LEN}"
  echo "MAX_RESP_LEN=${MAX_RESP_LEN}"
  echo "MAX_SFT_LENGTH=${MAX_SFT_LENGTH}"
  echo "MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU}"
  echo "LR=${LR}"
  echo "SEED=${SEED}"
  echo "SFT_SAVE_FREQ=${SFT_SAVE_FREQ}"
  echo "SFT_MAX_CKPT=${SFT_MAX_CKPT}"
  echo "SYSTEM_PROMPT=${SYSTEM_PROMPT}"
} > "${RUN_RECORD_FILE}"
echo "[info] run record saved: ${RUN_RECORD_FILE}"

cmd=(bash "${REPO_ROOT}/recipe/TOLD/scripts/train/train_seqkd.sh" "${VISIBLE_DEVICES}" "${MODEL_PATH}")
echo "[info] launch train: ${cmd[*]}"
"${cmd[@]}" 2>&1 | tee "${WORK_DIR}/logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID}.log"

if [[ "${RUN_CHAT_EVAL}" == "1" ]]; then
  echo "[info] RUN_CHAT_EVAL=1; running offline generation + local judge"
  CKPT_PATH="checkpoints/${WANDB_PROJECT}/${EXPERIMENT_NAME}"

  gen_cmd=(bash "${REPO_ROOT}/recipe/TOLD/scripts/eval/generate_chatbench.sh" "${CKPT_PATH}" "${CHAT_EVAL_TAG}")
  echo "[info] launch gen: ${gen_cmd[*]}"
  "${gen_cmd[@]}" 2>&1 | tee "${WORK_DIR}/logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID}_gen.log"

  judge_cmd=(bash "${REPO_ROOT}/recipe/TOLD/scripts/eval/judge_chatbench.sh")
  echo "[info] launch judge: JUDGE_MODEL=${JUDGE_MODEL} TAG=${CHAT_EVAL_TAG} OUT_DIR=outputs/chatbench_eval"
  JUDGE_MODEL="${JUDGE_MODEL}" TAG="${CHAT_EVAL_TAG}" OUT_DIR="outputs/chatbench_eval" "${judge_cmd[@]}" \
    2>&1 | tee "${WORK_DIR}/logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID}_judge.log"
fi
