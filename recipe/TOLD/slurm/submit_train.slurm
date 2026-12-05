#!/usr/bin/env bash
#SBATCH --job-name=told_chat_train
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
TOLD_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT=${REPO_ROOT:-"${SLURM_SUBMIT_DIR:-}"}
if [[ -z "${REPO_ROOT}" ]]; then
  REPO_ROOT="$(cd -- "${TOLD_ROOT}/../.." && pwd)"
fi
RUN_SCRIPT="${REPO_ROOT}/recipe/TOLD/scripts/train/train_told_chat.sh"
if [[ ! -f "${RUN_SCRIPT}" ]]; then
  echo "ERROR: cannot locate run script at ${RUN_SCRIPT}" >&2
  exit 1
fi
cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh"
  activate_train_env
fi

CONDA_ENV_PATH=${CONDA_TRAIN_PATH:-${CONDA_TRAIN_PATH}}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}

WANDB_PROJECT=${WANDB_PROJECT:-TOLD_CHAT}
WANDB_NAME=${WANDB_NAME:-B4_chat_igdstn_targetfreq}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${WANDB_NAME}}
WANDB_API_KEY=${WANDB_API_KEY:-}
WANDB_API_KEY_FILE=${WANDB_API_KEY_FILE:-}
ENABLE_WANDB=${ENABLE_WANDB:-auto}

WORK_DIR=${WORK_DIR:-"${SLURM_SUBMIT_DIR:-$(pwd)}"}
HF_HOME=${HF_HOME:-"${WORK_DIR}/.cache/huggingface"}
HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-"${HF_HOME}/datasets"}
TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-"${HF_HOME}/transformers"}
HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-"${HF_HOME}/hub"}

# B1 reference + B4 knobs
B1_REF_PROJECT=${B1_REF_PROJECT:-TOLD_B1_CHAT}
B1_REF_EXPERIMENT=${B1_REF_EXPERIMENT:-B1_chat_sft_ultrafeedback}
REF_STEP=${REF_STEP:-39}

TRAIN_SIZE=${TRAIN_SIZE:-10000}
VAL_SIZE=${VAL_SIZE:-512}
SEED=${SEED:-42}

BETA=${BETA:-0.1}
DELTA_CLIP=${DELTA_CLIP:-3.0}
DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
STN_NEG_TEMP=${STN_NEG_TEMP:-1.0}
STN_NEG_TOP_P=${STN_NEG_TOP_P:-0.9}
STN_NEG_TOP_K_CAP=${STN_NEG_TOP_K_CAP:-256}

GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
PPO_MICRO_BATCH=${PPO_MICRO_BATCH:-4}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
MAX_RESP_LEN=${MAX_RESP_LEN:-3072}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-3}
TOTAL_STEPS=${TOTAL_STEPS:-}
MILESTONES=${MILESTONES:-"200 400 600 800 1000 1200 1400 1600 1800 2000"}
ASYNC_EVAL_FREQ=${ASYNC_EVAL_FREQ:--1}
MECH_SAVE_FREQ=${MECH_SAVE_FREQ:-50}
MECH_SNAPSHOT_FREQ=${MECH_SNAPSHOT_FREQ:-50}
LR=${LR:-5e-6}
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-100}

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

if [[ -z "${WANDB_API_KEY}" && -n "${WANDB_API_KEY_FILE}" && -f "${WANDB_API_KEY_FILE}" ]]; then
  WANDB_API_KEY=$(tr -d '[:space:]' < "${WANDB_API_KEY_FILE}")
fi
if [[ -n "${WANDB_API_KEY}" ]]; then
  export WANDB_API_KEY
  wandb login --relogin "${WANDB_API_KEY}" >/dev/null 2>&1 || true
fi

export WANDB_PROJECT
export EXPERIMENT_NAME
export ENABLE_WANDB
export CONDA_ENV_PATH

export B1_REF_PROJECT
export B1_REF_EXPERIMENT
export REF_STEP

export TRAIN_SIZE
export VAL_SIZE
export SEED

export BETA
export DELTA_CLIP
export DISABLE_REF_SYNC
export STN_NEG_TEMP
export STN_NEG_TOP_P
export STN_NEG_TOP_K_CAP

export GLOBAL_BATCH_SIZE
export PPO_MICRO_BATCH
export MAX_PROMPT_LEN
export MAX_RESP_LEN
export TOTAL_STEPS
export TRAIN_EPOCHS
export MILESTONES
export ASYNC_EVAL_FREQ
export MECH_SAVE_FREQ
export MECH_SNAPSHOT_FREQ
export LR
export LR_WARMUP_STEPS

export HF_HOME
export HF_DATASETS_CACHE
export TRANSFORMERS_CACHE
export HUGGINGFACE_HUB_CACHE

mkdir -p "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${HUGGINGFACE_HUB_CACHE}"

echo "[info] Host: $(hostname)"
echo "[info] CONDA_ENV_PATH=${CONDA_ENV_PATH}"
echo "[info] CONDA_TRAIN_PATH=${CONDA_TRAIN_PATH:-}"
echo "[info] VISIBLE_DEVICES=${VISIBLE_DEVICES}"
echo "[info] MODEL_PATH=${MODEL_PATH}"
echo "[info] WANDB_PROJECT=${WANDB_PROJECT}"
echo "[info] EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "[info] ENABLE_WANDB=${ENABLE_WANDB}"
echo "[info] B1_REF_PROJECT=${B1_REF_PROJECT} B1_REF_EXPERIMENT=${B1_REF_EXPERIMENT} REF_STEP=${REF_STEP}"
echo "[info] TRAIN_SIZE=${TRAIN_SIZE}, VAL_SIZE=${VAL_SIZE}"
echo "[info] TOTAL_STEPS=${TOTAL_STEPS}, MILESTONES=${MILESTONES}"
echo "[info] TRAIN_EPOCHS=${TRAIN_EPOCHS}"
echo "[info] ASYNC_EVAL_FREQ=${ASYNC_EVAL_FREQ}"
echo "[info] MECH_SAVE_FREQ=${MECH_SAVE_FREQ}"
echo "[info] loss=SFT+L_BT BETA=${BETA} DELTA_CLIP=${DELTA_CLIP}"
echo "[info] DISABLE_REF_SYNC=${DISABLE_REF_SYNC}"
echo "[info] MAX_PROMPT_LEN=${MAX_PROMPT_LEN}, MAX_RESP_LEN=${MAX_RESP_LEN}"
echo "[info] GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE}, PPO_MICRO_BATCH=${PPO_MICRO_BATCH}"
echo "[info] LR=${LR}, LR_WARMUP_STEPS=${LR_WARMUP_STEPS}"
echo "[info] MECH_SNAPSHOT_FREQ=${MECH_SNAPSHOT_FREQ}"
echo "[info] HF_HOME=${HF_HOME}"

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
  echo "SEED=${SEED}"
  echo "BETA=${BETA}"
  echo "DELTA_CLIP=${DELTA_CLIP}"
  echo "DISABLE_REF_SYNC=${DISABLE_REF_SYNC}"
  echo "STN_NEG_TEMP=${STN_NEG_TEMP}"
  echo "STN_NEG_TOP_P=${STN_NEG_TOP_P}"
  echo "STN_NEG_TOP_K_CAP=${STN_NEG_TOP_K_CAP}"
  echo "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE}"
  echo "PPO_MICRO_BATCH=${PPO_MICRO_BATCH}"
  echo "MAX_PROMPT_LEN=${MAX_PROMPT_LEN}"
  echo "MAX_RESP_LEN=${MAX_RESP_LEN}"
  echo "TOTAL_STEPS=${TOTAL_STEPS}"
  echo "TRAIN_EPOCHS=${TRAIN_EPOCHS}"
  echo "MILESTONES=${MILESTONES}"
  echo "ASYNC_EVAL_FREQ=${ASYNC_EVAL_FREQ}"
  echo "MECH_SAVE_FREQ=${MECH_SAVE_FREQ}"
  echo "MECH_SNAPSHOT_FREQ=${MECH_SNAPSHOT_FREQ}"
  echo "LR=${LR}"
  echo "LR_WARMUP_STEPS=${LR_WARMUP_STEPS}"
} > "${RUN_RECORD_FILE}"
echo "[info] run record saved: ${RUN_RECORD_FILE}"

cmd=(bash "${RUN_SCRIPT}" "${VISIBLE_DEVICES}" "${MODEL_PATH}")
echo "[info] launch train: ${cmd[*]}"
"${cmd[@]}" 2>&1 | tee "${WORK_DIR}/logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID}.log"
