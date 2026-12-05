#!/usr/bin/env bash
#SBATCH --job-name=gad_uf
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
cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh"
  activate_train_env
fi

CONDA_ENV_PATH=${CONDA_TRAIN_PATH:-${CONDA_TRAIN_PATH}}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}

WANDB_PROJECT=${WANDB_PROJECT:-GAD_ultrafeedback}
WANDB_NAME=${WANDB_NAME:-gad_ultrafeedback_1p5b_b4data}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${WANDB_NAME}}
WANDB_API_KEY=${WANDB_API_KEY:-}
WANDB_API_KEY_FILE=${WANDB_API_KEY_FILE:-}

SAVE_ROOT=${SAVE_ROOT:-${GAD_SAVE_ROOT}}
TRAIN_FILE=${TRAIN_FILE:-data/ultrafeedback_b1/b1_train_chosen_10000.parquet}
VAL_FILE=${VAL_FILE:-data/ultrafeedback_b1/b1_val_chosen_512.parquet}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-1.5B}

BETA=${BETA:-0.1}
IGD_LAMBDA_P=${IGD_LAMBDA_P:-0.3}
PEARSON_C=${PEARSON_C:-0.3}
PEARSON_CLIP=${PEARSON_CLIP:-3.0}
LR=${LR:-5e-6}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-3}
TOTAL_STEPS=${TOTAL_STEPS:-}
SAVE_FREQ=${SAVE_FREQ:-20}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
PPO_MICRO_BATCH=${PPO_MICRO_BATCH:-4}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
MAX_RESP_LEN=${MAX_RESP_LEN:-3072}
SFT_WARMUP_EPOCHS=${SFT_WARMUP_EPOCHS:-0}

DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
REF_SYNC_FREQ=${REF_SYNC_FREQ:-0}
IGD_LOSS_FORM=${IGD_LOSS_FORM:-alpha_div}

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

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}
unset PYTHONPATH || true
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
export SAVE_ROOT
export TRAIN_FILE
export VAL_FILE
export MODEL_PATH
export DISABLE_REF_SYNC
export REF_SYNC_FREQ
export IGD_LOSS_FORM
export BETA
export IGD_LAMBDA_P
export PEARSON_C
export PEARSON_CLIP
export LR
export TOTAL_STEPS
export TRAIN_EPOCHS
export SAVE_FREQ
export GLOBAL_BATCH_SIZE
export PPO_MICRO_BATCH
export MAX_PROMPT_LEN
export MAX_RESP_LEN
export SFT_WARMUP_EPOCHS

echo "[info] Host: $(hostname)"
echo "[info] CONDA_ENV_PATH=${CONDA_ENV_PATH}"
echo "[info] CONDA_TRAIN_PATH=${CONDA_TRAIN_PATH:-}"
echo "[info] CONDA_PREFIX=${CONDA_PREFIX:-}"
echo "[info] VISIBLE_DEVICES=${VISIBLE_DEVICES}"
echo "[info] WANDB_PROJECT=${WANDB_PROJECT}"
echo "[info] EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "[info] SAVE_ROOT=${SAVE_ROOT}"
echo "[info] TRAIN_FILE=${TRAIN_FILE}"
echo "[info] VAL_FILE=${VAL_FILE}"
echo "[info] MODEL_PATH=${MODEL_PATH}"
echo "[info] TOTAL_STEPS=${TOTAL_STEPS} SAVE_FREQ=${SAVE_FREQ}"
echo "[info] TRAIN_EPOCHS=${TRAIN_EPOCHS}"
echo "[info] DISABLE_REF_SYNC=${DISABLE_REF_SYNC}"
echo "[info] REF_SYNC_FREQ=${REF_SYNC_FREQ}"
echo "[info] IGD_LOSS_FORM=${IGD_LOSS_FORM}"
nvidia-smi || true
python -c "import torch; print('[info] torch cuda:', torch.cuda.is_available(), 'num_gpus:', torch.cuda.device_count())"

mkdir -p "${SAVE_ROOT}/logs"

cmd=(bash recipe/TOLD/scripts/train/train_gad_chat.sh "${VISIBLE_DEVICES}" "${TRAIN_FILE}" "${VAL_FILE}" "${MODEL_PATH}")

echo "[info] launch: ${cmd[*]}"
"${cmd[@]}" 2>&1 | tee "${SAVE_ROOT}/logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID}.log"
