#!/usr/bin/env bash
#SBATCH --job-name=gad_openr1
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=mg61
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=20G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail

CONDA_ENV=${CONDA_ENV:-verl_high}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}

WANDB_PROJECT=${WANDB_PROJECT:-GAD_openr1}
WANDB_NAME=${WANDB_NAME:-gad_openr1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${WANDB_NAME}}
WANDB_API_KEY=${WANDB_API_KEY:-}
WANDB_API_KEY_FILE=${WANDB_API_KEY_FILE:-}

DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
REF_SYNC_FREQ=${REF_SYNC_FREQ:-0}
IGD_LOSS_FORM=${IGD_LOSS_FORM:-alpha_div}

mkdir -p logs

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
export TRAIN_FILE=${TRAIN_FILE:-${REPO_ROOT}/data/train_openr1_8k/train_openr1_8k_normalized_full.parquet}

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
conda activate "${CONDA_ENV}"

if [[ -z "${WANDB_API_KEY}" && -n "${WANDB_API_KEY_FILE}" && -f "${WANDB_API_KEY_FILE}" ]]; then
  WANDB_API_KEY=$(tr -d '[:space:]' < "${WANDB_API_KEY_FILE}")
fi
if [[ -n "${WANDB_API_KEY}" ]]; then
  export WANDB_API_KEY
  wandb login --relogin "${WANDB_API_KEY}" >/dev/null 2>&1 || true
fi

export WANDB_PROJECT
export EXPERIMENT_NAME
export DISABLE_REF_SYNC
export REF_SYNC_FREQ
export IGD_LOSS_FORM

echo "[info] Host: $(hostname)"
echo "[info] VISIBLE_DEVICES=${VISIBLE_DEVICES}"
echo "[info] WANDB_PROJECT=${WANDB_PROJECT}"
echo "[info] EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "[info] DISABLE_REF_SYNC=${DISABLE_REF_SYNC}"
echo "[info] REF_SYNC_FREQ=${REF_SYNC_FREQ}"
echo "[info] IGD_LOSS_FORM=${IGD_LOSS_FORM}"
nvidia-smi || true
python -c "import torch; print('[info] torch cuda:', torch.cuda.is_available(), 'num_gpus:', torch.cuda.device_count())"

cmd=(bash recipe/TOLD/reasoning/train/run_gad.sh "${VISIBLE_DEVICES}")
if [[ -n "${TRAIN_FILE:-}" ]]; then
  cmd+=("${TRAIN_FILE}")
fi
if [[ -n "${VAL_FILE:-}" ]]; then
  if [[ -z "${TRAIN_FILE:-}" ]]; then
    cmd+=("")
  fi
  cmd+=("${VAL_FILE}")
fi
if [[ -n "${MODEL_PATH:-}" ]]; then
  if [[ -z "${TRAIN_FILE:-}" ]]; then
    cmd+=("")
  fi
  if [[ -z "${VAL_FILE:-}" ]]; then
    cmd+=("")
  fi
  cmd+=("${MODEL_PATH}")
fi

echo "[info] launch: ${cmd[*]}"
"${cmd[@]}" 2>&1 | tee "logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID}.log"
