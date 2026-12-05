#!/usr/bin/env bash
#SBATCH --job-name=sft_openr1
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=mg61
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=20G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail

# ===== User knobs (edit these if needed) =====
CONDA_ENV=${CONDA_ENV:-verl_high}

WANDB_PROJECT=${WANDB_PROJECT:-toy_experiment}
WANDB_NAME=${WANDB_NAME:-run-qwen25-myalg}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${WANDB_NAME}}
# Do NOT hardcode secrets in this file.
# Preferred usage:
#   export WANDB_API_KEY=...
# or
#   export WANDB_API_KEY_FILE=/path/to/wandb_api_key.txt
WANDB_API_KEY=${WANDB_API_KEY:-}
WANDB_API_KEY_FILE=${WANDB_API_KEY_FILE:-}

# Optionally override these:
# TRAIN_FILE=/path/to/openr1_data_dir_or_parquet
# MODEL_PATH=/path/to/base_or_hf_model
# SFT_EPOCHS=10
# TRAIN_BATCH_SIZE=64
# MICRO_BATCH_SIZE=8
# MAX_SFT_LENGTH=8192
# MAX_TOKEN_LEN_PER_GPU=32768

mkdir -p logs

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
export TRAIN_FILE=${TRAIN_FILE:-${REPO_ROOT}/data/train_openr1_8k/train_openr1_8k_normalized_full.parquet}

# Activate conda environment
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

# Optional non-interactive WandB login for batch jobs.
if [[ -z "${WANDB_API_KEY}" && -n "${WANDB_API_KEY_FILE}" && -f "${WANDB_API_KEY_FILE}" ]]; then
  WANDB_API_KEY=$(tr -d '[:space:]' < "${WANDB_API_KEY_FILE}")
fi
if [[ -n "${WANDB_API_KEY}" ]]; then
  export WANDB_API_KEY
  wandb login --relogin "${WANDB_API_KEY}" >/dev/null 2>&1 || true
fi
export WANDB_PROJECT
export EXPERIMENT_NAME

# Basic sanity info
echo "[info] Host: $(hostname)"
echo "[info] CUDA_VISIBLE_DEVICES(before): ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true
python -c "import torch; print('[info] torch cuda:', torch.cuda.is_available(), 'num_gpus:', torch.cuda.device_count())"

# For 1 GPU allocation inside Slurm, use local index 0 in the job cgroup
VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}

# Launch SFT baseline
# Only validate local filesystem paths. HF repo IDs (e.g. Qwen/...) should pass.
if [[ -n "${MODEL_PATH:-}" ]]; then
  if [[ "${MODEL_PATH}" == /* || "${MODEL_PATH}" == ./* || "${MODEL_PATH}" == ../* ]]; then
    if [[ ! -e "${MODEL_PATH}" ]]; then
      echo "ERROR: MODEL_PATH does not exist: ${MODEL_PATH}" >&2
      exit 1
    fi
  fi
fi

cmd=(bash recipe/TOLD/reasoning/train/run_seqkd.sh "${VISIBLE_DEVICES}")
if [[ -n "${TRAIN_FILE:-}" ]]; then
  cmd+=("${TRAIN_FILE}")
fi
if [[ -n "${MODEL_PATH:-}" ]]; then
  if [[ -z "${TRAIN_FILE:-}" ]]; then
    cmd+=("")
  fi
  cmd+=("${MODEL_PATH}")
fi

echo "[info] launch: ${cmd[*]}"
"${cmd[@]}" 2>&1 | tee "logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID}.log"
