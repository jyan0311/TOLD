#!/usr/bin/env bash
#SBATCH --job-name=sft_then_igd
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=lp31
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=20G
#SBATCH --time=48:00:00
#SBATCH --output=logs_our/%x_%j.out
#SBATCH --error=logs_our/%x_%j.err

set -eo pipefail
unset PYTHONPATH
export PYTHONNOUSERSITE=1

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
cd "${REPO_ROOT}"
mkdir -p logs logs_our

export TRAIN_FILE=${TRAIN_FILE:-${REPO_ROOT}/data/train_openr1_8k/train_openr1_8k_normalized_full.parquet}
export ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-32768}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.15}

CONDA_ENV=${CONDA_ENV:-verl_high}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1}}

# Unified HF cache; use $HOME so it resolves on whatever cluster node runs the job.
CACHE_ROOT=${CACHE_ROOT:-${HF_HOME:-$REPO_ROOT/.cache/huggingface}}
export HF_HOME=${HF_HOME:-"${CACHE_ROOT}"}
# Default model: locally-cached meta-llama/Llama-3.2-3B (base).
MODEL_PATH=${MODEL_PATH:-"${CACHE_ROOT}/Llama_32_3B"}

WANDB_PROJECT=${WANDB_PROJECT:-TOLD}
WANDB_NAME=${WANDB_NAME:-told_seqkd_bt_llama32_3b_openr1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${WANDB_NAME}}
WANDB_API_KEY=${WANDB_API_KEY:-}
WANDB_API_KEY_FILE=${WANDB_API_KEY_FILE:-}

# Optional overrides (passed through to run_sft_then_igd.sh):
#   TRAIN_FILE=/path/to/openr1_dir_or_parquet
#   MODEL_PATH=/path/to/base_or_hf_model
#   SFT_EPOCHS=1  IGD_TOTAL_EPOCHS=3  BETA=5  SFT_LR=1e-5

# Validate user-supplied local paths early.
for p in "${MODEL_PATH:-}" "${TRAIN_FILE:-}"; do
  if [[ -n "${p}" && "${p}" == /* && ! -e "${p}" ]]; then
    echo "ERROR: path does not exist: ${p}" >&2
    exit 1
  fi
done

# --- Conda init ---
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

# Optional non-interactive WandB login.
if [[ -z "${WANDB_API_KEY}" && -n "${WANDB_API_KEY_FILE}" && -f "${WANDB_API_KEY_FILE}" ]]; then
  WANDB_API_KEY=$(tr -d '[:space:]' < "${WANDB_API_KEY_FILE}")
fi
if [[ -n "${WANDB_API_KEY}" ]]; then
  export WANDB_API_KEY
  wandb login --relogin "${WANDB_API_KEY}" >/dev/null 2>&1 || true
fi

export CONDA_ENV WANDB_PROJECT EXPERIMENT_NAME
# Forward optional algorithm overrides if set.
export SFT_EPOCHS=${SFT_EPOCHS:-1}
export IGD_TOTAL_EPOCHS=${IGD_TOTAL_EPOCHS:-5}
export BETA=${BETA:-0.1}
export IGD_MAX_CKPT=${IGD_MAX_CKPT:-3}
export SFT_MAX_CKPT=${SFT_MAX_CKPT:-3}
export DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
export LAMBDA_SFT=${LAMBDA_SFT:-1}
export LAMBDA_BT=${LAMBDA_BT:-1.0}

echo "[info] Host: $(hostname)"
echo "[info] VISIBLE_DEVICES=${VISIBLE_DEVICES}"
echo "[info] WANDB_PROJECT=${WANDB_PROJECT}  EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "[info] SFT_EPOCHS=${SFT_EPOCHS}  IGD_TOTAL_EPOCHS=${IGD_TOTAL_EPOCHS}  BETA=${BETA}  LAMBDA_BT=${LAMBDA_BT}  IGD_MAX_CKPT=${IGD_MAX_CKPT}"
echo "[info] loss = L_SFT + L_BT (TOLD)  (SeqKD + token-level BT, beta=${BETA})"
nvidia-smi || true
python -c "import torch; print('[info] torch cuda:', torch.cuda.is_available(), 'num_gpus:', torch.cuda.device_count())"

cmd=(bash recipe/TOLD/reasoning/train/run_sft_then_igd.sh "${VISIBLE_DEVICES}")
# Positional args: VISIBLE_DEVICES [TRAIN_FILE] [MODEL_PATH]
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
"${cmd[@]}" 2>&1 | tee "logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID:-local}.log"
