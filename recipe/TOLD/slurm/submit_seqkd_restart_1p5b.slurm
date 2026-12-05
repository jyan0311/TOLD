#!/usr/bin/env bash
#SBATCH --job-name=told_seqkd_1p5b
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
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT=${REPO_ROOT:-"${SLURM_SUBMIT_DIR:-}"}
if [[ -z "${REPO_ROOT}" ]]; then
  REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
fi
cd "${REPO_ROOT}"

export CONDA_ENV_PATH=${CONDA_ENV_PATH:-${CONDA_TRAIN_PATH}}
export VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}
export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-1.5B}
export WANDB_PROJECT=${WANDB_PROJECT:-TOLD_B1_CHAT}
export WANDB_NAME=${WANDB_NAME:-B1_sft_restart_base_1p5b}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-${WANDB_NAME}}
export B1_FULL_DATA=${B1_FULL_DATA:-1}
export SFT_EPOCHS=${SFT_EPOCHS:-3}
export RUN_CHAT_EVAL=0

bash "${REPO_ROOT}/recipe/TOLD/slurm/submit_seqkd.slurm"
