#!/usr/bin/env bash
#SBATCH --job-name=told_qwen35_0.8b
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

CONDA_ENV=${CONDA_ENV:-verl_high}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-0,1}
CACHE_ROOT=${CACHE_ROOT:-${HF_HOME:-$REPO_ROOT/.cache/huggingface}}

export MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3.5-0.8B"}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-told_qwen35_0.8b_openr1}
export WANDB_PROJECT=${WANDB_PROJECT:-TOLD}
export BETA=${BETA:-0.1}
export LAMBDA_SFT=${LAMBDA_SFT:-1.0}
export LAMBDA_BT=${LAMBDA_BT:-1.0}
export SFT_EPOCHS=${SFT_EPOCHS:-1}
export IGD_TOTAL_EPOCHS=${IGD_TOTAL_EPOCHS:-5}

# conda
if [[ -n "${CONDA_EXE:-}" ]]; then eval "$("${CONDA_EXE}" shell.bash hook)"; else source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || source "$HOME/anaconda3/etc/profile.d/conda.sh"; fi
conda activate "${CONDA_ENV}"

bash recipe/TOLD/reasoning/train/run_sft_then_igd.sh "${VISIBLE_DEVICES}" 2>&1 | tee "logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID:-local}.log"
