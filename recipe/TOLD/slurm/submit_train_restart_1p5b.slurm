#!/usr/bin/env bash
#SBATCH --job-name=told_restart_1p5b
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
TOLD_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT=${REPO_ROOT:-"${SLURM_SUBMIT_DIR:-}"}
if [[ -z "${REPO_ROOT}" ]]; then
  REPO_ROOT="$(cd -- "${TOLD_ROOT}/../.." && pwd)"
fi
cd "${REPO_ROOT}"

export CONDA_ENV_PATH=${CONDA_ENV_PATH:-${CONDA_TRAIN_PATH}}
export VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}
export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-1.5B}

export WANDB_PROJECT=${WANDB_PROJECT:-TOLD_CHAT}
export WANDB_NAME=${WANDB_NAME:-told_restart_warmup_1p5b}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-${WANDB_NAME}}
export WANDB_API_KEY_FILE=${WANDB_API_KEY_FILE:-}
export ENABLE_WANDB=${ENABLE_WANDB:-auto}

export TRAIN_SIZE=${TRAIN_SIZE:-10000}
export VAL_SIZE=${VAL_SIZE:-512}
export SEED=${SEED:-42}

export BETA=${BETA:-5.0}
export DELTA_CLIP=${DELTA_CLIP:-3.0}
export DISABLE_REF_SYNC=${DISABLE_REF_SYNC:-true}
export STN_NEG_TEMP=${STN_NEG_TEMP:-1.0}
export STN_NEG_TOP_P=${STN_NEG_TOP_P:-0.9}
export STN_NEG_TOP_K_CAP=${STN_NEG_TOP_K_CAP:-256}

export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
export PPO_MICRO_BATCH=${PPO_MICRO_BATCH:-4}
export MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1024}
export MAX_RESP_LEN=${MAX_RESP_LEN:-3072}
export SFT_WARMUP_EPOCHS=${SFT_WARMUP_EPOCHS:-1}
export TOTAL_STEPS=${TOTAL_STEPS:-800}
export MILESTONES=${MILESTONES:-"20 40 60 80 100 120 140 160 180 200 220 240 260 280 300 320 340 360 380 400 420 440 460 480 500 520 540 560 580 600 620 640 660 680 700 720 740 760 780 800"}
export ASYNC_EVAL_FREQ=-1
export MECH_SAVE_FREQ=${MECH_SAVE_FREQ:-50}
export MECH_SNAPSHOT_FREQ=${MECH_SNAPSHOT_FREQ:-50}
export LR=${LR:-5e-6}
export LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-100}

echo "[restart-warmup-1p5b] MODEL_PATH=${MODEL_PATH} EXPERIMENT_NAME=${EXPERIMENT_NAME}"

bash "${REPO_ROOT}/recipe/TOLD/slurm/submit_train.slurm"
