#!/usr/bin/env bash
# Train TOLD Llama-3.2-1B: 1ep SFT warmup (reuse existing) + 3ep IGD (BETA=0.1).
# Matches TOLD 3B recipe (told_chat_llama32_3b_b0p1_e3).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"
source "${SCRIPT_DIR}/common_env.sh"

WARMUP="${REPO_ROOT}/checkpoints/SPIN_VERL_B_CHAT_IGDSTN/B4_igdstn_restart_warmup_base_llama32_1b_warmup/global_step_39/hf_merge"
if [[ ! -f "${WARMUP}/config.json" ]]; then
  echo "ERROR: warmup missing: ${WARMUP}" >&2
  exit 1
fi

echo "[submit] TOLD 1B e3 from warmup ${WARMUP}"
MODEL_PATH="${WARMUP}" \
EXPERIMENT_NAME=told_chat_llama32_1b_b0p1_e3 \
WANDB_NAME=told_chat_llama32_1b_b0p1_e3 \
WANDB_PROJECT=TOLD_CHAT \
BETA=0.1 \
TRAIN_EPOCHS=3 \
SFT_WARMUP_EPOCHS=0 \
SAVE_FREQ=20 \
sbatch --job-name=told_chat_1b \
  --export=ALL,REPO_ROOT,HF_TOKEN,HUGGING_FACE_HUB_TOKEN,CONDA_TRAIN_PATH,CONDA_EVAL_PATH \
  recipe/TOLD/slurm/submit_train.slurm
