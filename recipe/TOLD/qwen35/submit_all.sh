#!/usr/bin/env bash
# Submit Qwen3.5 Chat training (SeqKD / TOLD / GAD) for 0.8B and 4B.
#
# Usage:
#   bash recipe/TOLD/qwen35/submit_all.sh prep          # data only
#   bash recipe/TOLD/qwen35/submit_all.sh train 0.8b    # all chat methods 0.8B
#   bash recipe/TOLD/qwen35/submit_all.sh train 4b
#   bash recipe/TOLD/qwen35/submit_all.sh eval-base     # base chat eval both sizes
#   bash recipe/TOLD/qwen35/submit_all.sh eval-reason-base 0.8b

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
cd "${REPO_ROOT}"

ACTION=${1:-help}
SIZE=${2:-0.8b}

submit() {
  local slurm="$1"
  echo "[submit] sbatch ${slurm}"
  sbatch "${slurm}"
}

case "${ACTION}" in
  prep)
    bash recipe/TOLD/scripts/train/prep_ultrafeedback.sh 0
    ;;
  train)
    SUFFIX=$(qwen35_exp_suffix "${SIZE}")
    MODEL=$(qwen35_model_path "${SIZE}")
    export MODEL_PATH="${MODEL}"
    export EXPERIMENT_NAME="seqkd_${SUFFIX}"
    export WANDB_NAME="${EXPERIMENT_NAME}"
    export WANDB_PROJECT=TOLD_B1_CHAT
    submit recipe/TOLD/slurm/submit_seqkd_restart_1p5b.slurm  # wrapper sets MODEL_PATH

    export EXPERIMENT_NAME="told_${SUFFIX}"
    export WANDB_NAME="${EXPERIMENT_NAME}"
    export WANDB_PROJECT=TOLD_CHAT
    export TOTAL_STEPS=800
    submit recipe/TOLD/slurm/submit_train_restart_1p5b.slurm

    export EXPERIMENT_NAME="gad_${SUFFIX}"
    export WANDB_PROJECT=GAD_ultrafeedback
    export SAVE_ROOT="${GAD_SAVE_ROOT}"
    submit recipe/TOLD/slurm/submit_gad_chat.slurm
    ;;
  eval-base)
    export CONDA_ENV_PATH="${CONDA_EVAL_PATH}"
    export MAX_MODEL_LEN=32768 RUN_ALPACA=1 RUN_MT=1 RUN_ARENA=0
    for sz in 0.8b 4b; do
      model=$(qwen35_model_path "${sz}")
      tag="Qwen35-$(echo "${sz}" | tr '[:lower:]' '[:upper:]')-Base"
      bash recipe/TOLD/scripts/eval/eval_chat.sh "${model}" "${tag}"
    done
    ;;
  eval-reason-base)
    export CONDA_ENV_PATH="${CONDA_EVAL_PATH}"
    export BENCHMARKS="aime24 aime25 math500 gpqa"
    model=$(qwen35_model_path "${SIZE}")
    tag="Qwen35-$(qwen35_exp_suffix "${SIZE}")-Base-CoT"
    bash recipe/TOLD/scripts/eval/eval_reasoning_paper.sh "${model}" "${tag}"
    ;;
  train-reason)
    SUFFIX=$(qwen35_exp_suffix "${SIZE}")
    MODEL=$(qwen35_model_path "${SIZE}")
    export MODEL_PATH="${MODEL}"
    export TRAIN_FILE="${OPENR1_DATA}"
    export VAL_FILE="${OPENR1_DATA}"

    export EXPERIMENT_NAME="seqkd_openr1_${SUFFIX}"
    export WANDB_PROJECT=TOLD_REASON
    sbatch --wrap="cd ${REPO_ROOT} && source recipe/TOLD/qwen35/common_env.sh && bash recipe/TOLD/scripts/train/train_seqkd_openr1.sh 0 ${OPENR1_DATA} ${MODEL}"

    export EXPERIMENT_NAME="told_openr1_${SUFFIX}"
    sbatch --wrap="cd ${REPO_ROOT} && source recipe/TOLD/qwen35/common_env.sh && bash recipe/TOLD/scripts/train/train_told_openr1.sh 0 ${OPENR1_DATA} ${OPENR1_DATA} ${MODEL}"

    export EXPERIMENT_NAME="gad_openr1_${SUFFIX}"
    sbatch --wrap="cd ${REPO_ROOT} && source recipe/TOLD/qwen35/common_env.sh && bash recipe/TOLD/scripts/train/train_gad_openr1.sh 0 ${OPENR1_DATA} ${OPENR1_DATA} ${MODEL}"
    ;;
  help|*)
    cat <<'EOF'
Usage:
  bash recipe/TOLD/qwen35/submit_all.sh prep
  bash recipe/TOLD/qwen35/submit_all.sh train [0.8b|4b]
  bash recipe/TOLD/qwen35/submit_all.sh eval-base
  bash recipe/TOLD/qwen35/submit_all.sh eval-reason-base [0.8b|4b]
  bash recipe/TOLD/qwen35/submit_all.sh train-reason [0.8b|4b]

Note: DPO / SFT+DPO / IFEval / IFBench 尚未接入 TOLD，见 EXPERIMENTS.md。
EOF
    ;;
esac
