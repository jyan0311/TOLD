#!/usr/bin/env bash
# SeqKD on UltraFeedback 10k: continue 3 epochs from existing 1-epoch SFT warmup
# → total 4 epochs SFT on 10k (fair vs TOLD/GAD e3 on 10k).
#
# Usage:
#   bash recipe/TOLD/llama32/submit_seqkd_10k_from_warmup.sh        # 1b + 3b
#   bash recipe/TOLD/llama32/submit_seqkd_10k_from_warmup.sh 1b
#   bash recipe/TOLD/llama32/submit_seqkd_10k_from_warmup.sh 3b
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"
source "${SCRIPT_DIR}/common_env.sh"
# Legacy helper from paper reproduction runs. Prefer:
#   bash recipe/TOLD/scripts/train/train_seqkd.sh ...
# Optional: local SPIN_VERL helpers if present in your verl tree.
if [[ -f "${REPO_ROOT}/recipe/SPIN_VERL/llama32/common_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/recipe/SPIN_VERL/llama32/common_env.sh"
fi

MODE=${1:-all}
SLURM=${SLURM:-recipe/TOLD/slurm/submit_seqkd.slurm}
if [[ ! -f "${REPO_ROOT}/${SLURM}" ]]; then
  echo "ERROR: missing ${SLURM}. Set SLURM=/path/to/your.slurm or use scripts/train/train_seqkd.sh" >&2
  exit 1
fi

submit_one() {
  local size="$1"
  local model warmup exp lr
  model=$(llama32_model_path "${size}")
  if [[ "${size}" == "1b" ]]; then
    warmup="${REPO_ROOT}/checkpoints/SPIN_VERL_B_CHAT_IGDSTN/B4_igdstn_restart_warmup_base_llama32_1b_warmup/global_step_39/hf_merge"
    lr=8e-5
  else
    warmup="${REPO_ROOT}/checkpoints/SPIN_VERL_B_CHAT_IGDSTN/B4_igdstn_restart_warmup_base_llama32_3b_warmup/global_step_39/hf_merge"
    lr=5e-5
  fi
  exp="B1_sft_10k_e4_from_warmup_llama32_${size}"

  if [[ ! -f "${warmup}/config.json" ]]; then
    echo "ERROR: warmup hf_merge missing: ${warmup}" >&2
    echo "Run: bash recipe/TOLD/scripts/chat_table_pipeline.sh step5-dpo-merge-warmup" >&2
    exit 1
  fi

  echo "[submit] SeqKD ${size}: MODEL_PATH=${warmup} (1ep warmup) + 3ep on 10k → total 4ep"
  echo "[submit] EXPERIMENT_NAME=${exp}"

  MODEL_PATH="${warmup}" \
  EXPERIMENT_NAME="${exp}" \
  WANDB_NAME="${exp}" \
  WANDB_PROJECT=SPIN_VERL_B1_CHAT \
  TRAIN_SIZE=10000 \
  VAL_SIZE=512 \
  B1_FULL_DATA=0 \
  SFT_EPOCHS=3 \
  SFT_SAVE_FREQ=40 \
  SFT_MAX_CKPT=10 \
  TRAIN_BATCH_SIZE=256 \
  LR="${lr}" \
  RUN_CHAT_EVAL=0 \
  sbatch --job-name="seqkd_10k_${size}" \
    --export=ALL,REPO_ROOT,HF_TOKEN,HUGGING_FACE_HUB_TOKEN,CONDA_ENV_PATH,CONDA_TRAIN_PATH,CONDA_EVAL_PATH \
    "${SLURM}"
}

case "${MODE}" in
  all)
    submit_one 1b
    submit_one 3b
    ;;
  1b|3b)
    submit_one "${MODE}"
    ;;
  *)
    echo "Usage: $0 [all|1b|3b]" >&2
    exit 1
    ;;
esac

echo "[submit] done. After training, eval with:"
echo "  bash recipe/TOLD/llama32/run_eval_seqkd_10k_e4.sh"
