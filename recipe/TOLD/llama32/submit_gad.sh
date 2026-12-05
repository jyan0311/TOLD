#!/usr/bin/env bash
# Resubmit GAD (Black-Box On-Policy Distillation) for Llama-3.2-1B and 3B.
#
# Requires main_spin.py fix: SPINDataset must load tokenizer from
# actor_rollout_ref.model.tokenizer_path (Instruct) when training base weights.
#
# Usage:
#   bash recipe/TOLD/llama32/submit_gad_llama32.sh       # submit 1B + 3B
#   bash recipe/TOLD/llama32/submit_gad_llama32.sh 1b    # 1B only
#   bash recipe/TOLD/llama32/submit_gad_llama32.sh 3b    # 3B only
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

source "${SCRIPT_DIR}/common_env.sh"

MODE=${1:-all}
mkdir -p logs

submit_gad_one() {
  local size="$1"
  local model exp
  if [[ "${size}" == "1b" ]]; then
    model="${LLAMA32_1B_PATH}"
    exp=gad_ultrafeedback_llama32_1b
  elif [[ "${size}" == "3b" ]]; then
    model="${LLAMA32_3B_PATH}"
    exp=gad_ultrafeedback_llama32_3b
  else
    echo "ERROR: unknown size '${size}' (use 1b or 3b)" >&2
    return 1
  fi

  echo "[submit] GAD ${size}: EXPERIMENT_NAME=${exp} MODEL_PATH=${model}"
  MODEL_PATH="${model}" \
    EXPERIMENT_NAME="${exp}" \
    WANDB_NAME="${exp}" \
    SAVE_ROOT="${GAD_SAVE_ROOT}" \
    BETA=0.1 \
    TRAIN_EPOCHS=3 \
    MAX_PROMPT_LEN=1024 \
    MAX_RESP_LEN=3072 \
    SAVE_FREQ=20 \
    SFT_WARMUP_EPOCHS=0 \
    sbatch \
      --job-name="gad_uf_${size}" \
      --export=ALL,HF_TOKEN,HUGGING_FACE_HUB_TOKEN,LLAMA32_1B_PATH,LLAMA32_3B_PATH,LLAMA32_1B_TOKENIZER_PATH,LLAMA32_3B_TOKENIZER_PATH,GAD_SAVE_ROOT,CONDA_TRAIN_PATH,CONDA_EVAL_PATH \
      recipe/TOLD/slurm/submit_gad_chat.slurm
}

case "${MODE}" in
  all)
    submit_gad_one 1b
    submit_gad_one 3b
    ;;
  1b|3b)
    submit_gad_one "${MODE}"
    ;;
  *)
    echo "Usage: $0 [all|1b|3b]" >&2
    exit 1
    ;;
esac

echo "[submit] done. Check: squeue -u \$USER"
