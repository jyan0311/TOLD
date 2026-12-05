#!/usr/bin/env bash
# Eval Llama-3.2 trained checkpoints (Chat: AE/MT).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
activate_eval_env
cd "${REPO_ROOT}"

# Merge FSDP ckpts with verl_high before vLLM generation.
bash "${SCRIPT_DIR}/merge_trained_checkpoints.sh"

export RUN_ALPACA=1
export RUN_MT=1
export RUN_ARENA=0
export OUT_DIR=${OUT_DIR:-outputs/fastchat_eval_llama32_trained}
EVAL=recipe/TOLD/scripts/eval/eval_chat.sh

run_one() {
  local ckpt="$1"
  local tag="$2"
  local max_len="${3:-32768}"
  if [[ ! -d "${ckpt}" && ! -f "${ckpt}/config.json" ]]; then
    echo "[skip] missing checkpoint: ${ckpt}" >&2
    return 0
  fi
  echo "[eval] ${tag} <- ${ckpt} (MAX_MODEL_LEN=${max_len})"
  MAX_MODEL_LEN="${max_len}" bash "${EVAL}" "${ckpt}" "${tag}"
}

# SeqKD (SPIN_VERL checkpoints, 3 epoch SFT)
run_one "checkpoints/SPIN_VERL_B1_CHAT/B1_sft_restart_base_llama32_1b/global_step_714" "Llama32-1B-SeqKD" 32768
run_one "checkpoints/SPIN_VERL_B1_CHAT/B1_sft_restart_base_llama32_3b/global_step_714" "Llama32-3B-SeqKD" 40960

# TOLD
run_one "checkpoints/SPIN_VERL_B_CHAT_IGDSTN/B4_igdstn_restart_warmup_base_llama32_1b/global_step_800/actor" "Llama32-1B-TOLD" 32768
run_one "checkpoints/TOLD_CHAT/told_chat_llama32_3b_b0p1_e3/global_step_115/actor" "Llama32-3B-TOLD-b0p1-e3" 40960

# GAD
run_one "${GAD_SAVE_ROOT}/checkpoints/GAD_ultrafeedback/gad_ultrafeedback_llama32_1b/global_step_280/actor" "Llama32-1B-GAD-partial" 32768
run_one "${GAD_SAVE_ROOT}/gad_ultrafeedback_llama32_3b/global_step_115/actor" "Llama32-3B-GAD-b0p1-e3" 40960

echo "[done] summaries under ${OUT_DIR}"
