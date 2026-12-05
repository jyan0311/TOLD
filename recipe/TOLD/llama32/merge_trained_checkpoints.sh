#!/usr/bin/env bash
# Pre-merge FSDP checkpoints with verl_high (needs omegaconf).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
activate_train_env
cd "${REPO_ROOT}"

MERGE_PY="${CONDA_TRAIN_PATH}/bin/python3"
if [[ ! -x "${MERGE_PY}" ]]; then
  echo "ERROR: CONDA_TRAIN_PATH python not found: ${MERGE_PY}" >&2
  exit 1
fi

is_merged_model_ready() {
  local merged_dir="$1"
  [[ -f "${merged_dir}/config.json" ]] && \
    ( ls "${merged_dir}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${merged_dir}/pytorch_model.bin" ]] )
}

merge_one() {
  local ckpt="$1"
  if [[ ! -d "${ckpt}" ]]; then
    echo "[skip] missing: ${ckpt}" >&2
    return 0
  fi
  local out="${ckpt}/hf_merge"
  if is_merged_model_ready "${out}"; then
    echo "[skip] already merged: ${out}"
    return 0
  fi
  echo "[merge] ${ckpt} -> ${out}"
  "${MERGE_PY}" -m verl.model_merger merge --backend fsdp \
    --local_dir "${ckpt}" --target_dir "${out}"
}

merge_one "checkpoints/SPIN_VERL_B1_CHAT/B1_sft_restart_base_llama32_1b/global_step_714"
merge_one "checkpoints/SPIN_VERL_B1_CHAT/B1_sft_restart_base_llama32_3b/global_step_714"
merge_one "checkpoints/SPIN_VERL_B_CHAT_IGDSTN/B4_igdstn_restart_warmup_base_llama32_1b/global_step_800/actor"
merge_one "checkpoints/TOLD_CHAT/told_chat_llama32_3b_b0p1_e3/global_step_115/actor"
merge_one "${GAD_SAVE_ROOT}/gad_ultrafeedback_llama32_3b/global_step_115/actor"

GAD_1B="${GAD_SAVE_ROOT}/checkpoints/GAD_ultrafeedback/gad_ultrafeedback_llama32_1b/global_step_280/actor"
if [[ -d "${GAD_1B}" ]]; then
  merge_one "${GAD_1B}"
fi

echo "[done] merge_trained_checkpoints"
