#!/usr/bin/env bash
# Shared paths for Llama-3.2 chat experiments.
# Source:  source recipe/TOLD/llama32/common_env.sh
#
# Required env (or set defaults below relative to this checkout):
#   REPO_ROOT  - verl install root that contains recipe/TOLD
#   HF_HOME, CKPT_ROOT, CONDA_TRAIN_PATH, CONDA_EVAL_PATH

_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_DEFAULT_REPO="$(cd -- "${_SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT=${REPO_ROOT:-${_DEFAULT_REPO}}
export REPO_ROOT

_LLAMA32_DIR="${REPO_ROOT}/recipe/TOLD/llama32"
if [[ -f "${_LLAMA32_DIR}/secrets.env" ]]; then
  # shellcheck source=/dev/null
  source "${_LLAMA32_DIR}/secrets.env"
fi
export HF_TOKEN=${HF_TOKEN:-}
export HUGGING_FACE_HUB_TOKEN=${HUGGING_FACE_HUB_TOKEN:-${HF_TOKEN}}

export CONDA_TRAIN_PATH=${CONDA_TRAIN_PATH:-${CONDA_PREFIX:-}}
export CONDA_EVAL_PATH=${CONDA_EVAL_PATH:-${CONDA_TRAIN_PATH}}
export CONDA_ENV_PATH=${CONDA_ENV_PATH:-${CONDA_TRAIN_PATH}}

activate_eval_env() {
  export CONDA_ENV_PATH="${CONDA_EVAL_PATH}"
  export PATH="${CONDA_EVAL_PATH}/bin:${PATH}"
  unset PYTHONPATH
  export PYTHONNOUSERSITE=1
}

activate_train_env() {
  export CONDA_ENV_PATH="${CONDA_TRAIN_PATH}"
  export PATH="${CONDA_TRAIN_PATH}/bin:${PATH}"
  unset PYTHONPATH
  export PYTHONNOUSERSITE=1
}

export HF_HOME=${HF_HOME:-${REPO_ROOT}/.cache/huggingface}
export CKPT_ROOT=${CKPT_ROOT:-${REPO_ROOT}/checkpoints}
export DPO_BASE=${DPO_BASE:-${CKPT_ROOT}/dpo_sft/llama32}
export GAD_SAVE_ROOT=${GAD_SAVE_ROOT:-${CKPT_ROOT}/gad/llama32}

export TRAIN_DATA=${TRAIN_DATA:-${REPO_ROOT}/data/ultrafeedback_b1/b1_train_chosen_10000.parquet}
export TRAIN_DATA_MSG=${TRAIN_DATA_MSG:-${REPO_ROOT}/data/ultrafeedback_b1/b1_train_chosen_10000.messages.parquet}
export VAL_DATA=${VAL_DATA:-${REPO_ROOT}/data/ultrafeedback_b1/b1_val_chosen_512.parquet}

export JUDGE_MODEL=${JUDGE_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
export THIRD_PARTY_DIR=${THIRD_PARTY_DIR:-third_party/evals}

mkdir -p "${HF_HOME}" "${DPO_BASE}" "${GAD_SAVE_ROOT}" "${REPO_ROOT}/logs_v1"

# Prefer HF hub IDs; override with local paths via env if needed.
export LLAMA32_1B_PATH=${LLAMA32_1B_PATH:-meta-llama/Llama-3.2-1B}
export LLAMA32_3B_PATH=${LLAMA32_3B_PATH:-meta-llama/Llama-3.2-3B}

llama32_model_path() {
  local size="$1"
  case "${size}" in
    1b|1B) echo "${LLAMA32_1B_PATH}" ;;
    3b|3B) echo "${LLAMA32_3B_PATH}" ;;
    *) echo "ERROR: unknown size ${size}" >&2; return 1 ;;
  esac
}

llama32_sft_lr() {
  local size="$1"
  case "${size}" in
    1b|1B) echo "8e-5" ;;
    3b|3B) echo "5e-5" ;;
    *) echo "5e-6" ;;
  esac
}

llama32_exp_suffix() {
  local size="$1"
  case "${size}" in
    1b|1B) echo "llama32_1b" ;;
    3b|3B) echo "llama32_3b" ;;
    *) echo "llama32_${size}" ;;
  esac
}

resolve_tokenizer_path() {
  local model="$1"
  case "${model}" in
    *Llama-3.2-1B*|*Llama-3.2-1b*)
      if [[ "${model}" == *Instruct* ]]; then echo "${model}"; else echo "${LLAMA32_1B_TOKENIZER_PATH:-meta-llama/Llama-3.2-1B-Instruct}"; fi ;;
    *Llama-3.2-3B*|*Llama-3.2-3b*)
      if [[ "${model}" == *Instruct* ]]; then echo "${model}"; else echo "${LLAMA32_3B_TOKENIZER_PATH:-meta-llama/Llama-3.2-3B-Instruct}"; fi ;;
    *) echo "${model}" ;;
  esac
}

llama32_tokenizer_hydra_args() {
  local model="$1" tokenizer
  tokenizer=$(resolve_tokenizer_path "${model}")
  if [[ "${tokenizer}" != "${model}" ]]; then echo "model.tokenizer_path=${tokenizer}"; fi
}

llama32_actor_tokenizer_hydra_args() {
  local model="$1" tokenizer
  tokenizer=$(resolve_tokenizer_path "${model}")
  if [[ "${tokenizer}" != "${model}" ]]; then echo "actor_rollout_ref.model.tokenizer_path=${tokenizer}"; fi
}
