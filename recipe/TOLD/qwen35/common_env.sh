#!/usr/bin/env bash
# Qwen3.5 experiment paths. Source: source recipe/TOLD/qwen35/common_env.sh

_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_DEFAULT_REPO="$(cd -- "${_SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT=${REPO_ROOT:-${_DEFAULT_REPO}}
export REPO_ROOT

_QWEN35_DIR="${REPO_ROOT}/recipe/TOLD/qwen35"
if [[ -f "${_QWEN35_DIR}/secrets.env" ]]; then
  # shellcheck source=/dev/null
  source "${_QWEN35_DIR}/secrets.env"
fi
export HF_TOKEN=${HF_TOKEN:-}
export HUGGING_FACE_HUB_TOKEN=${HUGGING_FACE_HUB_TOKEN:-${HF_TOKEN}}

export CONDA_ENV_PATH=${CONDA_ENV_PATH:-${CONDA_PREFIX:-}}
export CONDA_EVAL_PATH=${CONDA_EVAL_PATH:-${CONDA_ENV_PATH}}

export HF_HOME=${HF_HOME:-${REPO_ROOT}/.cache/huggingface}
export CKPT_ROOT=${CKPT_ROOT:-${REPO_ROOT}/checkpoints}
export DPO_BASE=${DPO_BASE:-${CKPT_ROOT}/dpo_sft/qwen35}
export GAD_SAVE_ROOT=${GAD_SAVE_ROOT:-${CKPT_ROOT}/gad/qwen35}

export TRAIN_DATA=${TRAIN_DATA:-${REPO_ROOT}/data/ultrafeedback_b1/b1_train_chosen_10000.parquet}
export TRAIN_DATA_MSG=${TRAIN_DATA_MSG:-${REPO_ROOT}/data/ultrafeedback_b1/b1_train_chosen_10000.messages.parquet}
export VAL_DATA=${VAL_DATA:-${REPO_ROOT}/data/ultrafeedback_b1/b1_val_chosen_512.parquet}

# OpenR1 parquet dir (HF hub snapshot path or local). Prefer HF dataset id via prep scripts when possible.
export OPENR1_DATA=${OPENR1_DATA:-${HF_HOME}/hub/datasets--wh-zhu--train_openr1_8k/snapshots/latest/data}

export JUDGE_MODEL=${JUDGE_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
export THIRD_PARTY_DIR=${THIRD_PARTY_DIR:-third_party/evals}

mkdir -p "${HF_HOME}" "${DPO_BASE}" "${GAD_SAVE_ROOT}" "${REPO_ROOT}/logs_v1"

qwen35_model_path() {
  local size="$1"
  case "${size}" in
    0.8b|0.8B|08b) echo "${QWEN35_0_8B_PATH:-Qwen/Qwen3.5-0.8B}" ;;
    4b|4B) echo "${QWEN35_4B_PATH:-Qwen/Qwen3.5-4B}" ;;
    *) echo "ERROR: unknown size ${size} (use 0.8b or 4b)" >&2; return 1 ;;
  esac
}

qwen35_exp_suffix() {
  local size="$1"
  case "${size}" in
    0.8b|0.8B|08b) echo "qwen35_0p8b" ;;
    4b|4B) echo "qwen35_4b" ;;
    *) echo "qwen35_${size}" ;;
  esac
}

resolve_tokenizer_path() {
  echo "$1"
}
