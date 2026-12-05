#!/usr/bin/env bash
set -euo pipefail

CACHE_ROOT=${CACHE_ROOT:-${HF_HOME:-$REPO_ROOT/.cache/huggingface}}
export CACHE_ROOT
export HF_HOME=${HF_HOME:-"${CACHE_ROOT}"}

export MODEL_PATH=${MODEL_PATH:-"${CACHE_ROOT}/Llama_32_1B"}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-told_seqkd_bt_llama32_1b_openr1}
export WANDB_PROJECT=${WANDB_PROJECT:-TOLD_IGD}

exec bash recipe/TOLD_IGD/train/run_sft_then_igd.sh "$@"
