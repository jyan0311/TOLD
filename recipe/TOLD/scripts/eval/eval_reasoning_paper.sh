#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# One-shot wrapper for evaluating all 6 benchmarks with LightEval.
# Benchmarks: aime24 aime25 amc math500 olympiadbench gpqa
#
# Usage:
#   bash recipe/TOLD/scripts/eval/eval_reasoning_paper.sh <MODEL_OR_CKPT> [RUN_NAME]
#
# Example:
#   bash recipe/TOLD/scripts/eval/eval_reasoning_paper.sh /path/to/hf_merge my_all6_run

MODEL_OR_CKPT=${1:-""}
RUN_NAME_ARG=${2:-""}

if [[ -z "${MODEL_OR_CKPT}" ]]; then
  echo "ERROR: MODEL_OR_CKPT is required." >&2
  echo "Usage: bash recipe/TOLD/scripts/eval/eval_reasoning_paper.sh <MODEL_OR_CKPT> [RUN_NAME]" >&2
  exit 1
fi

# Core runtime knobs
export MODE=${MODE:-hpd_align}
export VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}
export BENCHMARKS=${BENCHMARKS:-"aime24 aime25 amc math500 olympiadbench gpqa"}

# Conservative defaults for broad compatibility with newer LightEval versions
export LIGHTEVAL_USE_LEGACY_GEN_ARGS=${LIGHTEVAL_USE_LEGACY_GEN_ARGS:-0}

# Sequence settings (you can override from env)
export MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-4096}
export MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-2048}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
export TP_SIZE=${TP_SIZE:-1}
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}

# Requested avg@k settings (effective_n may become 1 in compatibility mode)
export AIME24_N=${AIME24_N:-4}
export AIME25_N=${AIME25_N:-4}
export AMC_N=${AMC_N:-4}
export MATH500_N=${MATH500_N:-8}
export OLYMPIADBENCH_N=${OLYMPIADBENCH_N:-8}
export GPQA_N=${GPQA_N:-8}

# Optional tokenizer hint.
# Preferred: HF repo id, e.g. TOKENIZER=Qwen/Qwen2.5-3B-Instruct
# Or absolute local path, e.g. TOKENIZER=Qwen/Qwen2.5-3B
# Avoid ~ in downstream model args; main script now expands it.
export TOKENIZER=${TOKENIZER:-""}

if [[ -n "${RUN_NAME_ARG}" ]]; then
  export RUN_NAME="${RUN_NAME_ARG}"
else
  export RUN_NAME=${RUN_NAME:-"${MODE}_all6_$(date +%Y%m%d_%H%M%S)"}
fi

echo "[run] MODE=${MODE}"
echo "[run] MODEL_OR_CKPT=${MODEL_OR_CKPT}"
echo "[run] BENCHMARKS=${BENCHMARKS}"
echo "[run] RUN_NAME=${RUN_NAME}"
echo "[run] LIGHTEVAL_USE_LEGACY_GEN_ARGS=${LIGHTEVAL_USE_LEGACY_GEN_ARGS}"
echo "[run] requested avg@k: AIME24=${AIME24_N}, AIME25=${AIME25_N}, AMC=${AMC_N}, MATH500=${MATH500_N}, OLYMPIADBENCH=${OLYMPIADBENCH_N}, GPQA=${GPQA_N}"

if [[ "${BENCHMARKS}" == *"gpqa"* ]]; then
  echo "[note] gpqa requires gated HF dataset access: https://huggingface.co/datasets/Idavidrein/gpqa"
fi

bash "${SCRIPT_DIR}/eval_reasoning.sh" "${MODE}" "${MODEL_OR_CKPT}"
