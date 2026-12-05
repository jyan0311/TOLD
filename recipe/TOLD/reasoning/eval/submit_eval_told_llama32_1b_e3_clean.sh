#!/usr/bin/env bash
# Submit LightEval n=1 evaluation for TOLD Llama-3.2-1B clean e3 run.
#
# This evaluates job 58131293 output:
#   checkpoints/TOLD/told_llama32_1b_openr1_e3_clean/global_step_2142/actor
#
# Usage:
#   bash recipe/TOLD/reasoning/eval/submit_eval_told_llama32_1b_e3_clean.sh
#
# Optional:
#   DRY_RUN=1 bash recipe/TOLD/reasoning/eval/submit_eval_told_llama32_1b_e3_clean.sh
#   RUN_NAME=my_run_name bash recipe/TOLD/reasoning/eval/submit_eval_told_llama32_1b_e3_clean.sh

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
cd "${REPO_ROOT}"

MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/checkpoints/TOLD/told_llama32_1b_openr1_e3_clean/global_step_2142/actor}"
RUN_NAME="${RUN_NAME:-table_n1_told_llama32_1b_openr1_e3_clean_step2142}"
EVAL_SCRIPT="${REPO_ROOT}/recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm"

if [[ ! -f "${MODEL_PATH}/fsdp_config.json" ]]; then
  echo "ERROR: expected FSDP actor checkpoint not found: ${MODEL_PATH}" >&2
  echo "Missing: ${MODEL_PATH}/fsdp_config.json" >&2
  exit 1
fi

if [[ ! -f "${EVAL_SCRIPT}" ]]; then
  echo "ERROR: eval script not found: ${EVAL_SCRIPT}" >&2
  exit 1
fi

echo "[eval] method=TOLD"
echo "[eval] model=Llama-3.2-1B"
echo "[eval] train_job=58131293"
echo "[eval] checkpoint=${MODEL_PATH}"
echo "[eval] run_name=${RUN_NAME}"
echo "[eval] protocol=LightEval n=1, temp=0.7, top_p=0.95"
echo "[eval] tasks=AIME24 AIME25 MATH-500 GPQA-Diamond"
echo "[eval] summary=outputs/hpd_eval_lighteval/${RUN_NAME}/hpd_align_summary.txt"

export MODEL_PATH RUN_NAME

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] sbatch --export=ALL,MODEL_PATH,RUN_NAME ${EVAL_SCRIPT}"
  exit 0
fi

sbatch --export=ALL,MODEL_PATH,RUN_NAME "${EVAL_SCRIPT}"
