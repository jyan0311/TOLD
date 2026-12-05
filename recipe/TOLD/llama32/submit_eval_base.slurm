#!/usr/bin/env bash
# Submit Llama-3.2 Base chat eval via TOLD pipeline.
#
# Usage:
#   sbatch recipe/TOLD/llama32/submit_eval_base.slurm              # resume (default)
#   sbatch --export=ALL,MODE=judge_1b recipe/TOLD/llama32/submit_eval_base.slurm
#   sbatch --export=ALL,MODE=judge_3b_mt recipe/TOLD/llama32/submit_eval_base.slurm
#SBATCH --job-name=told_eval_base
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=lp31
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs_v1/told_eval_base_%j.out
#SBATCH --error=logs_v1/told_eval_base_%j.err

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT=${REPO_ROOT:-"${SLURM_SUBMIT_DIR:-}"}
if [[ -z "${REPO_ROOT}" ]]; then
  REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
fi
cd "${REPO_ROOT}"

MODE=${MODE:-resume}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}

bash recipe/TOLD/llama32/run_eval_llama32_resume.sh
