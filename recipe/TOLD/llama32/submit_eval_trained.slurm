#!/usr/bin/env bash
#SBATCH --job-name=llama32_eval_trained
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=lp31
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=20G
#SBATCH --time=24:00:00
#SBATCH --output=logs_v1/%x_%j.out
#SBATCH --error=logs_v1/%x_%j.err

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT=${REPO_ROOT:-"${SLURM_SUBMIT_DIR:-}"}
if [[ -z "${REPO_ROOT}" ]]; then
  REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
fi
cd "${REPO_ROOT}"
bash recipe/TOLD/llama32/run_eval_trained_checkpoints.sh
