#!/usr/bin/env bash
#SBATCH --job-name=eval_openr1
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=mg61
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail

CONDA_ENV=${CONDA_ENV:-verl_high}
MODEL_OR_CKPT=${MODEL_OR_CKPT:-}

# Default OpenR1-style benchmark set in this repo
BENCHMARKS=${BENCHMARKS:-"aime24 aime25 math500 gpqa"}
RUN_NAME=${RUN_NAME:-openr1_$(date +%Y%m%d_%H%M%S)}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}

# OpenR1-style decoding defaults
TEMPERATURE=${TEMPERATURE:-0.6}
TOP_P=${TOP_P:-0.95}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-32768}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.8}

# pass@1 estimation sample counts
AIME24_N=${AIME24_N:-64}
AIME25_N=${AIME25_N:-32}
MATH500_N=${MATH500_N:-4}
GPQA_N=${GPQA_N:-8}

PARALLEL_MODE=${PARALLEL_MODE:-auto}
NUM_GPUS=${NUM_GPUS:-1}

TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-false}
MODEL_REVISION=${MODEL_REVISION:-main}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-""}

# Optional
INSTALL_LIGHTEVAL=${INSTALL_LIGHTEVAL:-0}

mkdir -p logs

if [[ -z "${MODEL_OR_CKPT}" ]]; then
  echo "ERROR: MODEL_OR_CKPT is required." >&2
  echo "Example: MODEL_OR_CKPT=/path/to/model sbatch recipe/TOLD/reasoning/eval/submit_openr1.slurm" >&2
  exit 1
fi

if [[ "${MODEL_OR_CKPT}" == /* && ! -e "${MODEL_OR_CKPT}" ]]; then
  echo "ERROR: MODEL_OR_CKPT path does not exist: ${MODEL_OR_CKPT}" >&2
  exit 1
fi

# Activate conda environment
if [[ -n "${CONDA_EXE:-}" ]]; then
  eval "$(${CONDA_EXE} shell.bash hook)"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
  echo "ERROR: conda initialization script not found." >&2
  exit 1
fi
conda activate "${CONDA_ENV}"

echo "[info] Host: $(hostname)"
echo "[info] CUDA_VISIBLE_DEVICES(before): ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true
python -c "import torch; print('[info] torch cuda:', torch.cuda.is_available(), 'num_gpus:', torch.cuda.device_count())"

echo "[info] MODEL_OR_CKPT=${MODEL_OR_CKPT}"
echo "[info] BENCHMARKS=${BENCHMARKS}"
echo "[info] RUN_NAME=${RUN_NAME}"
echo "[info] temp/top_p=${TEMPERATURE}/${TOP_P}"
echo "[info] max_response/max_model=${MAX_RESPONSE_LEN}/${MAX_MODEL_LEN}"

cmd=(bash recipe/TOLD/reasoning/eval/run_openr1.sh "${MODEL_OR_CKPT}")
echo "[info] launch: ${cmd[*]}"

export VISIBLE_DEVICES
export BENCHMARKS
export RUN_NAME
export TEMPERATURE
export TOP_P
export MAX_RESPONSE_LEN
export MAX_MODEL_LEN
export GPU_MEM_UTIL

export AIME24_N
export AIME25_N
export MATH500_N
export GPQA_N

export PARALLEL_MODE
export NUM_GPUS
export TRUST_REMOTE_CODE
export MODEL_REVISION
export SYSTEM_PROMPT
export INSTALL_LIGHTEVAL

"${cmd[@]}" 2>&1 | tee "logs/openr1_eval_${SLURM_JOB_ID}.log"
