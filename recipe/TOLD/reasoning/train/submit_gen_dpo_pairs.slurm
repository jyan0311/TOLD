#!/usr/bin/env bash
#SBATCH --job-name=gen_rej_openr1
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=lp31
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=20G
#SBATCH --time=12:00:00
#SBATCH --output=logs_v1/%x_%j.out
#SBATCH --error=logs_v1/%x_%j.err

set -eo pipefail

# =========================================================================
# Generate rejected (negative) responses from SFT-warmup model for DPO.
#
# Dataset: wh-zhu/train_openr1_8k (normalized, ~45792 rows)
# Model:   igd_stn_asym_qwen25_1p5b_full_1gpu_frozen_ref_sftwarm/hf_merge
#
# Shard configuration: set SHARD_IDX and NUM_SHARDS before submitting.
# Each shard runs on 1 GPU and writes to a separate JSONL file.
# After all shards finish, merge with:
#   cat data/openr1_8k_dpo_qwen25_1p5b_sftwarm/shard_*.jsonl \
#     > data/openr1_8k_dpo_qwen25_1p5b_sftwarm/openr1_8k_dpo_pairs_full.jsonl
#
# Example submissions (8 shards, 1 GPU each):
#   for i in $(seq 0 7); do
#     SHARD_IDX=$i NUM_SHARDS=8 sbatch recipe/TOLD/reasoning/submit_gen_rejected_openr1.slurm
#   done
# =========================================================================

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
cd "${REPO_ROOT}"

CONDA_ENV_PATH=${CONDA_ENV_PATH:-${CONDA_TRAIN_PATH}}

# ---- Shard config (override via env vars before sbatch) ----
SHARD_IDX=${SHARD_IDX:-0}
NUM_SHARDS=${NUM_SHARDS:-8}

# ---- Model & Data ----
MODEL_PATH=${MODEL_PATH:-${SEQKD_HF_MERGE:-$REPO_ROOT/checkpoints/seqkd/hf_merge}}
DATA_PATH=${DATA_PATH:-data/train_openr1_8k/train_openr1_8k_normalized_full.parquet}

# ---- Output directory ----
# Naming convention: <dataset>_<method>_<model>_<size>
OUTPUT_DIR=${OUTPUT_DIR:-${REPO_ROOT}/data/openr1_8k_dpo_qwen25_1p5b_sftwarm}
OUTPUT_PATH="${OUTPUT_DIR}/shard_${SHARD_IDX}_of_${NUM_SHARDS}.jsonl"

# ---- Generation hyperparams (match IGD neg sampling) ----
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-8192}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-0.9}
TOP_K=${TOP_K:--1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
BATCH_SIZE=${BATCH_SIZE:-128}

# ---- HF cache on local /tmp to avoid shared disk issues ----
export HF_HOME=/tmp/hf_cache_gen_rej_${SHARD_IDX}
export TRANSFORMERS_CACHE=${HF_HOME}
export VLLM_CACHE=${HF_HOME}
mkdir -p "${HF_HOME}"

# ---- conda init ----
set +u
if [[ -n "${CONDA_EXE:-}" ]]; then
  eval "$("${CONDA_EXE}" shell.bash hook)"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "/scratch/mg61/jyan0311/conda/etc/profile.d/conda.sh" ]]; then
  source "/scratch/mg61/jyan0311/conda/etc/profile.d/conda.sh"
else
  echo "ERROR: conda initialization script not found." >&2
  exit 1
fi
conda activate "${CONDA_ENV_PATH}"
set -u

unset PYTHONPATH
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}

mkdir -p "${OUTPUT_DIR}"
mkdir -p logs

echo "[info] Host: $(hostname)"
echo "[info] SLURM_JOB_ID: ${SLURM_JOB_ID:-manual}"
echo "[info] SHARD_IDX: ${SHARD_IDX} / NUM_SHARDS: ${NUM_SHARDS}"
echo "[info] MODEL_PATH: ${MODEL_PATH}"
echo "[info] DATA_PATH: ${DATA_PATH}"
echo "[info] OUTPUT_PATH: ${OUTPUT_PATH}"
echo "[info] MAX_NEW_TOKENS: ${MAX_NEW_TOKENS}  TEMPERATURE: ${TEMPERATURE}  TOP_P: ${TOP_P}  TOP_K: ${TOP_K}"
echo "[info] GPU_MEM_UTIL: ${GPU_MEM_UTIL}  MAX_MODEL_LEN: ${MAX_MODEL_LEN}  BATCH_SIZE: ${BATCH_SIZE}"
nvidia-smi || true
python3 -c "import torch; print('[info] torch cuda:', torch.cuda.is_available(), 'num_gpus:', torch.cuda.device_count())"

# Remove old shard output if exists (avoid appending to stale data)
rm -f "${OUTPUT_PATH}"

python3 recipe/TOLD/reasoning/data/gen_dpo_pairs.py \
    --model_path "${MODEL_PATH}" \
    --data_path "${DATA_PATH}" \
    --output_path "${OUTPUT_PATH}" \
    --shard_idx "${SHARD_IDX}" \
    --num_shards "${NUM_SHARDS}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --temperature "${TEMPERATURE}" \
    --top_p "${TOP_P}" \
    --top_k "${TOP_K}" \
    --gpu_memory_utilization "${GPU_MEM_UTIL}" \
    --max_model_len "${MAX_MODEL_LEN}" \
    --batch_size "${BATCH_SIZE}"

echo "[done] Shard ${SHARD_IDX}/${NUM_SHARDS} complete. Output: ${OUTPUT_PATH}"
wc -l "${OUTPUT_PATH}"
