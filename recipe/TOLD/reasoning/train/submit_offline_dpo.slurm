#!/usr/bin/env bash
#SBATCH --job-name=dpo_1p5b_offline_1ep
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=lp31
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs_STN/%x_%j.out
#SBATCH --error=logs_STN/%x_%j.err

set -eo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
CONDA_ENV_PATH=${CONDA_ENV_PATH:-${CONDA_TRAIN_PATH}}
HF_HOME=${HF_HOME:-/scratch/mg61/$USER/hf_cache}

MODEL_PATH=${MODEL_PATH:-$REPO_ROOT/checkpoints/IGD_Full_Train/sft_continue_qwen25_1p5b_from_hfmerge_2ep/global_step_1000/hf_merge}
REF_MODEL_PATH=${REF_MODEL_PATH:-$MODEL_PATH}
DATA_PATH=${DATA_PATH:-$REPO_ROOT/data/openr1_8k_dpo_qwen25_1p5b_sftwarm/merged_all.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO_ROOT/checkpoints/DPO_Train/dpo_1p5b_offline_from_sftcontinue1000_1ep}

BETA=${BETA:-0.1}
SFT_WEIGHT=${SFT_WEIGHT:-0.0}
DPO_WEIGHT=${DPO_WEIGHT:-1.0}
DPO_LOSS_TYPE=${DPO_LOSS_TYPE:-sigmoid}
LR=${LR:-5e-7}
EPOCHS=${EPOCHS:-1}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-512}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
SAVE_STEPS=${SAVE_STEPS:-500}
LOGGING_STEPS=${LOGGING_STEPS:-1}
WARMUP_RATIO=${WARMUP_RATIO:-0.1}
SEED=${SEED:-42}

mkdir -p "${HF_HOME}" logs_STN
cd "${REPO_ROOT}"

set +u
if [[ -n "${CONDA_EXE:-}" ]]; then
  eval "$("${CONDA_EXE}" shell.bash hook)"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "/scratch/mg61/jyan0311/conda3/etc/profile.d/conda.sh" ]]; then
  source "/scratch/mg61/jyan0311/conda3/etc/profile.d/conda.sh"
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
export PYTHONUNBUFFERED=1
export HF_HOME
export TRANSFORMERS_CACHE=${HF_HOME}
export WANDB_DISABLED=true

VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"

echo "[info] Host: $(hostname)"
echo "[info] REPO_ROOT=${REPO_ROOT}"
echo "[info] CONDA_ENV_PATH=${CONDA_ENV_PATH}"
echo "[info] HF_HOME=${HF_HOME}"
echo "[info] MODEL_PATH=${MODEL_PATH}"
echo "[info] REF_MODEL_PATH=${REF_MODEL_PATH}"
echo "[info] DATA_PATH=${DATA_PATH}"
echo "[info] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[info] beta=${BETA} sft_weight=${SFT_WEIGHT} dpo_weight=${DPO_WEIGHT} dpo_loss_type=${DPO_LOSS_TYPE}"
echo "[info] EPOCHS=${EPOCHS}, BATCH_SIZE=${BATCH_SIZE}, GRAD_ACCUM=${GRAD_ACCUM}"
echo "[info] max_prompt_length=${MAX_PROMPT_LENGTH}, max_response_length=${MAX_RESPONSE_LENGTH}"
echo "[info] VISIBLE_DEVICES=${VISIBLE_DEVICES}"
nvidia-smi || true

python3 -u recipe/TOLD/reasoning/train/run_offline_dpo.py \
  --model_path "${MODEL_PATH}" \
  --ref_model_path "${REF_MODEL_PATH}" \
  --data_path "${DATA_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --beta "${BETA}" \
  --sft_weight "${SFT_WEIGHT}" \
  --dpo_weight "${DPO_WEIGHT}" \
  --dpo_loss_type "${DPO_LOSS_TYPE}" \
  --lr "${LR}" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --grad_accum "${GRAD_ACCUM}" \
  --max_prompt_length "${MAX_PROMPT_LENGTH}" \
  --max_response_length "${MAX_RESPONSE_LENGTH}" \
  --save_steps "${SAVE_STEPS}" \
  --logging_steps "${LOGGING_STEPS}" \
  --warmup_ratio "${WARMUP_RATIO}" \
  --seed "${SEED}"
