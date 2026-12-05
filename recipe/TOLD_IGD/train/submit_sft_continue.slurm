#!/usr/bin/env bash
#SBATCH --job-name=sft_continue
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=lp31
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=20G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =========================================================================
# Continue OpenR1 SFT from an existing 1-epoch HF checkpoint for N more epochs.
# Saves FSDP weights every epoch, then merges each epoch to hf_merge_epK.
#
# Required env:
#   MODEL_PATH   = existing 1ep hf_merge (init weights)
#   EXPERIMENT_NAME = e.g. seqkd_llama32_1b_openr1_ep2to5
#
# Optional:
#   SFT_EPOCHS=4              # additional epochs (default 4)
#   TRAIN_BATCH_SIZE=16       # steps/ep = ceil(45792/16)=2862
#   SFT_LR=1e-6
#   TRAIN_FILE=...messages.parquet
# =========================================================================

set -eo pipefail
unset PYTHONPATH
export PYTHONNOUSERSITE=1

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
cd "${REPO_ROOT}"
mkdir -p logs

CONDA_ENV=${CONDA_ENV:-verl_high}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"

MODEL_PATH=${MODEL_PATH:?MODEL_PATH (1ep hf_merge) is required}
EXPERIMENT_NAME=${EXPERIMENT_NAME:?EXPERIMENT_NAME is required}
WANDB_PROJECT=${WANDB_PROJECT:-TOLD_IGD}

SFT_EPOCHS=${SFT_EPOCHS:-4}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-4}
SFT_LR=${SFT_LR:-1e-6}
MAX_SFT_LENGTH=${MAX_SFT_LENGTH:-8192}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-12288}

# messages parquet (reuse existing conversion if present)
TRAIN_FILE=${TRAIN_FILE:-${REPO_ROOT}/data/train_openr1_8k/train_openr1_8k_normalized_full.sft_messages.parquet}
if [[ ! -f "${TRAIN_FILE}" ]]; then
  TRAIN_FILE=${REPO_ROOT}/data/gad_openr1/train_openr1_8k_normalized_full.sft_messages.parquet
fi
if [[ ! -f "${TRAIN_FILE}" ]]; then
  echo "ERROR: messages parquet not found. Set TRAIN_FILE=..." >&2
  exit 1
fi

# steps per epoch for save_freq (save once at end of each epoch)
N_ROWS=$(python3 - <<PY
import pandas as pd
print(len(pd.read_parquet("${TRAIN_FILE}", columns=["messages"])))
PY
)
STEPS_PER_EPOCH=$(( (N_ROWS + TRAIN_BATCH_SIZE - 1) / TRAIN_BATCH_SIZE ))
SFT_SAVE_FREQ=${SFT_SAVE_FREQ:-${STEPS_PER_EPOCH}}
SFT_MAX_CKPT=${SFT_MAX_CKPT:-${SFT_EPOCHS}}

CKPT_ROOT=${REPO_ROOT}/checkpoints/${WANDB_PROJECT}/${EXPERIMENT_NAME}

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "ERROR: MODEL_PATH is not a valid HF dir: ${MODEL_PATH}" >&2
  exit 1
fi

if [[ -n "${CONDA_EXE:-}" ]]; then
  eval "$("${CONDA_EXE}" shell.bash hook)"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "/scratch/mg61/jyan0311/conda/etc/profile.d/conda.sh" ]]; then
  source "/scratch/mg61/jyan0311/conda/etc/profile.d/conda.sh"
fi
conda activate "${CONDA_ENV}"

N_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count() or 1)")

echo "[info] host=$(hostname) job=${SLURM_JOB_ID:-local}"
echo "[info] init MODEL_PATH=${MODEL_PATH}"
echo "[info] EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "[info] extra_epochs=${SFT_EPOCHS} rows=${N_ROWS} batch=${TRAIN_BATCH_SIZE}"
echo "[info] steps_per_epoch=${STEPS_PER_EPOCH} save_freq=${SFT_SAVE_FREQ} max_ckpt=${SFT_MAX_CKPT}"
echo "[info] ckpt_root=${CKPT_ROOT}"
nvidia-smi || true

torchrun --standalone --nnodes=1 --nproc-per-node="${N_GPUS}" \
  -m verl.trainer.sft_trainer \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${TRAIN_FILE}" \
  data.train_batch_size=${TRAIN_BATCH_SIZE} \
  data.micro_batch_size_per_gpu=${MICRO_BATCH_SIZE} \
  data.max_length=${MAX_SFT_LENGTH} \
  data.max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU} \
  data.truncation=right \
  data.messages_key=messages \
  model.path="${MODEL_PATH}" \
  model.use_remove_padding=True \
  optim.lr=${SFT_LR} \
  optim.lr_scheduler_type=cosine \
  optim.min_lr_ratio=0.1 \
  trainer.logger='[console,wandb]' \
  trainer.project_name=${WANDB_PROJECT} \
  trainer.experiment_name=${EXPERIMENT_NAME} \
  trainer.n_gpus_per_node=${N_GPUS} \
  trainer.nnodes=1 \
  trainer.total_epochs=${SFT_EPOCHS} \
  trainer.save_freq=${SFT_SAVE_FREQ} \
  trainer.max_ckpt_to_keep=${SFT_MAX_CKPT} \
  trainer.resume_mode=auto \
  trainer.test_freq=-1 \
  2>&1 | tee "logs/${EXPERIMENT_NAME}_${SLURM_JOB_ID:-local}.log"

# Merge each epoch checkpoint: global_step_{k*STEPS} -> hf_merge_ep{1+k}
# This run's epoch i corresponds to cumulative epoch (1+i) if init was 1ep.
echo "[merge] merging per-epoch FSDP checkpoints to HF"
for step_dir in $(ls -d "${CKPT_ROOT}"/global_step_* 2>/dev/null | sort -V); do
  step=$(basename "${step_dir}" | sed 's/global_step_//')
  # epoch index within this run (1..SFT_EPOCHS)
  ep_in_run=$(( (step + STEPS_PER_EPOCH - 1) / STEPS_PER_EPOCH ))
  # cumulative epoch assuming init was 1ep SFT
  cum_ep=$(( 1 + ep_in_run ))
  target="${CKPT_ROOT}/hf_merge_ep${cum_ep}"
  if [[ -f "${target}/config.json" ]]; then
    echo "[merge] skip existing ${target}"
    continue
  fi
  echo "[merge] ${step_dir} -> ${target} (cumulative epoch ${cum_ep})"
  python3 -m verl.model_merger merge \
    --backend fsdp --local_dir "${step_dir}" --target_dir "${target}"
done

# Also point hf_merge to the last cumulative epoch for convenience
LAST_EP=$(( 1 + SFT_EPOCHS ))
if [[ -d "${CKPT_ROOT}/hf_merge_ep${LAST_EP}" ]]; then
  ln -sfn "${CKPT_ROOT}/hf_merge_ep${LAST_EP}" "${CKPT_ROOT}/hf_merge"
  echo "[merge] hf_merge -> hf_merge_ep${LAST_EP}"
fi

echo "[done] checkpoints under ${CKPT_ROOT}"
ls -la "${CKPT_ROOT}"
