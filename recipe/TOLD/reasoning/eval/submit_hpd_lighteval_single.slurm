#!/usr/bin/env bash
#SBATCH --job-name=eval_single_lighteval
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=mg61
#SBATCH --nodelist=m3u[000-008]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=20G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
MERGE_ENV=${MERGE_ENV:-${CONDA_TRAIN_PATH}}
EVAL_ENV=${EVAL_ENV:-${CONDA_EVAL_PATH}}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}
MODEL_PATH=${MODEL_PATH:-${1:-}}
MODE=${MODE:-${2:-hpd_align}}
EVAL_SOURCE=${EVAL_SOURCE:-single_model_slurm}
SAVE_DETAILS=${SAVE_DETAILS:-0}
DRY_RUN=${DRY_RUN:-0}
OUT_DIR=${OUT_DIR:-${REPO_ROOT}/outputs/hpd_eval_lighteval}

# Force user-writable HF caches to avoid permission issues on shared cache dirs.
HF_HOME=${HF_HOME:-${HF_HOME:-$REPO_ROOT/.cache/huggingface}}
HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}

if [[ -z "${MODEL_PATH}" ]]; then
  echo "ERROR: MODEL_PATH is required." >&2
  echo "Usage: sbatch recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm <MODEL_PATH> [MODE]" >&2
  exit 1
fi

mkdir -p "${REPO_ROOT}/logs"

init_conda() {
  if [[ -n "${CONDA_EXE:-}" ]]; then
    eval "$(${CONDA_EXE} shell.bash hook)"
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
}

has_hf_weights() {
  local model_dir="$1"
  if ls "${model_dir}"/model*.safetensors >/dev/null 2>&1; then
    return 0
  fi
  if [[ -f "${model_dir}/pytorch_model.bin" ]]; then
    return 0
  fi
  return 1
}

is_valid_hf_dir() {
  local model_dir="$1"
  [[ -d "${model_dir}" ]] || return 1
  [[ -f "${model_dir}/config.json" ]] || return 1
  has_hf_weights "${model_dir}"
}

merge_to_hf() {
  local local_dir="$1"
  local target_dir="$2"

  if is_valid_hf_dir "${target_dir}"; then
    echo "${target_dir}"
    return
  fi

  echo "[merge] ${local_dir} -> ${target_dir}" >&2
  python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${local_dir}" \
    --target_dir "${target_dir}" >&2

  if ! is_valid_hf_dir "${target_dir}"; then
    echo "ERROR: invalid merged HF dir: ${target_dir}" >&2
    exit 1
  fi

  echo "${target_dir}"
}

resolve_model_eval_path() {
  local input_path="$1"
  local path="$input_path"

  if [[ -e "${path}" ]]; then
    path="$(realpath "${path}")"
  fi

  if is_valid_hf_dir "${path}"; then
    echo "${path}"
    return
  fi

  if [[ -f "${path}/actor/fsdp_config.json" ]]; then
    merge_to_hf "${path}/actor" "${path}/actor/hf_merge"
    return
  fi

  if [[ -f "${path}/fsdp_config.json" ]]; then
    merge_to_hf "${path}" "${path}/hf_merge"
    return
  fi

  local latest_file="${path}/latest_checkpointed_iteration.txt"
  if [[ -f "${latest_file}" ]]; then
    local step
    step=$(cat "${latest_file}")
    local actor_dir="${path}/global_step_${step}/actor"
    if [[ -f "${actor_dir}/fsdp_config.json" ]]; then
      merge_to_hf "${actor_dir}" "${actor_dir}/hf_merge"
      return
    fi
  fi

  echo "ERROR: unsupported MODEL_PATH for eval: ${input_path}" >&2
  echo "Expected HF model dir or FSDP checkpoint dir." >&2
  exit 1
}

init_conda
cd "${REPO_ROOT}"

echo "[phase1] merge/check model in MERGE_ENV"
conda activate "${MERGE_ENV}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1

MODEL_EVAL_PATH="$(resolve_model_eval_path "${MODEL_PATH}")"

# Known compatibility settings for current lighteval/vllm setup.
export LIGHTEVAL_USE_LEGACY_GEN_ARGS=${LIGHTEVAL_USE_LEGACY_GEN_ARGS:-0}
export BENCHMARKS=${BENCHMARKS:-"aime24 aime25 math500 gsm8k gpqa"}
export TASK_AIME24=${TASK_AIME24:-"aime24|0"}
export TASK_AIME25=${TASK_AIME25:-"aime25|0"}
export TASK_MATH500=${TASK_MATH500:-"math_500|0"}
export TASK_GSM8K=${TASK_GSM8K:-"gsm8k|0"}
export TASK_GPQA=${TASK_GPQA:-"gpqa:diamond|0"}
export AIME24_N=${AIME24_N:-1}
export AIME25_N=${AIME25_N:-1}
export MATH500_N=${MATH500_N:-1}
export GSM8K_N=${GSM8K_N:-1}
export GPQA_N=${GPQA_N:-1}
export SEED=${SEED:-42}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}

if [[ -z "${RUN_NAME:-}" ]]; then
  model_base=$(basename "${MODEL_EVAL_PATH}")
  model_parent=$(basename "$(dirname "${MODEL_EVAL_PATH}")")
  model_tag="${model_parent}_${model_base}"
  step_tag=$(echo "${MODEL_EVAL_PATH}" | sed -n 's#.*\(global_step_[0-9]\+\).*#\1#p')
  if [[ -n "${step_tag}" ]]; then
    model_tag="${step_tag}_${model_tag}"
  fi
  model_tag="$(echo "${model_tag}" | tr '/ ' '__')"
  export RUN_NAME="${MODE}_${model_tag}"
fi

echo "[phase2] evaluate model in EVAL_ENV"
conda activate "${EVAL_ENV}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
export OUT_DIR
export HF_HOME
export HF_DATASETS_CACHE
export HF_HUB_CACHE
mkdir -p "${OUT_DIR}" "${HF_HOME}" "${HF_DATASETS_CACHE}" "${HF_HUB_CACHE}"

echo "[info] host=$(hostname)"
echo "[info] job_id=${SLURM_JOB_ID:-manual}"
echo "[info] merge_env=${MERGE_ENV}"
echo "[info] eval_env=${EVAL_ENV}"
echo "[info] mode=${MODE}"
echo "[info] model_path=${MODEL_PATH}"
echo "[info] model_eval_path=${MODEL_EVAL_PATH}"
echo "[info] run_name=${RUN_NAME}"
echo "[info] out_dir=${OUT_DIR}"
echo "[info] hf_home=${HF_HOME}"
echo "[info] hf_datasets_cache=${HF_DATASETS_CACHE}"
echo "[info] python=$(which python3)"
python3 -c "import sys; print('[info] python_version=' + sys.version.split()[0])"
python3 -m pip show lighteval | sed -n '1,6p' || true
nvidia-smi || true

cmd=(bash "${REPO_ROOT}/recipe/TOLD/reasoning/eval/submit_hpd_lighteval.slurm" "${MODE}" "${MODEL_EVAL_PATH}")
echo "[info] cmd: RUN_NAME=${RUN_NAME} EVAL_SOURCE=${EVAL_SOURCE} SAVE_DETAILS=${SAVE_DETAILS} ${cmd[*]}"

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

MODE="${MODE}" \
EVAL_SOURCE="${EVAL_SOURCE}" \
SAVE_DETAILS="${SAVE_DETAILS}" \
VISIBLE_DEVICES="${VISIBLE_DEVICES}" \
RUN_NAME="${RUN_NAME}" \
SEED="${SEED}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
DRY_RUN="${DRY_RUN}" \
"${cmd[@]}"
