#!/usr/bin/env bash
#SBATCH --job-name=eval_lighteval_n1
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

# =========================================================================
# LightEval pass@1 (n=1) for Reasoning Table metrics:
#   AIME'24, AIME'25, MATH-500, GPQA-Diamond
#
# Protocol (aligned with historical outputs/hpd_eval_lighteval/* summaries):
#   - backend: lighteval vllm
#   - every benchmark: n=1 (single sample pass@1)
#   - tasks: aime24|0, aime25|0, math_500|0, gpqa:diamond|0
#   - temperature=0.7, top_p=0.95, max_model_len=32768
#
# Usage:
#   MODEL_PATH=/path/to/hf_or_ckpt RUN_NAME=my_tag \
#     sbatch recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm
#
#   # or positional:
#   sbatch recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm /path/to/model
#
# Results:
#   outputs/hpd_eval_lighteval/<RUN_NAME>/hpd_align_summary.txt
#   Score is 0–1; fill table as percentage (×100).
#
# Notes:
#   - Llama Base needs chat template (use _prepared_models/Llama_32_*_chatml).
#   - Do NOT use benchmark key "math" (must be "math500").
#   - This is LightEval n=1, NOT HPD avg@4/avg@8 (run_eval_hpd.sh).
# =========================================================================

set -eo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
MERGE_ENV=${MERGE_ENV:-${CONDA_TRAIN_PATH}}
EVAL_ENV=${EVAL_ENV:-${CONDA_EVAL_PATH}}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-0}
MODEL_PATH=${MODEL_PATH:-${1:-}}
MODE=${MODE:-hpd_align}
EVAL_SOURCE=${EVAL_SOURCE:-lighteval_table_n1}
SAVE_DETAILS=${SAVE_DETAILS:-0}
DRY_RUN=${DRY_RUN:-0}

# Match historical LightEval output layout.
OUT_DIR=${OUT_DIR:-${REPO_ROOT}/outputs/hpd_eval_lighteval}

HF_HOME=${HF_HOME:-${HF_HOME:-$REPO_ROOT/.cache/huggingface}}
HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}

# ---- Locked Table-1 LightEval n=1 protocol (do not override casually) ----
# All four table columns; never use bare "math".
BENCHMARKS="aime24 aime25 math500 gpqa"
AIME24_N=1
AIME25_N=1
MATH500_N=1
GPQA_N=1
TASK_AIME24="aime24|0"
TASK_AIME25="aime25|0"
TASK_MATH500="math_500|0"
TASK_GPQA="gpqa:diamond|0"
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.95}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-10240}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
SEED=${SEED:-42}
# New LightEval API: n is always effective 1; keep legacy off.
LIGHTEVAL_USE_LEGACY_GEN_ARGS=0

if [[ -z "${MODEL_PATH}" ]]; then
  echo "ERROR: MODEL_PATH is required." >&2
  echo "Usage: MODEL_PATH=/path/to/model sbatch recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm" >&2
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

export LIGHTEVAL_USE_LEGACY_GEN_ARGS
export BENCHMARKS
export TASK_AIME24 TASK_AIME25 TASK_MATH500 TASK_GPQA
export AIME24_N AIME25_N MATH500_N GPQA_N
export TEMPERATURE TOP_P MAX_RESPONSE_LEN MAX_MODEL_LEN SEED
export OUT_DIR HF_HOME HF_DATASETS_CACHE HF_HUB_CACHE

if [[ -z "${RUN_NAME:-}" ]]; then
  model_base=$(basename "${MODEL_EVAL_PATH}")
  model_parent=$(basename "$(dirname "${MODEL_EVAL_PATH}")")
  model_tag="${model_parent}_${model_base}"
  step_tag=$(echo "${MODEL_EVAL_PATH}" | sed -n 's#.*\(global_step_[0-9]\+\).*#\1#p')
  if [[ -n "${step_tag}" ]]; then
    model_tag="${step_tag}_${model_tag}"
  fi
  model_tag="$(echo "${model_tag}" | tr '/ ' '__')"
  export RUN_NAME="table_n1_${model_tag}"
fi

echo "[phase2] LightEval n=1 table eval in EVAL_ENV"
conda activate "${EVAL_ENV}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
mkdir -p "${OUT_DIR}" "${HF_HOME}" "${HF_DATASETS_CACHE}" "${HF_HUB_CACHE}"

echo "[info] host=$(hostname)"
echo "[info] job_id=${SLURM_JOB_ID:-manual}"
echo "[info] protocol=LightEval pass@1 n=1"
echo "[info] benchmarks=${BENCHMARKS}"
echo "[info] n: aime24=${AIME24_N} aime25=${AIME25_N} math500=${MATH500_N} gpqa=${GPQA_N}"
echo "[info] model_path=${MODEL_PATH}"
echo "[info] model_eval_path=${MODEL_EVAL_PATH}"
echo "[info] run_name=${RUN_NAME}"
echo "[info] out_dir=${OUT_DIR}"
echo "[info] temp/top_p/max_model_len=${TEMPERATURE}/${TOP_P}/${MAX_MODEL_LEN}"
nvidia-smi || true

cmd=(bash "${REPO_ROOT}/recipe/TOLD/reasoning/eval/submit_hpd_lighteval.slurm" "${MODE}" "${MODEL_EVAL_PATH}")
echo "[info] cmd: ${cmd[*]}"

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
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN}" \
TEMPERATURE="${TEMPERATURE}" \
TOP_P="${TOP_P}" \
BENCHMARKS="${BENCHMARKS}" \
AIME24_N="${AIME24_N}" \
AIME25_N="${AIME25_N}" \
MATH500_N="${MATH500_N}" \
GPQA_N="${GPQA_N}" \
TASK_AIME24="${TASK_AIME24}" \
TASK_AIME25="${TASK_AIME25}" \
TASK_MATH500="${TASK_MATH500}" \
TASK_GPQA="${TASK_GPQA}" \
LIGHTEVAL_USE_LEGACY_GEN_ARGS="${LIGHTEVAL_USE_LEGACY_GEN_ARGS}" \
OUT_DIR="${OUT_DIR}" \
DRY_RUN="${DRY_RUN}" \
"${cmd[@]}"

echo ""
echo "[done] summary: ${OUT_DIR}/${RUN_NAME}/${MODE}_summary.txt"
echo "[done] fill table: score × 100 (e.g. 0.2929 -> 29.29)"
