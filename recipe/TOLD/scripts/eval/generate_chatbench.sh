#!/usr/bin/env bash
set -euo pipefail

# =========================================================================
# Chat Benchmark - Offline Generation Stage
# Directly loads model via vLLM.LLM, no API server required.
#
# Usage:
#   bash recipe/TOLD/scripts/eval/generate_chatbench.sh <STUDENT_MODEL_OR_CKPT> [TAG]
#
# Required env:
#   (None - runs locally)
# =========================================================================

STUDENT_MODEL_OR_CKPT=${1:-""}
TAG=${2:-""}

if [[ -z "${STUDENT_MODEL_OR_CKPT}" ]]; then
  echo "ERROR: STUDENT_MODEL_OR_CKPT is required." >&2
  exit 1
fi

# ========== 环境变量默认值 ==========
OUT_DIR=${OUT_DIR:-outputs/chatbench_eval}
THIRD_PARTY_DIR=${THIRD_PARTY_DIR:-third_party/evals}
LIMIT=${LIMIT:--1}
RUN_ALPACA=${RUN_ALPACA:-1}
RUN_ARENA=${RUN_ARENA:-1}
RUN_MT=${RUN_MT:-1}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-4096}
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.95}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}

mkdir -p "${OUT_DIR}" "${THIRD_PARTY_DIR}"

REPO_ROOT=${REPO_ROOT:-$(pwd)}
if [[ -f "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh"
fi

# ========== 模型路径解析 ==========
is_merged_model_ready() {
  local merged_dir="$1"
  [[ -f "${merged_dir}/config.json" ]] && \
    ( ls "${merged_dir}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${merged_dir}/pytorch_model.bin" ]] )
}

merge_fsdp_with_retry() {
  local local_dir="$1"
  local target_dir="$2"
  local retries=${MERGE_RETRIES:-6}
  local sleep_sec=${MERGE_RETRY_SLEEP_SEC:-20}
  local attempt
  local merge_py="python3"
  if [[ -n "${CONDA_TRAIN_PATH:-}" && -x "${CONDA_TRAIN_PATH}/bin/python3" ]]; then
    merge_py="${CONDA_TRAIN_PATH}/bin/python3"
  fi

  for ((attempt=1; attempt<=retries; attempt++)); do
    rm -rf "${target_dir}"
    if "${merge_py}" -m verl.model_merger merge --backend fsdp --local_dir "${local_dir}" --target_dir "${target_dir}" >&2; then
      if is_merged_model_ready "${target_dir}"; then
        return 0
      fi
    fi

    if [[ "${attempt}" -lt "${retries}" ]]; then
      echo "[merge] attempt ${attempt}/${retries} failed for ${local_dir}; sleep ${sleep_sec}s and retry..." >&2
      sleep "${sleep_sec}"
    fi
  done

  return 1
}

find_previous_actor_checkpoint() {
  local actor_dir="$1"
  local step_dir
  step_dir=$(dirname "${actor_dir}")
  local ckpt_root
  ckpt_root=$(dirname "${step_dir}")

  if [[ ! -d "${ckpt_root}" ]]; then
    return 1
  fi

  local candidate
  for candidate in $(ls -d "${ckpt_root}"/global_step_* 2>/dev/null | sort -Vr); do
    if [[ "${candidate}/actor" == "${actor_dir}" ]]; then
      continue
    fi
    if [[ -f "${candidate}/actor/fsdp_config.json" ]]; then
      echo "${candidate}/actor"
      return 0
    fi
  done

  return 1
}

resolve_model_path() {
  local input_path="$1"
  if [[ -d "${input_path}" || -f "${input_path}" ]]; then
    input_path="$(realpath "${input_path}")"
  fi
  
  if is_merged_model_ready "${input_path}"; then
    echo "${input_path}"; return
  fi
  if [[ -f "${input_path}/fsdp_config.json" ]]; then
    local merged="${input_path}/hf_merge"
    if ! is_merged_model_ready "${merged}"; then
      if ! merge_fsdp_with_retry "${input_path}" "${merged}"; then
        local prev_actor=""
        prev_actor=$(find_previous_actor_checkpoint "${input_path}" || true)
        if [[ -n "${prev_actor}" ]]; then
          echo "[merge] WARNING: failed to merge ${input_path}; fallback to previous checkpoint actor ${prev_actor}" >&2
          local prev_merged="${prev_actor}/hf_merge"
          if ! is_merged_model_ready "${prev_merged}"; then
            if ! merge_fsdp_with_retry "${prev_actor}" "${prev_merged}"; then
              echo "[merge] ERROR: fallback merge also failed: ${prev_actor}" >&2
              return 1
            fi
          fi
          echo "${prev_merged}"; return
        fi

        echo "[merge] ERROR: failed to merge actor checkpoint ${input_path}" >&2
        return 1
      fi
    fi
    echo "${merged}"; return
  fi
  if [[ -f "${input_path}/actor/fsdp_config.json" ]]; then
    local actor="${input_path}/actor"
    local merged="${actor}/hf_merge"
    if ! is_merged_model_ready "${merged}"; then
      if ! merge_fsdp_with_retry "${actor}" "${merged}"; then
        echo "[merge] ERROR: failed to merge actor checkpoint ${actor}" >&2
        return 1
      fi
    fi
    echo "${merged}"; return
  fi
  local latest="${input_path}/latest_checkpointed_iteration.txt"
  if [[ -f "${latest}" ]]; then
    local step=$(cat "${latest}")
    local actor="${input_path}/global_step_${step}/actor"
    local merged="${actor}/hf_merge"
    if ! is_merged_model_ready "${merged}"; then
      if ! merge_fsdp_with_retry "${actor}" "${merged}"; then
        echo "[merge] ERROR: failed to merge latest actor checkpoint ${actor}" >&2
        return 1
      fi
    fi
    echo "${merged}"; return
  fi
  echo "${input_path}"
}

STUDENT_MODEL_PATH=$(resolve_model_path "${STUDENT_MODEL_OR_CKPT}")
TOKENIZER_PATH=${TOKENIZER_PATH:-$(resolve_tokenizer_path "${STUDENT_MODEL_PATH}")}
TOKENIZER_ARGS=()
if [[ "${TOKENIZER_PATH}" != "${STUDENT_MODEL_PATH}" ]]; then
  TOKENIZER_ARGS=(--tokenizer_path "${TOKENIZER_PATH}")
fi
if [[ -z "${TAG}" ]]; then
  TAG=$(basename "${STUDENT_MODEL_PATH}")
  TAG=${TAG//\//_}
fi

# ========== 依赖克隆 ==========
clone_if_missing() {
  local repo="$1" dir="$2"
  if [[ ! -d "${dir}/.git" ]]; then
    git clone --depth 1 "${repo}" "${dir}"
  fi
}
clone_if_missing https://github.com/lm-sys/FastChat "${THIRD_PARTY_DIR}/FastChat"
clone_if_missing https://github.com/lmarena/arena-hard-auto "${THIRD_PARTY_DIR}/arena-hard-auto"
clone_if_missing https://github.com/tatsu-lab/alpaca_eval "${THIRD_PARTY_DIR}/alpaca_eval"

# ========== 输出路径定义 ==========
ALPACA_OUT="${OUT_DIR}/alpacaeval_${TAG}.json"
ARENA_OUT="${THIRD_PARTY_DIR}/arena-hard-auto/data/arena-hard-v2.0/model_answer/${TAG}.jsonl"
MT_OUT="${THIRD_PARTY_DIR}/FastChat/fastchat/llm_judge/data/mt_bench/model_answer/${TAG}.jsonl"

GEN_SCRIPT="recipe/TOLD/scripts/eval/generate_local_answers.py"

echo "============================================"
echo " Chat Benchmark - OFFLINE GENERATION"
echo " Model: ${STUDENT_MODEL_PATH}"
if [[ ${#TOKENIZER_ARGS[@]} -gt 0 ]]; then
  echo " Tokenizer: ${TOKENIZER_PATH}"
fi
echo " Tag:   ${TAG}"
echo " Output: ${OUT_DIR}"
echo " Decode: temp=${TEMPERATURE}, top_p=${TOP_P}, max_tokens=${MAX_NEW_TOKENS}"
echo "============================================"

if [[ "${RUN_ALPACA}" == "1" ]]; then
  echo "[AlpacaEval] Generating..."
  python3 "${GEN_SCRIPT}" \
    --model_path "${STUDENT_MODEL_PATH}" \
    "${TOKENIZER_ARGS[@]}" \
    --benchmark alpacaeval \
    --third_party_dir "${THIRD_PARTY_DIR}" \
    --output_path "${ALPACA_OUT}" \
    --max_tokens "${MAX_NEW_TOKENS}" \
    --temperature "${TEMPERATURE}" \
    --top_p "${TOP_P}" \
    --limit "${LIMIT}" \
    --gpu_memory_utilization "${GPU_MEM_UTIL}" \
    --max_model_len "${MAX_MODEL_LEN}" \
    --tag "${TAG}"
fi

if [[ "${RUN_ARENA}" == "1" ]]; then
  echo "[Arena-Hard] Generating..."
  mkdir -p "$(dirname "${ARENA_OUT}")"
  python3 "${GEN_SCRIPT}" \
    --model_path "${STUDENT_MODEL_PATH}" \
    "${TOKENIZER_ARGS[@]}" \
    --benchmark arena-hard \
    --third_party_dir "${THIRD_PARTY_DIR}" \
    --output_path "${ARENA_OUT}" \
    --max_tokens "${MAX_NEW_TOKENS}" \
    --temperature "${TEMPERATURE}" \
    --top_p "${TOP_P}" \
    --limit "${LIMIT}" \
    --gpu_memory_utilization "${GPU_MEM_UTIL}" \
    --max_model_len "${MAX_MODEL_LEN}" \
    --tag "${TAG}"
fi

if [[ "${RUN_MT}" == "1" ]]; then
  echo "[MT-Bench] Generating (multi-turn)..."
  mkdir -p "$(dirname "${MT_OUT}")"
  python3 "${GEN_SCRIPT}" \
    --model_path "${STUDENT_MODEL_PATH}" \
    "${TOKENIZER_ARGS[@]}" \
    --benchmark mt-bench \
    --third_party_dir "${THIRD_PARTY_DIR}" \
    --output_path "${MT_OUT}" \
    --max_tokens "${MAX_NEW_TOKENS}" \
    --temperature "${TEMPERATURE}" \
    --top_p "${TOP_P}" \
    --limit "${LIMIT}" \
    --gpu_memory_utilization "${GPU_MEM_UTIL}" \
    --max_model_len "${MAX_MODEL_LEN}" \
    --tag "${TAG}"
fi

echo "✅ Generation complete. Files saved to:"
echo "   AlpacaEval : ${ALPACA_OUT}"
echo "   Arena-Hard : ${ARENA_OUT}"
echo "   MT-Bench   : ${MT_OUT}"
echo "📌 Next: Run run_judge_chatbench.sh with the same TAG and OUT_DIR"