#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOLD_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd -- "${TOLD_ROOT}/../.." && pwd)"
cd "${REPO_ROOT}"

# Prefer eval env (verl_eval) over training env (verl_high).
_EVAL_ENV="${CONDA_EVAL_PATH:-${CONDA_ENV_PATH:-}}"
if [[ -n "${_EVAL_ENV}" && -x "${_EVAL_ENV}/bin/python3" ]]; then
  export CONDA_ENV_PATH="${_EVAL_ENV}"
  export PATH="${_EVAL_ENV}/bin:${PATH}"
  unset PYTHONPATH
  export PYTHONNOUSERSITE=1
fi

if ! python3 -c "import vllm, packaging" >/dev/null 2>&1; then
  echo "ERROR: Python env missing required packages (vllm, packaging)." >&2
  echo "Run: source recipe/TOLD/llama32/common_env.sh && activate_eval_env" >&2
  exit 1
fi

STUDENT_MODEL_OR_CKPT=${1:-""}
TAG=${2:-""}

if [[ -z "${STUDENT_MODEL_OR_CKPT}" ]]; then
  echo "ERROR: STUDENT_MODEL_OR_CKPT is required." >&2
  echo "Usage: bash recipe/TOLD/scripts/eval/eval_chat.sh <STUDENT_MODEL_OR_CKPT> [TAG]" >&2
  exit 1
fi

# Judge/teacher model
JUDGE_MODEL=${JUDGE_MODEL:-"Qwen/Qwen3-30B-A3B-Instruct-2507"}

# Eval scope requested: MT-1T, MT-2T, Arena-WR
RUN_ALPACA=${RUN_ALPACA:-1}
RUN_ARENA=${RUN_ARENA:-1}
RUN_MT=${RUN_MT:-1}

OUT_DIR=${OUT_DIR:-"outputs/fastchat_eval"}
THIRD_PARTY_DIR=${THIRD_PARTY_DIR:-"third_party/evals"}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-4096}
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.95}
LIMIT=${LIMIT:--1}

mkdir -p "${OUT_DIR}"

# If TAG not provided, derive from model/ckpt path
if [[ -z "${TAG}" ]]; then
  TAG=$(basename "${STUDENT_MODEL_OR_CKPT}")
  TAG=${TAG//\//_}
fi

GEN_LOG="${OUT_DIR}/gen_${TAG}.log"
JUDGE_LOG="${OUT_DIR}/judge_${TAG}.log"
SUMMARY_JSON="${OUT_DIR}/summary_${TAG}.json"
SUMMARY_TXT="${OUT_DIR}/summary_${TAG}.txt"

ALPACA_STUDENT="${OUT_DIR}/alpacaeval_${TAG}.json"
MT_STUDENT="${THIRD_PARTY_DIR}/FastChat/fastchat/llm_judge/data/mt_bench/model_answer/${TAG}.jsonl"
SKIP_GEN=${SKIP_GEN:-0}
JUDGE_ONLY=${JUDGE_ONLY:-0}

_gen_outputs_ready() {
  local ok=1
  if [[ "${RUN_ALPACA}" == "1" && ! -f "${ALPACA_STUDENT}" ]]; then ok=0; fi
  if [[ "${RUN_MT}" == "1" && ! -f "${MT_STUDENT}" ]]; then ok=0; fi
  [[ "${ok}" == "1" ]]
}

if [[ "${JUDGE_ONLY}" == "1" ]]; then
  SKIP_GEN=1
fi

if [[ "${SKIP_GEN}" != "1" ]] && _gen_outputs_ready; then
  echo "[eval] SKIP Step 1: generation outputs already exist for tag=${TAG}"
  SKIP_GEN=1
fi

# Step 1) Generate model answers (Arena-Hard + MT-Bench)
if [[ "${SKIP_GEN}" == "1" ]]; then
  echo "[eval] Step 1/3 generate answers (skipped)"
else
  echo "[eval] Step 1/3 generate answers"
  RUN_ALPACA="${RUN_ALPACA}" RUN_ARENA="${RUN_ARENA}" RUN_MT="${RUN_MT}" \
  OUT_DIR="${OUT_DIR}" THIRD_PARTY_DIR="${THIRD_PARTY_DIR}" \
  GPU_MEM_UTIL="${GPU_MEM_UTIL}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" TEMPERATURE="${TEMPERATURE}" TOP_P="${TOP_P}" \
  LIMIT="${LIMIT}" TAG="${TAG}" \
  bash "${REPO_ROOT}/recipe/TOLD/scripts/eval/generate_chatbench.sh" "${STUDENT_MODEL_OR_CKPT}" "${TAG}" \
    2>&1 | tee "${GEN_LOG}"
fi

# Step 2) Judge with Qwen3-30B-A3B-Instruct
echo "[eval] Step 2/3 run LLM judge"
JUDGE_MODEL="${JUDGE_MODEL}" RUN_ALPACA="${RUN_ALPACA}" RUN_ARENA="${RUN_ARENA}" RUN_MT="${RUN_MT}" \
OUT_DIR="${OUT_DIR}" THIRD_PARTY_DIR="${THIRD_PARTY_DIR}" \
GPU_MEM_UTIL="${GPU_MEM_UTIL}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" TAG="${TAG}" \
FAIL_ON_MISSING_INPUT=1 \
bash "${REPO_ROOT}/recipe/TOLD/scripts/eval/judge_chatbench.sh" \
  2>&1 | tee "${JUDGE_LOG}"

# Step 3) Summarize AE-WR / AE-LC / MT-1T / MT-2T / Arena-WR
ALPACA_JUDGE_JSON="${OUT_DIR}/alpacaeval_judge_${TAG}.json"
ARENA_JUDGE_JSON="${OUT_DIR}/arena_judge_${TAG}.json"
MT_JUDGE_JSON="${OUT_DIR}/mt_bench_judge_${TAG}.json"

echo "[eval] Step 3/3 summarize metrics"
python3 - <<'PY' "${ALPACA_JUDGE_JSON}" "${ARENA_JUDGE_JSON}" "${MT_JUDGE_JSON}" "${SUMMARY_JSON}" "${SUMMARY_TXT}" "${TAG}" "${JUDGE_MODEL}"
import json
import os
import sys

alpaca_path, arena_path, mt_path, out_json, out_txt, tag, judge_model = sys.argv[1:]

ae_wr = None
ae_lc = None
arena_wr = None
mt_1t = None
mt_2t = None

if os.path.isfile(alpaca_path):
    with open(alpaca_path, "r", encoding="utf-8") as f:
        alpaca = json.load(f)
    ae_wr = alpaca.get("win_rate")
    ae_lc = alpaca.get("length_controlled_winrate")

if os.path.isfile(arena_path):
    with open(arena_path, "r", encoding="utf-8") as f:
        arena = json.load(f)
    arena_wr = arena.get("win_rate")

if os.path.isfile(mt_path):
    with open(mt_path, "r", encoding="utf-8") as f:
        mt = json.load(f)
    mt_1t = mt.get("avg_turn1")
    mt_2t = mt.get("avg_turn2")

summary = {
    "tag": tag,
    "judge_model": judge_model,
    "metrics": {
        "AE-WR": ae_wr,
        "AE-LC": ae_lc,
        "MT-1T": mt_1t,
        "MT-2T": mt_2t,
        "Arena-WR": arena_wr,
    },
    "paths": {
        "alpaca_judge_json": alpaca_path,
        "arena_judge_json": arena_path,
        "mt_judge_json": mt_path,
    },
}

os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

lines = [
    f"TAG: {tag}",
    f"Judge: {judge_model}",
    f"AE-WR: {ae_wr}" + (f" ({ae_wr*100:.2f}%)" if isinstance(ae_wr, (float, int)) else ""),
    f"AE-LC: {ae_lc}" + (f" ({ae_lc*100:.2f}%)" if isinstance(ae_lc, (float, int)) else ""),
    f"MT-1T: {mt_1t}",
    f"MT-2T: {mt_2t}",
    f"Arena-WR: {arena_wr}" + (f" ({arena_wr*100:.2f}%)" if isinstance(arena_wr, (float, int)) else ""),
    f"alpaca_json: {alpaca_path}",
    f"arena_json: {arena_path}",
    f"mt_json: {mt_path}",
    f"summary_json: {out_json}",
]
with open(out_txt, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
PY

echo "[done] summary saved: ${SUMMARY_JSON}"
echo "[done] text summary : ${SUMMARY_TXT}"
