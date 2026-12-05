#!/usr/bin/env bash
set -euo pipefail

WORK_DIR=${WORK_DIR:-"${SLURM_SUBMIT_DIR:-$(pwd)}"}
HF_HOME=${HF_HOME:-"${WORK_DIR}/.cache/huggingface"}
HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-"${HF_HOME}/datasets"}
TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-"${HF_HOME}/transformers"}
HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-"${HF_HOME}/hub"}
HF_HUB_CACHE=${HF_HUB_CACHE:-"${HUGGINGFACE_HUB_CACHE}"}
HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}

export HF_HOME HF_DATASETS_CACHE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_CACHE HF_HUB_DISABLE_XET
mkdir -p "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${HUGGINGFACE_HUB_CACHE}"
# =========================================================================
# Chat Benchmark - Local Judge (单卡 A100, 无需 API server)
#
# 直接用 vLLM.LLM 加载 judge 模型，对 Step 1 生成的 student outputs
# 进行评判并输出最终分数。
#
# Step 1 生成的文件:
#   AlpacaEval : outputs/chatbench_eval/step5100/alpacaeval_hf_merge.json
#   Arena-Hard : third_party/evals/arena-hard-auto/data/arena-hard-v2.0/model_answer/hf_merge.jsonl
#   MT-Bench   : third_party/evals/FastChat/fastchat/llm_judge/data/mt_bench/model_answer/hf_merge.jsonl
#
# Usage (单卡 A100):
#   CUDA_VISIBLE_DEVICES=0 bash recipe/TOLD/scripts/eval/judge_chatbench.sh
#
# Required env:
#   JUDGE_MODEL       - Judge 模型路径 (e.g. Qwen/Qwen3-30B-A3-Instruct-2507)
#
# Optional env:
#   TAG               - Model tag (default: hf_merge)
#   OUT_DIR           - Output dir (default: outputs/chatbench_eval/step5100)
#   THIRD_PARTY_DIR   - Third party dir (default: third_party/evals)
#   RUN_ALPACA        - Run AlpacaEval judge (1/0, default: 1)
#   RUN_ARENA         - Run Arena-Hard judge (1/0, default: 1)
#   RUN_MT            - Run MT-Bench judge (1/0, default: 1)
#   ARENA_BASELINE    - Arena-Hard baseline answers path
#   GPU_MEM_UTIL      - GPU memory util (default: 0.90)
#   MAX_MODEL_LEN     - Max model context (default: 16384)
# =========================================================================

JUDGE_MODEL=${JUDGE_MODEL:-""}
if [[ -z "${JUDGE_MODEL}" ]]; then
  echo "ERROR: JUDGE_MODEL is required." >&2
  echo "Usage: JUDGE_MODEL=<path> CUDA_VISIBLE_DEVICES=0 bash recipe/TOLD/scripts/eval/judge_chatbench.sh" >&2
  exit 1
fi

# ========== 环境变量默认值 ==========
TAG=${TAG:-hf_merge}
OUT_DIR=${OUT_DIR:-outputs/chatbench_eval/step5100}
THIRD_PARTY_DIR=${THIRD_PARTY_DIR:-third_party/evals}
RUN_ALPACA=${RUN_ALPACA:-1}
RUN_ARENA=${RUN_ARENA:-1}
RUN_MT=${RUN_MT:-1}
ARENA_BASELINE=${ARENA_BASELINE:-${THIRD_PARTY_DIR}/arena-hard-auto/data/arena-hard-v2.0/model_answer/o3-mini-2025-01-31.jsonl}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
ALPACA_SWAP=${ALPACA_SWAP:-1}    # 1: position-swap debiasing (recommended), 0: single direction
ALPACA_LENGTH_PENALTY=${ALPACA_LENGTH_PENALTY:-0.0}
FAIL_ON_MISSING_INPUT=${FAIL_ON_MISSING_INPUT:-0}

JUDGE_SCRIPT="recipe/TOLD/scripts/eval/judge_local.py"

# ========== Step 1 生成的文件路径 ==========
ALPACA_STUDENT="${OUT_DIR}/alpacaeval_${TAG}.json"
ARENA_STUDENT="${THIRD_PARTY_DIR}/arena-hard-auto/data/arena-hard-v2.0/model_answer/${TAG}.jsonl"
MT_STUDENT="${THIRD_PARTY_DIR}/FastChat/fastchat/llm_judge/data/mt_bench/model_answer/${TAG}.jsonl"

# ========== Step 2 评判结果输出路径 ==========
ALPACA_JUDGE_OUT="${OUT_DIR}/alpacaeval_judge_${TAG}.json"
ARENA_JUDGE_OUT="${OUT_DIR}/arena_judge_${TAG}.json"
MT_JUDGE_OUT="${OUT_DIR}/mt_bench_judge_${TAG}.json"

echo "============================================"
echo " Chat Benchmark - LOCAL JUDGE"
echo " Judge model:  ${JUDGE_MODEL}"
echo " Tag:          ${TAG}"
echo " GPU:          ${CUDA_VISIBLE_DEVICES:-0}"
echo "============================================"
echo ""
echo "Step 1 生成的文件:"
echo "  AlpacaEval : ${ALPACA_STUDENT}"
echo "  Arena-Hard : ${ARENA_STUDENT}"
echo "  MT-Bench   : ${MT_STUDENT}"
echo ""

_RAN_ANY=0

# ========== AlpacaEval ==========
if [[ "${RUN_ALPACA}" == "1" ]]; then
  if [[ ! -f "${ALPACA_STUDENT}" ]]; then
    if [[ "${FAIL_ON_MISSING_INPUT}" == "1" ]]; then
      echo "[AlpacaEval] ERROR: student output not found at ${ALPACA_STUDENT}" >&2
      exit 1
    fi
    echo "[AlpacaEval] SKIP: student output not found at ${ALPACA_STUDENT}"
  else
    echo "[AlpacaEval] Judging..."
    python3 "${JUDGE_SCRIPT}" \
      --judge_model_path "${JUDGE_MODEL}" \
      --benchmark alpacaeval \
      --student_output "${ALPACA_STUDENT}" \
      --output_path "${ALPACA_JUDGE_OUT}" \
      --third_party_dir "${THIRD_PARTY_DIR}" \
      --gpu_memory_utilization "${GPU_MEM_UTIL}" \
      --max_model_len "${MAX_MODEL_LEN}" \
      --alpaca_swap "${ALPACA_SWAP}" \
      --alpaca_length_penalty "${ALPACA_LENGTH_PENALTY}" \
      --tag "${TAG}"
    _RAN_ANY=1
    echo ""
  fi
fi

# ========== Arena-Hard ==========
if [[ "${RUN_ARENA}" == "1" ]]; then
  if [[ ! -f "${ARENA_STUDENT}" ]]; then
    if [[ "${FAIL_ON_MISSING_INPUT}" == "1" ]]; then
      echo "[Arena-Hard] ERROR: student output not found at ${ARENA_STUDENT}" >&2
      exit 1
    fi
    echo "[Arena-Hard] SKIP: student output not found at ${ARENA_STUDENT}"
  else
    echo "[Arena-Hard] Judging..."
    python3 "${JUDGE_SCRIPT}" \
      --judge_model_path "${JUDGE_MODEL}" \
      --benchmark arena-hard \
      --student_output "${ARENA_STUDENT}" \
      --output_path "${ARENA_JUDGE_OUT}" \
      --third_party_dir "${THIRD_PARTY_DIR}" \
      --baseline_path "${ARENA_BASELINE}" \
      --gpu_memory_utilization "${GPU_MEM_UTIL}" \
      --max_model_len "${MAX_MODEL_LEN}" \
      --tag "${TAG}"
    _RAN_ANY=1
    echo ""
  fi
fi

# ========== MT-Bench ==========
if [[ "${RUN_MT}" == "1" ]]; then
  if [[ ! -f "${MT_STUDENT}" ]]; then
    if [[ "${FAIL_ON_MISSING_INPUT}" == "1" ]]; then
      echo "[MT-Bench] ERROR: student output not found at ${MT_STUDENT}" >&2
      exit 1
    fi
    echo "[MT-Bench] SKIP: student output not found at ${MT_STUDENT}"
  else
    echo "[MT-Bench] Judging..."
    python3 "${JUDGE_SCRIPT}" \
      --judge_model_path "${JUDGE_MODEL}" \
      --benchmark mt-bench \
      --student_output "${MT_STUDENT}" \
      --output_path "${MT_JUDGE_OUT}" \
      --third_party_dir "${THIRD_PARTY_DIR}" \
      --gpu_memory_utilization "${GPU_MEM_UTIL}" \
      --max_model_len "${MAX_MODEL_LEN}" \
      --tag "${TAG}"
    _RAN_ANY=1
    echo ""
  fi
fi

if [[ "${_RAN_ANY}" != "1" ]]; then
  echo "ERROR: no benchmark was judged (all inputs missing or benchmarks disabled)." >&2
  exit 1
fi

echo "============================================"
echo "✅ Judging complete. Results:"
echo "   AlpacaEval : ${ALPACA_JUDGE_OUT}"
echo "   Arena-Hard : ${ARENA_JUDGE_OUT}"
echo "   MT-Bench   : ${MT_JUDGE_OUT}"
echo "============================================"

# ========== 打印最终分数摘要 ==========
echo ""
echo "========== FINAL SCORES =========="
if [[ -f "${ALPACA_JUDGE_OUT}" ]]; then
  python3 - <<PY
import json
d = json.load(open("${ALPACA_JUDGE_OUT}"))
diag = d.get("diagnostics", {})
print(f"AlpacaEval  win_rate = {d['win_rate']:.4f}  "
      f"(W={d.get('wins','?')}, L={d.get('losses','?')}, T={d.get('ties','?')}, total={d['total']})")
if d.get("length_controlled_winrate") is not None:
    print(f"            length_controlled_winrate = {d['length_controlled_winrate']:.4f} "
          f"(alpha={diag.get('length_penalty_alpha', 0.0):.4f}, avg_penalty={diag.get('avg_length_penalty', 0.0):.4f})")
if diag.get("swap_enabled"):
    wm = diag.get("win_rate_when_student_in_m")
    wM = diag.get("win_rate_when_student_in_M")
    if wm is not None and wM is not None:
        print(f"            dir_m={wm:.4f}  dir_M={wM:.4f}  "
              f"position_bias={(wm-wM):+.4f}  "
              f"unknown=({diag.get('n_unknown_m',0)}+{diag.get('n_unknown_M',0)})")
if diag.get("n_skipped_no_reference"):
    print(f"            skipped (no reference): {diag['n_skipped_no_reference']}")
PY
fi
if [[ -f "${ARENA_JUDGE_OUT}" ]]; then
  python3 -c "import json; d=json.load(open('${ARENA_JUDGE_OUT}')); print(f'Arena-Hard  win_rate = {d[\"win_rate\"]:.4f}  avg_score = {d[\"avg_score\"]:.3f}  ({d[\"total\"]} questions)')"
fi
if [[ -f "${MT_JUDGE_OUT}" ]]; then
  python3 -c "import json; d=json.load(open('${MT_JUDGE_OUT}')); print(f'MT-Bench    turn1 = {d[\"avg_turn1\"]:.2f}  turn2 = {d[\"avg_turn2\"]:.2f}  avg = {d[\"avg_total\"]:.2f}')"
fi
echo "==================================="
