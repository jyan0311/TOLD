#!/usr/bin/env bash
set -euo pipefail

# =========================================================================
# OpenR1-style reasoning evaluation wrapper (local cluster friendly)
#
# This script follows open-r1 evaluation conventions:
#   - backend: lighteval vllm
#   - task format: "lighteval|<task>|0|0"
#   - chat template enabled
#
# It does NOT modify existing evaluation scripts.
# =========================================================================

MODEL_OR_CKPT=${1:-""}
if [[ -z "${MODEL_OR_CKPT}" ]]; then
  echo "ERROR: MODEL_OR_CKPT is required." >&2
  echo "Usage: bash recipe/TOLD/reasoning/eval/run_openr1.sh <MODEL_OR_CKPT>" >&2
  exit 1
fi

VISIBLE_DEVICES=${VISIBLE_DEVICES:-"0"}
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}

BENCHMARKS=${BENCHMARKS:-"aime24 aime25 math500 gpqa"}
OUT_DIR=${OUT_DIR:-$PWD/outputs/openr1_eval}
RUN_NAME=${RUN_NAME:-"openr1_$(date +%Y%m%d_%H%M%S)"}
RUN_DIR="${OUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

# Sampling defaults are aligned with open-r1 docs.
TEMPERATURE=${TEMPERATURE:-0.6}
TOP_P=${TOP_P:-0.95}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-32768}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.8}
DTYPE=${DTYPE:-bfloat16}
MODEL_REVISION=${MODEL_REVISION:-main}

# Use per-benchmark sample count (for pass@1 estimation).
AIME24_N=${AIME24_N:-64}
AIME25_N=${AIME25_N:-32}
MATH500_N=${MATH500_N:-4}
GPQA_N=${GPQA_N:-8}

# Optional: if using non-HF local checkpoints with custom code.
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-false}

# Parallel mode: auto/data/tensor
PARALLEL_MODE=${PARALLEL_MODE:-auto}
NUM_GPUS=${NUM_GPUS:-$(python3 - <<'PY'
import os
v=os.environ.get('CUDA_VISIBLE_DEVICES','0')
print(len([x for x in v.split(',') if x.strip()]))
PY
)}

# Optional custom system prompt
SYSTEM_PROMPT=${SYSTEM_PROMPT:-""}

# open-r1 canonical tasks + optional extension tasks
TASK_AIME24=${TASK_AIME24:-"lighteval|aime24|0|0"}
TASK_AIME25=${TASK_AIME25:-"lighteval|aime25|0|0"}
TASK_MATH500=${TASK_MATH500:-"lighteval|math_500|0|0"}
TASK_GPQA=${TASK_GPQA:-"lighteval|gpqa:diamond|0|0"}
# Not in open-r1 default table, but you can override if your lighteval supports them.
TASK_AMC=${TASK_AMC:-"lighteval|amc|0|0"}
TASK_OLYMPIADBENCH=${TASK_OLYMPIADBENCH:-"lighteval|olympiad_bench:math|0|0"}

INSTALL_LIGHTEVAL=${INSTALL_LIGHTEVAL:-0}
if ! command -v lighteval >/dev/null 2>&1; then
  if [[ "${INSTALL_LIGHTEVAL}" == "1" ]]; then
    python3 -m pip install "lighteval[vllm]"
  else
    echo "ERROR: lighteval not found. Install with: pip install 'lighteval[vllm]'" >&2
    exit 1
  fi
fi

declare -A BENCH_TASK=(
  [aime24]="${TASK_AIME24}"
  [aime25]="${TASK_AIME25}"
  [math500]="${TASK_MATH500}"
  [math_500]="${TASK_MATH500}"
  [gpqa]="${TASK_GPQA}"
  [amc]="${TASK_AMC}"
  [olympiadbench]="${TASK_OLYMPIADBENCH}"
)

declare -A BENCH_N=(
  [aime24]="${AIME24_N}"
  [aime25]="${AIME25_N}"
  [math500]="${MATH500_N}"
  [math_500]="${MATH500_N}"
  [gpqa]="${GPQA_N}"
  [amc]="${AIME24_N}"
  [olympiadbench]="${MATH500_N}"
)

parse_score_from_output_dir() {
  local output_dir="$1"
  python3 - "$output_dir" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
if not root.exists():
    print("N/A")
    raise SystemExit(0)

cands = sorted(root.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
if not cands:
    print("N/A")
    raise SystemExit(0)

interesting = ["acc", "accuracy", "exact", "score", "pass", "em"]

for jf in cands:
    try:
        obj = json.loads(jf.read_text())
    except Exception:
        continue

    stack = [("", obj)]
    vals = []
    while stack:
        prefix, node = stack.pop()
        if isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                stack.append((key, v))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                stack.append((f"{prefix}[{i}]", v))
        elif isinstance(node, (int, float)):
            vals.append((prefix, float(node)))

    if not vals:
        continue

    preferred = [v for v in vals if any(tag in v[0].lower() for tag in interesting)]
    if preferred:
        print(f"{preferred[0][1]:.4f}")
        raise SystemExit(0)

    print(f"{vals[0][1]:.4f}")
    raise SystemExit(0)

print("N/A")
PY
}

choose_parallel_arg() {
  local mode="$1"
  local ng="$2"
  case "$mode" in
    tensor)
      echo "tensor_parallel_size=${ng},"
      ;;
    data)
      echo "data_parallel_size=${ng},"
      ;;
    auto)
      if (( ng > 1 )); then
        echo "data_parallel_size=${ng},"
      else
        echo ""
      fi
      ;;
    *)
      echo ""
      ;;
  esac
}

PARALLEL_ARG=$(choose_parallel_arg "${PARALLEL_MODE}" "${NUM_GPUS}")

SUMMARY_TXT="${RUN_DIR}/openr1_summary.txt"
SUMMARY_CSV="${RUN_DIR}/openr1_summary.csv"

echo "============================================"
echo " OpenR1-style Reasoning Evaluation"
echo " Model: ${MODEL_OR_CKPT}"
echo " Benchmarks: ${BENCHMARKS}"
echo " Run dir: ${RUN_DIR}"
echo " Sampling: temp=${TEMPERATURE}, top_p=${TOP_P}, max_new=${MAX_RESPONSE_LEN}"
echo " Parallel: ${PARALLEL_MODE} (num_gpus=${NUM_GPUS})"
echo "============================================"

declare -A RESULTS

for bench in ${BENCHMARKS}; do
  task_spec="${BENCH_TASK[${bench}]:-}"
  if [[ -z "${task_spec}" ]]; then
    echo "[${bench}] SKIP: unsupported benchmark key"
    RESULTS["${bench}"]="N/A"
    continue
  fi

  n_samples="${BENCH_N[${bench}]:-1}"
  bench_dir="${RUN_DIR}/${bench}"
  out_dir="${bench_dir}/results"
  log_file="${bench_dir}/run.log"
  mkdir -p "${bench_dir}" "${out_dir}"

  model_args="model_name=${MODEL_OR_CKPT},revision=${MODEL_REVISION},trust_remote_code=${TRUST_REMOTE_CODE},dtype=${DTYPE},${PARALLEL_ARG}max_model_length=${MAX_MODEL_LEN},gpu_memory_utilization=${GPU_MEM_UTIL},generation_parameters={max_new_tokens:${MAX_RESPONSE_LEN},temperature:${TEMPERATURE},top_p:${TOP_P},n:${n_samples}}"

  cmd=(lighteval vllm "${model_args}" "${task_spec}" --use-chat-template --output-dir "${out_dir}" --save-details)
  if [[ -n "${SYSTEM_PROMPT}" ]]; then
    cmd+=(--system-prompt "${SYSTEM_PROMPT}")
  fi

  echo ""
  echo "============================================"
  echo " Benchmark: ${bench}"
  echo " Task spec: ${task_spec}"
  echo " n_samples: ${n_samples}"
  echo "============================================"
  echo "[${bench}] cmd: ${cmd[*]}"

  set +e
  "${cmd[@]}" 2>&1 | tee "${log_file}"
  rc=${PIPESTATUS[0]}
  set -e

  if [[ ${rc} -ne 0 ]]; then
    echo "[${bench}] FAILED (exit ${rc})"
    RESULTS["${bench}"]="FAIL"
    continue
  fi

  score=$(parse_score_from_output_dir "${out_dir}")
  RESULTS["${bench}"]="${score}"
  echo "[${bench}] score=${score}"
done

echo "benchmark,n_samples,score,task_spec,output_dir" > "${SUMMARY_CSV}"
echo "Benchmark  n_samples  Score  Task  Output" | tee "${SUMMARY_TXT}"
echo "------------------------------------------------------------" | tee -a "${SUMMARY_TXT}"
for bench in ${BENCHMARKS}; do
  ns="${BENCH_N[${bench}]:-N/A}"
  score="${RESULTS[${bench}]:-N/A}"
  task_spec="${BENCH_TASK[${bench}]:-N/A}"
  out_dir="${RUN_DIR}/${bench}/results"
  echo "${bench}  ${ns}  ${score}  ${task_spec}  ${out_dir}" | tee -a "${SUMMARY_TXT}"
  echo "${bench},${ns},${score},${task_spec},${out_dir}" >> "${SUMMARY_CSV}"
done

echo ""
echo "Done."
echo "Summary:"
echo "  ${SUMMARY_TXT}"
echo "  ${SUMMARY_CSV}"
