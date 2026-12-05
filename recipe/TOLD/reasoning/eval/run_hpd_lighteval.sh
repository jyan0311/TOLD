#!/usr/bin/env bash
set -euo pipefail

# =========================================================================
# LightEval-based HPD evaluation runner (does NOT modify existing scripts).
#
# Goal: mirror `run_eval_hpd.sh` evaluation content using HuggingFace LightEval.
#
# Usage:
#   bash recipe/TOLD/reasoning/eval/run_hpd_lighteval.sh <MODE> <MODEL_OR_CKPT>
#
# Examples:
#   bash recipe/TOLD/reasoning/eval/run_hpd_lighteval.sh hpd_align /path/to/model
#
# Notes:
# - This script keeps your HPD benchmark roster and per-benchmark avg@k knobs.
# - LightEval task names can change by version. Override TASK_* env vars if needed.
# - To inspect available tasks: `lighteval tasks list`.
# =========================================================================

MODE=${1:-hpd_align}
MODEL_OR_CKPT=${2:-""}

if [[ -z "${MODEL_OR_CKPT}" ]]; then
  echo "ERROR: MODEL_OR_CKPT is required." >&2
  echo "Usage: bash recipe/TOLD/reasoning/eval/run_hpd_lighteval.sh <MODE> <MODEL_OR_CKPT>" >&2
  exit 1
fi

# ---- Runtime knobs (aligned to HPD script defaults) ----
VISIBLE_DEVICES=${VISIBLE_DEVICES:-"0"}
export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"

BENCHMARKS=${BENCHMARKS:-"aime24 aime25 amc math500 olympiadbench gpqa"}
OUT_DIR=${OUT_DIR:-$PWD/outputs/hpd_eval_lighteval}
RUN_NAME=${RUN_NAME:-"${MODE}_$(date +%Y%m%d_%H%M%S)"}
RUN_DIR="${OUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

TP_SIZE=${TP_SIZE:-1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-4096}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-10240}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}

SYSTEM_PROMPT=${SYSTEM_PROMPT:-"Please reason step by step, and put your final answer within \\boxed{}."}
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.95}

# avg@k (same intent as current HPD script)
AIME24_N=${AIME24_N:-4}
AIME25_N=${AIME25_N:-4}
AMC_N=${AMC_N:-4}
MATH500_N=${MATH500_N:-8}
OLYMPIADBENCH_N=${OLYMPIADBENCH_N:-8}
GPQA_N=${GPQA_N:-8}

# ---- LightEval task mapping ----
# Update these task strings based on `lighteval tasks list` in your installed version.
TASK_AIME24=${TASK_AIME24:-"aime24|0"}
TASK_AIME25=${TASK_AIME25:-"aime25|0"}
TASK_AMC=${TASK_AMC:-"amc|0"}
TASK_MATH500=${TASK_MATH500:-"math_500|0"}
TASK_OLYMPIADBENCH=${TASK_OLYMPIADBENCH:-"olympiad_bench:math|0"}
TASK_GPQA=${TASK_GPQA:-"gpqa:diamond|0"}

# If set, pass custom tasks file to LightEval, e.g. --custom-tasks community_tasks/my_task.py
CUSTOM_TASKS_FILE=${CUSTOM_TASKS_FILE:-""}

# ---- Optional auto-install ----
INSTALL_LIGHTEVAL=${INSTALL_LIGHTEVAL:-0}
if ! command -v lighteval >/dev/null 2>&1; then
  if [[ "${INSTALL_LIGHTEVAL}" == "1" ]]; then
    echo "[setup] lighteval not found, installing..."
    python3 -m pip install "lighteval[vllm]"
  else
    echo "ERROR: lighteval command not found."
    echo "Install manually: pip install 'lighteval[vllm]'"
    echo "Or set INSTALL_LIGHTEVAL=1 to auto-install in this env."
    exit 1
  fi
fi

declare -A BENCH_TASK=(
  [aime24]="${TASK_AIME24}"
  [aime25]="${TASK_AIME25}"
  [amc]="${TASK_AMC}"
  [math500]="${TASK_MATH500}"
  [olympiadbench]="${TASK_OLYMPIADBENCH}"
  [gpqa]="${TASK_GPQA}"
)

declare -A BENCH_N=(
  [aime24]="${AIME24_N}"
  [aime25]="${AIME25_N}"
  [amc]="${AMC_N}"
  [math500]="${MATH500_N}"
  [olympiadbench]="${OLYMPIADBENCH_N}"
  [gpqa]="${GPQA_N}"
)

parse_score_from_bundle() {
  local bundle_dir="$1"
  python3 - "$bundle_dir" <<'PY'
import json
import pathlib
import sys

bundle = pathlib.Path(sys.argv[1])
if not bundle.exists():
    print("N/A")
    raise SystemExit(0)

json_files = sorted(bundle.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
if not json_files:
    print("N/A")
    raise SystemExit(0)

def flatten(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            yield from flatten(v, key)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            key = f"{prefix}[{i}]"
            yield from flatten(v, key)
    else:
        yield prefix, d

for jf in json_files:
    try:
        obj = json.loads(jf.read_text())
    except Exception:
        continue
    flat = [(k, v) for k, v in flatten(obj) if isinstance(v, (int, float))]
    if not flat:
        continue

    # Prefer accuracy/score-like keys.
    pref = [
        (k, v)
        for k, v in flat
        if any(tag in k.lower() for tag in ["acc", "accuracy", "exact", "score", "pass", "em"])
    ]
    if pref:
        print(f"{pref[0][1]:.4f}")
        raise SystemExit(0)

    print(f"{flat[0][1]:.4f}")
    raise SystemExit(0)

print("N/A")
PY
}

SUMMARY_TXT="${RUN_DIR}/${MODE}_summary.txt"
SUMMARY_CSV="${RUN_DIR}/${MODE}_summary.csv"

echo "============================================"
echo " LightEval HPD Evaluation"
echo " Mode: ${MODE}"
echo " Model: ${MODEL_OR_CKPT}"
echo " Benchmarks: ${BENCHMARKS}"
echo " Run dir: ${RUN_DIR}"
echo " Sampling: temp=${TEMPERATURE}, top_p=${TOP_P}, max_new_tokens=${MAX_RESPONSE_LEN}"
echo "============================================"

declare -A RESULTS

task_common_args=(
  "model_name=${MODEL_OR_CKPT},tensor_parallel_size=${TP_SIZE},gpu_memory_utilization=${GPU_MEM_UTIL},max_model_length=${MAX_MODEL_LEN},temperature=${TEMPERATURE},top_p=${TOP_P},max_new_tokens=${MAX_RESPONSE_LEN}"
)

if [[ -n "${SYSTEM_PROMPT}" ]]; then
  task_common_args[0]="${task_common_args[0]},system_prompt=${SYSTEM_PROMPT}"
fi

for bench in ${BENCHMARKS}; do
  if [[ -z "${BENCH_TASK[${bench}]:-}" ]]; then
    echo "[${bench}] SKIP: unknown benchmark key"
    RESULTS["${bench}"]="N/A"
    continue
  fi

  task_spec="${BENCH_TASK[${bench}]}"
  n_samples="${BENCH_N[${bench}]:-1}"
  bench_dir="${RUN_DIR}/${bench}"
  bundle_dir="${bench_dir}/bundle"
  log_file="${bench_dir}/${MODE}_${bench}_lighteval.log"
  mkdir -p "${bench_dir}" "${bundle_dir}"

  # For avg@k, we forward vLLM sampling param `n` through model args.
  # If your LightEval version ignores `n`, you can still compare single-sample metrics.
  model_args="${task_common_args[0]},n=${n_samples}"

  cmd=(lighteval vllm "${model_args}" "${task_spec}" --output-dir "${bundle_dir}" --save-details)
  if [[ -n "${CUSTOM_TASKS_FILE}" ]]; then
    cmd+=(--custom-tasks "${CUSTOM_TASKS_FILE}")
  fi

  echo ""
  echo "============================================"
  echo " Benchmark: ${bench} (avg.@${n_samples})"
  echo " Task spec: ${task_spec}"
  echo " Bundle dir: ${bundle_dir}"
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

  score=$(parse_score_from_bundle "${bundle_dir}")
  RESULTS["${bench}"]="${score}"
  echo "[${bench}] score=${score}"
done

echo "benchmark,avg_at,score,task_spec,bundle_dir" > "${SUMMARY_CSV}"
echo "Benchmark  avg.@k  Score  Task  Bundle" | tee "${SUMMARY_TXT}"
echo "------------------------------------------------------------" | tee -a "${SUMMARY_TXT}"

for bench in ${BENCHMARKS}; do
  n_samples="${BENCH_N[${bench}]:-N/A}"
  score="${RESULTS[${bench}]:-N/A}"
  task_spec="${BENCH_TASK[${bench}]:-N/A}"
  bundle_dir="${RUN_DIR}/${bench}/bundle"
  echo "${bench}  ${n_samples}  ${score}  ${task_spec}  ${bundle_dir}" | tee -a "${SUMMARY_TXT}"
  echo "${bench},${n_samples},${score},${task_spec},${bundle_dir}" >> "${SUMMARY_CSV}"
done

echo ""
echo "Done."
echo "Summary:"
echo "  ${SUMMARY_TXT}"
echo "  ${SUMMARY_CSV}"
