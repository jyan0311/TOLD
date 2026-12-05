#!/usr/bin/env bash
set -eo pipefail

# =========================================================================
# LightEval-based HPD evaluation runner (does NOT modify existing scripts).
#
# Goal: mirror `run_eval_hpd.sh` evaluation content using HuggingFace LightEval.
#
# Usage:
#   bash recipe/TOLD/reasoning/eval/submit_hpd_lighteval.slurm <MODE> <MODEL_OR_CKPT>
#
# Examples:
#   bash recipe/TOLD/reasoning/eval/submit_hpd_lighteval.slurm hpd_align /path/to/model
#
# Notes:
# - This script keeps your HPD benchmark roster and per-benchmark avg@k knobs.
# - LightEval task names can change by version. Override TASK_* env vars if needed.
# - To inspect available tasks: `lighteval tasks list`.
# =========================================================================

MODE=${1:-hpd_align}
MODEL_OR_CKPT=${2:-""}
MODEL_OR_CKPT_INPUT="${MODEL_OR_CKPT}"
MODEL_OR_CKPT_RESOLVED="N/A"
EVAL_SOURCE=${EVAL_SOURCE:-unknown}

if [[ -z "${MODEL_OR_CKPT}" ]]; then
  echo "ERROR: MODEL_OR_CKPT is required." >&2
  echo "Usage: bash recipe/TOLD/reasoning/eval/submit_hpd_lighteval.slurm <MODE> <MODEL_OR_CKPT>" >&2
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

expand_path() {
  local raw="$1"
  if [[ -z "${raw}" ]]; then
    echo ""
    return
  fi
  if [[ "${raw}" == ~* ]]; then
    echo "${raw/#\~/$HOME}"
  else
    echo "${raw}"
  fi
}

resolve_model_path() {
  local input_path="$1"

  if [[ -f "${input_path}/config.json" ]]; then
    echo "${input_path}"
    return
  fi

  if [[ -f "${input_path}/fsdp_config.json" ]]; then
    local merged_dir="${input_path}/hf_merge"
    if [[ ! -f "${merged_dir}/config.json" ]]; then
      python3 -m verl.model_merger merge \
        --backend fsdp --local_dir "${input_path}" --target_dir "${merged_dir}" >&2
    fi
    echo "${merged_dir}"
    return
  fi

  if [[ -f "${input_path}/actor/fsdp_config.json" ]]; then
    local actor_dir="${input_path}/actor"
    local merged_dir="${actor_dir}/hf_merge"
    if [[ ! -f "${merged_dir}/config.json" ]]; then
      python3 -m verl.model_merger merge \
        --backend fsdp --local_dir "${actor_dir}" --target_dir "${merged_dir}" >&2
    fi
    echo "${merged_dir}"
    return
  fi

  local latest_file="${input_path}/latest_checkpointed_iteration.txt"
  if [[ -f "${latest_file}" ]]; then
    local step
    step=$(cat "${latest_file}")
    local actor_dir="${input_path}/global_step_${step}/actor"
    if [[ -f "${actor_dir}/fsdp_config.json" ]]; then
      local merged_dir="${actor_dir}/hf_merge"
      if [[ ! -f "${merged_dir}/config.json" ]]; then
        python3 -m verl.model_merger merge \
          --backend fsdp --local_dir "${actor_dir}" --target_dir "${merged_dir}" >&2
      fi
      echo "${merged_dir}"
      return
    fi
  fi

  echo "${input_path}"
}

MODEL_OR_CKPT_EXPANDED="$(expand_path "${MODEL_OR_CKPT}")"
if [[ -e "${MODEL_OR_CKPT_EXPANDED}" ]]; then
  MODEL_OR_CKPT_REAL="$(realpath "${MODEL_OR_CKPT_EXPANDED}")"
  MODEL_OR_CKPT_REAL="$(resolve_model_path "${MODEL_OR_CKPT_REAL}")"
  MODEL_OR_CKPT_RESOLVED="${MODEL_OR_CKPT_REAL}"
  if [[ ! -f "${MODEL_OR_CKPT_REAL}/config.json" ]]; then
    echo "ERROR: Resolved local model path is not a valid HF model dir: ${MODEL_OR_CKPT_REAL}" >&2
    echo "Expected a directory containing config.json (or an FSDP checkpoint that can be merged)." >&2
    echo "Hints:" >&2
    echo "  1) Pass a merged HF model dir directly (contains config.json + model*.safetensors)." >&2
    echo "  2) Pass a checkpoint dir containing fsdp_config.json (or actor/fsdp_config.json)." >&2
    echo "  3) If using a run root, ensure latest_checkpointed_iteration.txt points to a valid actor checkpoint." >&2
    exit 1
  fi
  MODEL_LINK_NAME=${MODEL_LINK_NAME:-"model_for_lighteval"}
  MODEL_LINK_PATH="${RUN_DIR}/${MODEL_LINK_NAME}"
  ln -sfn "${MODEL_OR_CKPT_REAL}" "${MODEL_LINK_PATH}"
  MODEL_OR_CKPT="${MODEL_LINK_PATH}"
else
  MODEL_OR_CKPT="${MODEL_OR_CKPT_EXPANDED}"
  MODEL_OR_CKPT_RESOLVED="${MODEL_OR_CKPT_EXPANDED}"
fi

TP_SIZE=${TP_SIZE:-1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-4096}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-10240}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}
SEED=${SEED:-42}

SYSTEM_PROMPT=${SYSTEM_PROMPT:-"Please reason step by step, and put your final answer within \\boxed{}."}
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.95}

# LightEval compatibility knobs:
# - Newer LightEval versions may reject generation keys inside `model_args`
#   (e.g., temperature/top_p/max_new_tokens/n/system_prompt).
# - We therefore pass only conservative model args by default.
# - If your installed LightEval supports legacy style, set:
#     LIGHTEVAL_USE_LEGACY_GEN_ARGS=1
# - For custom per-version model args, set:
#     MODEL_ARGS_EXTRA="key1=value1,key2=value2"
LIGHTEVAL_USE_LEGACY_GEN_ARGS=${LIGHTEVAL_USE_LEGACY_GEN_ARGS:-0}
MODEL_ARGS_EXTRA=${MODEL_ARGS_EXTRA:-""}
TOKENIZER=${TOKENIZER:-""}
SAVE_DETAILS=${SAVE_DETAILS:-0}
CLEAN_BUNDLE_DIR=${CLEAN_BUNDLE_DIR:-1}

# avg@k (same intent as current HPD script)
AIME24_N=${AIME24_N:-4}
AIME25_N=${AIME25_N:-4}
AMC_N=${AMC_N:-4}
MATH500_N=${MATH500_N:-8}
OLYMPIADBENCH_N=${OLYMPIADBENCH_N:-8}
GPQA_N=${GPQA_N:-8}
GSM8K_N=${GSM8K_N:-8}

export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-0}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}

if [[ "${PYTHONNOUSERSITE}" == "1" ]]; then
  echo "[env] PYTHONNOUSERSITE=1 (ignore ~/.local python packages to avoid dependency conflicts)"
fi

# ---- LightEval task mapping ----
# Update these task strings based on `lighteval tasks list` in your installed version.
TASK_AIME24=${TASK_AIME24:-"aime24|0"}
TASK_AIME25=${TASK_AIME25:-"aime25|0"}
TASK_AMC=${TASK_AMC:-"amc|0"}
TASK_MATH500=${TASK_MATH500:-"math_500|0"}
TASK_OLYMPIADBENCH=${TASK_OLYMPIADBENCH:-"olympiad_bench:math|0"}
TASK_GPQA=${TASK_GPQA:-"gpqa:diamond|0"}
TASK_GSM8K=${TASK_GSM8K:-"gsm8k|0"}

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
  [gsm8k]="${TASK_GSM8K}"
)

declare -A BENCH_N=(
  [aime24]="${AIME24_N}"
  [aime25]="${AIME25_N}"
  [amc]="${AMC_N}"
  [math500]="${MATH500_N}"
  [olympiadbench]="${OLYMPIADBENCH_N}"
  [gpqa]="${GPQA_N}"
  [gsm8k]="${GSM8K_N}"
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

    # Focus on score payloads only; avoid numeric config metadata.
    if isinstance(obj, dict) and isinstance(obj.get("results"), dict):
        score_obj = obj["results"]
    else:
        score_obj = obj

    flat = [(k, v) for k, v in flatten(score_obj) if isinstance(v, (int, float))]
    if not flat:
        continue

    # Prefer task score metrics; avoid stderr and support extractive/exact match.
    pref = []
    for k, v in flat:
        kl = k.lower()
        if "stderr" in kl:
            continue
        if any(
            tag in kl
            for tag in [
                "extractive_match",
                "exact_match",
                "accuracy",
                "acc",
                "avg@n",
                "pass@k",
                "score",
                "em",
            ]
        ):
            pref.append((k, v))
    if pref:
        print(f"{pref[0][1]:.4f}")
        raise SystemExit(0)

print("N/A")
PY
}

parse_metric_from_log() {
  local log_file="$1"
  python3 - "$log_file" <<'PY'
import pathlib
import re
import sys

log_path = pathlib.Path(sys.argv[1])
if not log_path.exists():
    print("N/A\tunknown\tN/A")
    raise SystemExit(0)

row_re = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|\s*([^|]+?)\s*\|\s*([+-]?\d+(?:\.\d+)?)\s*\|")
avg_n_re = re.compile(r"avg@n:n=(\d+)")

best = None
fallback = None

for raw in log_path.read_text(errors="ignore").splitlines():
    m = row_re.match(raw.strip())
    if not m:
        continue
    task, _version, metric, value = m.groups()
    metric_l = metric.lower()
    if metric_l in {"metric", "stderr"}:
        continue
    if set(metric_l) == {"-"}:
        continue
    try:
        v = float(value)
    except ValueError:
        continue

    n_match = avg_n_re.search(metric_l)
    observed_n = n_match.group(1) if n_match else "N/A"

    # Prefer avg@n/extractive/exact/pass@k on task rows; then all rows.
    is_all_row = task.strip().lower() == "all"
    priority = None
    if "avg@n" in metric_l and not is_all_row:
        priority = 0
    elif "extractive_match" in metric_l and not is_all_row:
        priority = 1
    elif "exact_match" in metric_l and not is_all_row:
        priority = 2
    elif "pass@k" in metric_l and not is_all_row:
        priority = 3
    elif "avg@n" in metric_l:
        priority = 4
    elif "extractive_match" in metric_l:
        priority = 5
    elif "exact_match" in metric_l:
        priority = 6
    elif "pass@k" in metric_l:
        priority = 7
    else:
        continue

    cand = (priority, v, metric.strip(), observed_n)
    if best is None or cand[0] < best[0]:
        best = cand
    if fallback is None:
        fallback = cand

picked = best or fallback
if picked is None:
    print("N/A\tunknown\tN/A")
else:
    _p, val, metric, observed_n = picked
    print(f"{val:.4f}\t{metric}\t{observed_n}")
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
echo " Seed: ${SEED}"
echo " LightEval legacy gen args: ${LIGHTEVAL_USE_LEGACY_GEN_ARGS}"
echo "============================================"

declare -A RESULTS
declare -A RESULT_METRIC
declare -A BENCH_EFFECTIVE_N

task_common_args=(
  "model_name=${MODEL_OR_CKPT},tensor_parallel_size=${TP_SIZE},gpu_memory_utilization=${GPU_MEM_UTIL},max_model_length=${MAX_MODEL_LEN},seed=${SEED}"
)

# ---- Generation parameters (new LightEval >=0.6 uses generation_parameters sub-object) ----
# Build generation_parameters string for the new API.
# Old API (LIGHTEVAL_USE_LEGACY_GEN_ARGS=1): flat key=value in model_args.
# New API (default): nested generation_parameters=temperature=0.7,top_p=0.95,max_new_tokens=1024
GEN_PARAMS=""
if [[ "${LIGHTEVAL_USE_LEGACY_GEN_ARGS}" == "1" ]]; then
  # Old style: flat keys
  task_common_args[0]="${task_common_args[0]},temperature=${TEMPERATURE},top_p=${TOP_P},max_new_tokens=${MAX_RESPONSE_LEN}"
else
  # New style: nested generation_parameters
  GEN_PARAMS="{temperature:${TEMPERATURE},top_p:${TOP_P},max_new_tokens:${MAX_RESPONSE_LEN}}"
fi

if [[ -n "${MODEL_ARGS_EXTRA}" ]]; then
  if [[ "${LIGHTEVAL_USE_LEGACY_GEN_ARGS}" == "1" ]]; then
    task_common_args[0]="${task_common_args[0]},${MODEL_ARGS_EXTRA}"
  else
    # For new API, extra model-level args go flat; generation-level args go in GEN_PARAMS
    task_common_args[0]="${task_common_args[0]},${MODEL_ARGS_EXTRA}"
  fi
fi

if [[ -n "${TOKENIZER}" ]]; then
  tokenizer_expanded="$(expand_path "${TOKENIZER}")"
  if [[ -e "${tokenizer_expanded}" ]]; then
    tokenizer_expanded="$(realpath "${tokenizer_expanded}")"
  fi
  task_common_args[0]="${task_common_args[0]},tokenizer=${tokenizer_expanded}"
fi

if [[ "${LIGHTEVAL_USE_LEGACY_GEN_ARGS}" != "1" ]]; then
  if [[ -n "${SYSTEM_PROMPT}" ]]; then
    echo "[config] NOTE: SYSTEM_PROMPT is set but not passed to LightEval (commas in prompt break model_args parsing)."
    echo "[config] NOTE: LightEval tasks define their own prompts. Set LIGHTEVAL_USE_LEGACY_GEN_ARGS=1 for old API."
  fi
fi

for bench in ${BENCHMARKS}; do
  if [[ -z "${BENCH_TASK[${bench}]:-}" ]]; then
    echo "[${bench}] SKIP: unknown benchmark key"
    RESULTS["${bench}"]="N/A"
    continue
  fi

  task_spec="${BENCH_TASK[${bench}]}"
  n_samples="${BENCH_N[${bench}]:-1}"
  effective_n="${n_samples}"
  bench_dir="${RUN_DIR}/${bench}"
  bundle_dir="${bench_dir}/bundle"
  log_file="${bench_dir}/${MODE}_${bench}_lighteval.log"
  mkdir -p "${bench_dir}"
  if [[ "${CLEAN_BUNDLE_DIR}" == "1" && -d "${bundle_dir}" ]]; then
    rm -rf "${bundle_dir}"
  fi
  mkdir -p "${bundle_dir}"

  model_args="${task_common_args[0]}"
  if [[ "${LIGHTEVAL_USE_LEGACY_GEN_ARGS}" == "1" ]]; then
    model_args="${model_args},n=${n_samples}"
  else
    # New API: append generation_parameters sub-object
    if [[ -n "${GEN_PARAMS}" ]]; then
      model_args="${model_args},generation_parameters=${GEN_PARAMS}"
    fi
    if [[ "${n_samples}" != "1" ]]; then
      echo "[${bench}] NOTE: n=${n_samples} requested, but new LightEval API does not support n via model_args."
      effective_n="1"
    fi
  fi

  BENCH_EFFECTIVE_N["${bench}"]="${effective_n}"

  cmd=(lighteval vllm "${model_args}" "${task_spec}" --output-dir "${bundle_dir}")
  if [[ "${SAVE_DETAILS}" == "1" ]]; then
    cmd+=(--save-details)
  fi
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
    score=$(parse_score_from_bundle "${bundle_dir}")
    if [[ -n "${score}" && "${score}" != "N/A" ]]; then
      RESULTS["${bench}"]="${score}"
      RESULT_METRIC["${bench}"]="bundle_fallback_after_fail"
      echo "[${bench}] fallback score=${score} metric=${RESULT_METRIC[${bench}]}"
    else
      RESULTS["${bench}"]="FAIL"
      RESULT_METRIC["${bench}"]="N/A"
    fi
    continue
  fi

  metric_info=$(parse_metric_from_log "${log_file}")
  IFS=$'\t' read -r score metric_name observed_n <<< "${metric_info}"

  if [[ -n "${observed_n}" && "${observed_n}" != "N/A" ]]; then
    BENCH_EFFECTIVE_N["${bench}"]="${observed_n}"
  fi

  if [[ -z "${score}" || "${score}" == "N/A" ]]; then
    score=$(parse_score_from_bundle "${bundle_dir}")
    metric_name="bundle_fallback"
  fi

  RESULTS["${bench}"]="${score}"
  RESULT_METRIC["${bench}"]="${metric_name:-unknown}"
  echo "[${bench}] score=${score} metric=${RESULT_METRIC[${bench}]} effective_n=${BENCH_EFFECTIVE_N[${bench}]}"
done

echo "benchmark,requested_avg_at,effective_avg_at,metric,score,task_spec,bundle_dir,eval_source,model_input,model_resolved,model_eval_arg" > "${SUMMARY_CSV}"
echo "Benchmark  req.avg.@k  eff.avg.@k  Metric  Score  Task  Bundle  EvalSource  ModelInput  ModelResolved  ModelEvalArg" | tee "${SUMMARY_TXT}"
echo "------------------------------------------------------------" | tee -a "${SUMMARY_TXT}"

for bench in ${BENCHMARKS}; do
  n_samples="${BENCH_N[${bench}]:-N/A}"
  effective_n="${BENCH_EFFECTIVE_N[${bench}]:-N/A}"
  metric_name="${RESULT_METRIC[${bench}]:-N/A}"
  score="${RESULTS[${bench}]:-N/A}"
  task_spec="${BENCH_TASK[${bench}]:-N/A}"
  bundle_dir="${RUN_DIR}/${bench}/bundle"
  echo "${bench}  ${n_samples}  ${effective_n}  ${metric_name}  ${score}  ${task_spec}  ${bundle_dir}  ${EVAL_SOURCE}  ${MODEL_OR_CKPT_INPUT}  ${MODEL_OR_CKPT_RESOLVED}  ${MODEL_OR_CKPT}" | tee -a "${SUMMARY_TXT}"
  echo "${bench},${n_samples},${effective_n},${metric_name},${score},${task_spec},${bundle_dir},${EVAL_SOURCE},${MODEL_OR_CKPT_INPUT},${MODEL_OR_CKPT_RESOLVED},${MODEL_OR_CKPT}" >> "${SUMMARY_CSV}"
done

echo ""
echo "Done."
echo "Summary:"
echo "  ${SUMMARY_TXT}"
echo "  ${SUMMARY_CSV}"
