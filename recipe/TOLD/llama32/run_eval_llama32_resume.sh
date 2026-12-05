#!/usr/bin/env bash
# Resume Llama-3.2 Base chat eval (AlpacaEval + MT-Bench).
#
# Usage:
#   MODE=resume   bash recipe/TOLD/llama32/run_eval_llama32_resume.sh   # default
#   MODE=judge_1b bash recipe/TOLD/llama32/run_eval_llama32_resume.sh   # 1B judge only
#   MODE=judge_3b_mt bash recipe/TOLD/llama32/run_eval_llama32_resume.sh   # 3B MT judge only
#   MODE=full     bash recipe/TOLD/llama32/run_eval_llama32_resume.sh   # 1B+3B full rerun
#
# Env (optional):
#   OUT_DIR, MAX_MODEL_LEN, RUN_ALPACA, RUN_ARENA, RUN_MT, JUDGE_MODEL
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
activate_eval_env
cd "${REPO_ROOT}"

MODE=${MODE:-resume}
OUT_DIR=${OUT_DIR:-outputs/fastchat_eval_llama32_base}
EVAL_SCRIPT="${REPO_ROOT}/recipe/TOLD/scripts/eval/eval_chat.sh"

RUN_ALPACA=${RUN_ALPACA:-1}
RUN_ARENA=${RUN_ARENA:-0}
RUN_MT=${RUN_MT:-1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-4096}
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.95}
LIMIT=${LIMIT:--1}

mkdir -p "${OUT_DIR}"

_run_one() {
  local size="$1"
  local tag="$2"
  local skip_gen="${3:-0}"
  local judge_only="${4:-0}"

  echo "[TOLD eval] ===== size=${size} tag=${tag} skip_gen=${skip_gen} judge_only=${judge_only} ====="
  JUDGE_MODEL="${JUDGE_MODEL}" \
  OUT_DIR="${OUT_DIR}" THIRD_PARTY_DIR="${THIRD_PARTY_DIR}" \
  RUN_ALPACA="${RUN_ALPACA}" RUN_ARENA="${RUN_ARENA}" RUN_MT="${RUN_MT}" \
  GPU_MEM_UTIL="${GPU_MEM_UTIL}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" TEMPERATURE="${TEMPERATURE}" TOP_P="${TOP_P}" \
  LIMIT="${LIMIT}" SKIP_GEN="${skip_gen}" JUDGE_ONLY="${judge_only}" \
  bash "${EVAL_SCRIPT}" "$(llama32_model_path "${size}")" "${tag}"
}

case "${MODE}" in
  judge_1b)
    _run_one 1b "Llama32-1B-Base" 1 1
    ;;
  judge_3b_mt)
    # 3B: generation + AlpacaEval judge done; only MT judge + summary needed.
    RUN_ALPACA=0 RUN_MT=1 MAX_MODEL_LEN=${MAX_MODEL_LEN:-40960} \
      _run_one 3b "Llama32-3B-Base" 1 1
    ;;
  full_3b)
    _run_one 3b "Llama32-3B-Base" 0 0
    ;;
  full)
    _run_one 1b "Llama32-1B-Base" 0 0
    _run_one 3b "Llama32-3B-Base" 0 0
    ;;
  resume)
    # 1B: generation done (job 58070309), only judge needed.
    _run_one 1b "Llama32-1B-Base" 1 1
    # 3B: full pipeline.
    _run_one 3b "Llama32-3B-Base" 0 0
    ;;
  *)
    echo "ERROR: unknown MODE=${MODE} (use resume|judge_1b|full_3b|full)" >&2
    exit 1
    ;;
esac

python3 - <<'PY' "${OUT_DIR}" "${JUDGE_MODEL}" "Llama32-1B-Base" "Llama32-3B-Base"
import csv
import json
import os
import sys

out_dir, judge_model, tag1, tag2 = sys.argv[1:]
tags = [tag1, tag2]
rows = []

for tag in tags:
    summary_path = os.path.join(out_dir, f"summary_{tag}.json")
    data = {"metrics": {}}
    if os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    metrics = data.get("metrics", {})
    rows.append({
        "Model": tag,
        "AE-LC(%)": metrics.get("AE-LC"),
        "AE-WR(%)": metrics.get("AE-WR"),
        "MT-1T": metrics.get("MT-1T"),
        "MT-2T": metrics.get("MT-2T"),
    })

csv_path = os.path.join(out_dir, "summary_llama32_base.csv")
with open(csv_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["Model", "AE-LC(%)", "AE-WR(%)", "MT-1T", "MT-2T"])
    writer.writeheader()
    writer.writerows(rows)

md_path = os.path.join(out_dir, "summary_llama32_base.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Llama-3.2 Base Evaluation (TOLD)\n\n")
    f.write(f"- Judge model: `{judge_model}`\n\n")
    f.write("| Model | AE-LC(%) | AE-WR(%) | MT-1T | MT-2T |\n")
    f.write("|---|---:|---:|---:|---:|\n")
    for row in rows:
        vals = []
        for key in ["AE-LC(%)", "AE-WR(%)", "MT-1T", "MT-2T"]:
            v = row[key]
            if isinstance(v, (int, float)) and key.endswith("(%)"):
                vals.append(f"{v * 100:.2f}")
            elif isinstance(v, (int, float)):
                vals.append(f"{v:.4f}")
            else:
                vals.append("N/A")
        f.write(f"| {row['Model']} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |\n")

print(f"[TOLD eval] comparison_csv={csv_path}")
print(f"[TOLD eval] comparison_md={md_path}")
PY

echo "[TOLD eval] done MODE=${MODE}"
