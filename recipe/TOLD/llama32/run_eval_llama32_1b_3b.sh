#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
activate_eval_env
cd "${REPO_ROOT}"

OUT_DIR=${OUT_DIR:-outputs/fastchat_eval_llama32_base}
RUN_SCRIPT="${REPO_ROOT}/recipe/TOLD/scripts/eval/eval_chat.sh"

JUDGE_MODEL=${JUDGE_MODEL}
OUT_DIR=${OUT_DIR}
THIRD_PARTY_DIR=${THIRD_PARTY_DIR}
RUN_ALPACA=${RUN_ALPACA:-1}
RUN_ARENA=${RUN_ARENA:-0}
RUN_MT=${RUN_MT:-1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-4096}
TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.95}
LIMIT=${LIMIT:--1}

MODELS=(
  "$(llama32_model_path 1b)"
  "$(llama32_model_path 3b)"
)
TAGS=(
  "Llama32-1B-Base"
  "Llama32-3B-Base"
)

mkdir -p "${OUT_DIR}"

for i in "${!MODELS[@]}"; do
  model="${MODELS[$i]}"
  tag="${TAGS[$i]}"
  echo "[eval-llama32] ===== model=${model} tag=${tag} ====="
  JUDGE_MODEL="${JUDGE_MODEL}" \
  OUT_DIR="${OUT_DIR}" THIRD_PARTY_DIR="${THIRD_PARTY_DIR}" \
  RUN_ALPACA="${RUN_ALPACA}" RUN_ARENA="${RUN_ARENA}" RUN_MT="${RUN_MT}" \
  GPU_MEM_UTIL="${GPU_MEM_UTIL}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" TEMPERATURE="${TEMPERATURE}" TOP_P="${TOP_P}" LIMIT="${LIMIT}" \
  bash "${RUN_SCRIPT}" "${model}" "${tag}"
done

python3 - <<'PY' "${OUT_DIR}" "${JUDGE_MODEL}" "${TAGS[0]}" "${TAGS[1]}"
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
    f.write("# Llama-3.2 Base Evaluation\n\n")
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

print(f"[eval-llama32] comparison_csv={csv_path}")
print(f"[eval-llama32] comparison_md={md_path}")
PY

echo "[eval-llama32] all done"
