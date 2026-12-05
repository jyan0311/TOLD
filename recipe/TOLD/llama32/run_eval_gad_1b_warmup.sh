#!/usr/bin/env bash
# Eval GAD 1B retrained from the 1ep SFT warmup and write official GLM AE-LC.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
activate_eval_env
cd "${REPO_ROOT}"

OUT_DIR=${OUT_DIR:-outputs/fastchat_eval_llama32_e3}
TAG=${TAG:-Llama32-1B-GAD-e3-warmup}
ACTOR_DIR=${ACTOR_DIR:-${GAD_SAVE_ROOT}/gad_ultrafeedback_llama32_1b/global_step_115/actor}
EVAL=recipe/TOLD/scripts/eval/eval_chat.sh
GLM_PY=recipe/TOLD/scripts/eval/compute_alpaca_glm_from_local_judge.py
PY=${CONDA_EVAL_PATH}/bin/python3
MERGE_PY=${CONDA_TRAIN_PATH}/bin/python3

export RUN_ALPACA=1
export RUN_MT=1
export RUN_ARENA=0
export OUT_DIR

mkdir -p "${OUT_DIR}"

is_merged_model_ready() {
  local merged_dir="$1"
  [[ -f "${merged_dir}/config.json" ]] && \
    ( ls "${merged_dir}"/model*.safetensors 2>/dev/null | grep -q . || [[ -f "${merged_dir}/pytorch_model.bin" ]] )
}

merge_actor_if_needed() {
  local actor_dir="$1"
  local merged_dir="${actor_dir}/hf_merge"

  if is_merged_model_ready "${merged_dir}"; then
    echo "${merged_dir}"
    return 0
  fi

  if [[ ! -d "${actor_dir}" ]]; then
    echo "ERROR: missing actor checkpoint: ${actor_dir}" >&2
    return 1
  fi

  echo "[merge] ${actor_dir} -> ${merged_dir}" >&2
  activate_train_env
  "${MERGE_PY}" -m verl.model_merger merge \
    --backend fsdp --local_dir "${actor_dir}" --target_dir "${merged_dir}" >&2
  activate_eval_env

  if ! is_merged_model_ready "${merged_dir}"; then
    echo "ERROR: merged model is not ready: ${merged_dir}" >&2
    return 1
  fi

  echo "${merged_dir}"
}

write_summary_with_official_lc() {
  local tag="$1"
  local judge_json="${OUT_DIR}/alpacaeval_judge_${tag}.json"
  local glm_json="${OUT_DIR}/alpacaeval_glm_${tag}.json"
  local summary_json="${OUT_DIR}/summary_${tag}.json"
  local summary_txt="${OUT_DIR}/summary_${tag}.txt"
  local mt_json="${OUT_DIR}/mt_bench_judge_${tag}.json"

  if [[ ! -f "${judge_json}" ]]; then
    echo "ERROR: missing judge json for ${tag}: ${judge_json}" >&2
    return 1
  fi

  echo "[glm] official AE-LC for ${tag}"
  "${PY}" "${GLM_PY}" \
    --local_judge_json "${judge_json}" \
    --output_json "${glm_json}" \
    --model_name "${tag}" \
    --baseline_name gpt4_1106_preview \
    --annotator_name local_qwen30b_judge \
    --glm_name length_controlled_v1

  "${PY}" - <<PY
import json
from pathlib import Path

tag = "${tag}"
judge = json.loads(Path("${judge_json}").read_text())
glm = json.loads(Path("${glm_json}").read_text())
mt_path = Path("${mt_json}")
mt = json.loads(mt_path.read_text()) if mt_path.is_file() else {}

ae_wr = float(judge.get("win_rate", 0.0))
ae_lc = float(glm["metrics"]["length_controlled_winrate"]) / 100.0
ae_wr_glm = float(glm["metrics"]["win_rate"]) / 100.0

summary = {
    "tag": tag,
    "judge_model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "metrics": {
        "AE-WR": ae_wr,
        "AE-LC": ae_lc,
        "AE-WR-glm": ae_wr_glm,
        "MT-1T": mt.get("avg_turn1"),
        "MT-2T": mt.get("avg_turn2"),
        "Arena-WR": None,
    },
    "metrics_pct": {
        "AE-WR": round(ae_wr * 100, 2),
        "AE-LC": round(ae_lc * 100, 2),
    },
    "paths": {
        "alpaca_judge_json": "${judge_json}",
        "alpaca_glm_json": "${glm_json}",
        "mt_judge_json": "${mt_json}",
    },
    "note": "AE-LC is official alpaca_eval GLM length_controlled_v1.",
}

Path("${summary_json}").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\\n")
lines = [
    f"TAG: {tag}",
    f"AE-WR: {ae_wr:.4f} ({ae_wr*100:.2f}%)",
    f"AE-LC: {ae_lc:.4f} ({ae_lc*100:.2f}%)  [official GLM]",
    f"MT-1T: {summary['metrics']['MT-1T']}",
    f"MT-2T: {summary['metrics']['MT-2T']}",
    f"summary_json: ${summary_json}",
]
Path("${summary_txt}").write_text("\\n".join(lines) + "\\n")
print("\\n".join(lines))
PY
}

MODEL_PATH="$(merge_actor_if_needed "${ACTOR_DIR}")"

echo "[eval] ${TAG} <- ${MODEL_PATH}"
rm -f "${OUT_DIR}/alpacaeval_${TAG}.json" \
      "${OUT_DIR}/alpacaeval_judge_${TAG}.json" \
      "${OUT_DIR}/alpacaeval_glm_${TAG}.json" \
      "${OUT_DIR}/summary_${TAG}.json" \
      "${OUT_DIR}/summary_${TAG}.txt"
rm -f "third_party/evals/FastChat/fastchat/llm_judge/data/mt_bench/model_answer/${TAG}.jsonl"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}" bash "${EVAL}" "${MODEL_PATH}" "${TAG}"
write_summary_with_official_lc "${TAG}"

echo "[done] ${OUT_DIR}/summary_${TAG}.json"
