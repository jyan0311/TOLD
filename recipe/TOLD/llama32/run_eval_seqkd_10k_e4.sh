#!/usr/bin/env bash
# Eval SeqKD 10k × 4 epochs (1ep warmup + 3ep continue).
# Expects: checkpoints/SPIN_VERL_B1_CHAT/B1_sft_10k_e4_from_warmup_llama32_{1b,3b}/global_step_*
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
activate_eval_env
cd "${REPO_ROOT}"

OUT_DIR=${OUT_DIR:-outputs/fastchat_eval_llama32_e3}
EVAL=recipe/TOLD/scripts/eval/eval_chat.sh
GLM_PY=recipe/TOLD/scripts/eval/compute_alpaca_glm_from_local_judge.py
PY=${CONDA_EVAL_PATH}/bin/python3
export RUN_ALPACA=1 RUN_MT=1 RUN_ARENA=0 OUT_DIR
mkdir -p "${OUT_DIR}"

latest_step_dir() {
  local root="$1"
  ls -d "${root}"/global_step_* 2>/dev/null | sort -V | tail -n1
}

write_official_lc() {
  local tag="$1"
  local judge_json="${OUT_DIR}/alpacaeval_judge_${tag}.json"
  local glm_json="${OUT_DIR}/alpacaeval_glm_${tag}.json"
  local summary_json="${OUT_DIR}/summary_${tag}.json"
  local summary_txt="${OUT_DIR}/summary_${tag}.txt"
  local mt_json="${OUT_DIR}/mt_bench_judge_${tag}.json"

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
ae_wr = float(judge["win_rate"])
ae_lc = float(glm["metrics"]["length_controlled_winrate"]) / 100.0
summary = {
    "tag": tag,
    "judge_model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "metrics": {
        "AE-WR": ae_wr,
        "AE-LC": ae_lc,
        "MT-1T": mt.get("avg_turn1"),
        "MT-2T": mt.get("avg_turn2"),
    },
    "metrics_pct": {"AE-WR": round(ae_wr*100, 2), "AE-LC": round(ae_lc*100, 2)},
    "note": "AE-LC = official GLM length_controlled_v1",
}
Path("${summary_json}").write_text(json.dumps(summary, indent=2) + "\n")
print(f"{tag}: AE-LC={ae_lc*100:.2f}% AE-WR={ae_wr*100:.2f}%")
Path("${summary_txt}").write_text(
    f"TAG: {tag}\nAE-WR: {ae_wr*100:.2f}%\nAE-LC: {ae_lc*100:.2f}% [official GLM]\n"
    f"MT-1T: {mt.get('avg_turn1')}\nMT-2T: {mt.get('avg_turn2')}\n"
)
PY
}

run_one() {
  local size="$1"
  local max_len="$2"
  local root="checkpoints/SPIN_VERL_B1_CHAT/B1_sft_10k_e4_from_warmup_llama32_${size}"
  local ckpt
  ckpt=$(latest_step_dir "${root}")
  if [[ -z "${ckpt}" ]]; then
    echo "[skip] no SeqKD 10k e4 ckpt under ${root}" >&2
    return 0
  fi
  local step
  step=$(basename "${ckpt}" | sed 's/global_step_//')
  local tag="Llama32-${size^^}-SeqKD-10k-e4"
  # bash ${size^^} needs bash 4+; fallback:
  if [[ "${size}" == "1b" ]]; then tag="Llama32-1B-SeqKD-10k-e4"; else tag="Llama32-3B-SeqKD-10k-e4"; fi

  echo "[eval] ${tag} <- ${ckpt} (step ${step})"
  rm -f "${OUT_DIR}/alpacaeval_${tag}.json" "${OUT_DIR}/alpacaeval_judge_${tag}.json"
  MAX_MODEL_LEN="${max_len}" bash "${EVAL}" "${ckpt}" "${tag}"
  write_official_lc "${tag}"
}

run_one 1b 32768
run_one 3b 40960
echo "[done] ${OUT_DIR}"
