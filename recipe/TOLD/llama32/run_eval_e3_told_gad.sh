#!/usr/bin/env bash
# Re-eval TOLD / GAD 3-epoch (BETA=0.1) checkpoints with official AE-LC (GLM).
#
# Checkpoints:
#   TOLD 1B: told_chat_llama32_1b_b0p1_e3/global_step_115  (train if missing)
#   TOLD 3B: told_chat_llama32_3b_b0p1_e3/global_step_115
#   GAD  1B: gad_ultrafeedback_llama32_1b_b0p1_e3/global_step_115
#   GAD  3B: gad_ultrafeedback_llama32_3b_b0p1_e3/global_step_115
#
# Usage:
#   bash recipe/TOLD/llama32/run_eval_e3_told_gad.sh
#   sbatch recipe/TOLD/llama32/submit_eval_e3_told_gad.slurm
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
activate_eval_env
cd "${REPO_ROOT}"

OUT_DIR=${OUT_DIR:-outputs/fastchat_eval_llama32_e3}
EVAL=recipe/TOLD/scripts/eval/eval_chat.sh
GLM_PY=recipe/TOLD/scripts/eval/compute_alpaca_glm_from_local_judge.py
PY=${CONDA_EVAL_PATH}/bin/python3
MERGE_PY=${CONDA_TRAIN_PATH}/bin/python3

export RUN_ALPACA=1
export RUN_MT=1
export RUN_ARENA=0
export OUT_DIR

mkdir -p "${OUT_DIR}"

merge_actor_if_needed() {
  local actor_dir="$1"
  local out="${actor_dir}/hf_merge"
  if [[ -f "${out}/config.json" ]]; then
    echo "[skip] merged: ${out}"
    return 0
  fi
  if [[ ! -d "${actor_dir}" ]]; then
    echo "[skip] missing actor: ${actor_dir}" >&2
    return 1
  fi
  echo "[merge] ${actor_dir} -> ${out}"
  activate_train_env
  "${MERGE_PY}" -m verl.model_merger merge \
    --backend fsdp --local_dir "${actor_dir}" --target_dir "${out}"
  activate_eval_env
}

write_summary_with_official_lc() {
  local tag="$1"
  local judge_json="${OUT_DIR}/alpacaeval_judge_${tag}.json"
  local glm_json="${OUT_DIR}/alpacaeval_glm_${tag}.json"
  local summary_json="${OUT_DIR}/summary_${tag}.json"
  local summary_txt="${OUT_DIR}/summary_${tag}.txt"
  local mt_json="${OUT_DIR}/mt_bench_judge_${tag}.json"

  if [[ ! -f "${judge_json}" ]]; then
    echo "[warn] missing judge json for ${tag}" >&2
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

# Local WR is 0-1; official GLM metrics are 0-100.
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
    "note": "AE-LC is official alpaca_eval GLM length_controlled_v1 (not local alpha=0).",
}
Path("${summary_json}").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
lines = [
    f"TAG: {tag}",
    f"AE-WR: {ae_wr:.4f} ({ae_wr*100:.2f}%)",
    f"AE-LC: {ae_lc:.4f} ({ae_lc*100:.2f}%)  [official GLM]",
    f"MT-1T: {summary['metrics']['MT-1T']}",
    f"MT-2T: {summary['metrics']['MT-2T']}",
    f"summary_json: ${summary_json}",
]
Path("${summary_txt}").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
}

run_one() {
  local ckpt="$1"
  local tag="$2"
  local max_len="${3:-32768}"

  if [[ ! -d "${ckpt}" ]]; then
    echo "[skip] missing checkpoint: ${ckpt}" >&2
    return 0
  fi

  # Prefer actor/hf_merge if present; else merge actor FSDP dir.
  local eval_path="${ckpt}"
  if [[ -d "${ckpt}/hf_merge" ]]; then
    eval_path="${ckpt}/hf_merge"
  elif [[ -f "${ckpt}/model_world_size_1_rank_0.pt" || -f "${ckpt}/fsdp_config.json" ]]; then
    merge_actor_if_needed "${ckpt}" || return 0
    eval_path="${ckpt}/hf_merge"
  fi

  echo "[eval] ${tag} <- ${eval_path} (MAX_MODEL_LEN=${max_len})"
  # Force fresh gen/judge for e3 tags (do not reuse old partial outputs).
  rm -f "${OUT_DIR}/alpacaeval_${tag}.json" \
        "${OUT_DIR}/alpacaeval_judge_${tag}.json" \
        "${OUT_DIR}/summary_${tag}.json"
  rm -f "third_party/evals/FastChat/fastchat/llm_judge/data/mt_bench/model_answer/${tag}.jsonl"

  MAX_MODEL_LEN="${max_len}" bash "${EVAL}" "${eval_path}" "${tag}"
  write_summary_with_official_lc "${tag}"
}

echo "=== Eval TOLD / GAD 3-epoch (BETA=0.1), official AE-LC ==="

# TOLD 1B e3 (may be missing until train finishes)
run_one \
  "checkpoints/TOLD_CHAT/told_chat_llama32_1b_b0p1_e3/global_step_115/actor" \
  "Llama32-1B-TOLD-e3" 32768

# TOLD 3B e3
run_one \
  "checkpoints/TOLD_CHAT/told_chat_llama32_3b_b0p1_e3/global_step_115/actor" \
  "Llama32-3B-TOLD-e3" 40960

# GAD 1B e3 (full retrain, not partial step280)
run_one \
  "${GAD_SAVE_ROOT}/gad_ultrafeedback_llama32_1b/global_step_115/actor" \
  "Llama32-1B-GAD-e3" 32768

# GAD 3B e3
run_one \
  "${GAD_SAVE_ROOT}/gad_ultrafeedback_llama32_3b/global_step_115/actor" \
  "Llama32-3B-GAD-e3" 40960

echo
echo "=== Final table (official AE-LC) ==="
"${PY}" - <<'PY'
import json
from pathlib import Path
out = Path("outputs/fastchat_eval_llama32_e3")
print(f"{'Tag':28s} {'AE-LC':>8s} {'AE-WR':>8s} {'MT-1T':>7s} {'MT-2T':>7s}")
for f in sorted(out.glob("summary_*.json")):
    d = json.loads(f.read_text())
    m = d["metrics"]
    pct = d.get("metrics_pct", {})
    lc = pct.get("AE-LC", (m.get("AE-LC") or 0) * 100)
    wr = pct.get("AE-WR", (m.get("AE-WR") or 0) * 100)
    print(f"{d['tag']:28s} {lc:8.2f} {wr:8.2f} {m.get('MT-1T') or 0:7.2f} {m.get('MT-2T') or 0:7.2f}")
PY

echo "[done] summaries under ${OUT_DIR}"
