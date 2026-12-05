#!/usr/bin/env bash
# Unified Chat benchmark pipeline — fill §1.2-style tables for any model family.
#
# Usage (always set family once):
#   export CHAT_FAMILY=llama32   # or qwen35
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh <command> [args]
#
# Quick start — Llama-3.2 remaining work:
#   export CHAT_FAMILY=llama32
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh status
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh step3-eval-trained
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh step4-wait-gad-1b   # after GAD 1B train
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh step5-dpo-all
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh step6-scrape
#
# Qwen3.5 — same commands, only change CHAT_FAMILY and secrets.env:
#   export CHAT_FAMILY=qwen35
#   cp recipe/TOLD/qwen35/secrets.env.example recipe/TOLD/qwen35/secrets.env  # edit paths
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh step0-prep
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh step1-eval-base
#   bash recipe/TOLD/scripts/chat_table_pipeline.sh step2-train-all
#   ...
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT=${REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}
export REPO_ROOT
cd "${REPO_ROOT}"

CHAT_FAMILY=${CHAT_FAMILY:-llama32}
LIB="${SCRIPT_DIR}/lib/chat_family_${CHAT_FAMILY}.sh"
if [[ ! -f "${LIB}" ]]; then
  echo "ERROR: unknown CHAT_FAMILY=${CHAT_FAMILY} (no ${LIB})" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "${LIB}"

CMD=${1:-help}
shift || true

_submit() {
  echo "[submit] $*"
  "$@"
}

_merge_fsdp_actor() {
  local actor_dir="$1"
  local out="${actor_dir}/hf_merge"
  if [[ -f "${out}/config.json" ]]; then
    echo "[skip] merged: ${out}"
    return 0
  fi
  if [[ ! -d "${actor_dir}" ]]; then
    echo "[skip] missing actor: ${actor_dir}" >&2
    return 0
  fi
  source "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh" 2>/dev/null || true
  if [[ "${CHAT_FAMILY}" == "qwen35" ]]; then
    source "${REPO_ROOT}/recipe/TOLD/qwen35/common_env.sh"
  else
    source "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh"
  fi
  activate_train_env
  echo "[merge] ${actor_dir} -> ${out}"
  "${CONDA_TRAIN_PATH}/bin/python3" -m verl.model_merger merge \
    --backend fsdp --local_dir "${actor_dir}" --target_dir "${out}"
}

_has_summary() {
  local tag="$1" dir="$2"
  [[ -f "${REPO_ROOT}/${dir}/summary_${tag}.json" ]]
}

_ckpt_ready() {
  local path="$1"
  [[ -d "${path}" ]] || [[ -f "${path}/config.json" ]]
}

cmd_status() {
  echo "=== CHAT_FAMILY=${CHAT_FAMILY} table status ==="
  printf "%-12s %-6s %-10s %-10s %-10s\n" "Method" "Size" "Train" "Eval" "Table"
  for size in "${CHAT_SIZES[@]}"; do
    local label base_tag
    label=$(chat_tag_label "${size}")
    base_tag=$(chat_eval_tag "${size}" "Base")
    if _has_summary "${base_tag}" "$(chat_eval_out_base)"; then
      printf "%-12s %-6s %-10s %-10s %-10s\n" "Base" "${label}" "N/A" "done" "filled"
    else
      printf "%-12s %-6s %-10s %-10s %-10s\n" "Base" "${label}" "N/A" "todo" "—"
    fi
  done
  for size in "${CHAT_SIZES[@]}"; do
    local label ckpt tag
    label=$(chat_tag_label "${size}")
    ckpt=$(chat_ckpt_seqkd "${size}")
    tag=$(chat_eval_tag "${size}" "SeqKD")
    if _has_summary "${tag}" "$(chat_eval_out_trained)"; then
      printf "%-12s %-6s %-10s %-10s %-10s\n" "SeqKD" "${label}" "$(_ckpt_ready "${ckpt}" && echo ok || echo missing)" "done" "filled"
    else
      printf "%-12s %-6s %-10s %-10s %-10s\n" "SeqKD" "${label}" "$(_ckpt_ready "${ckpt}" && echo ok || echo missing)" "todo" "—"
    fi
  done
  for size in "${CHAT_SIZES[@]}"; do
    local label ckpt tag
    label=$(chat_tag_label "${size}")
    ckpt=$(chat_ckpt_told "${size}")
    tag=$(chat_eval_tag "${size}" "TOLD")
    if _has_summary "${tag}" "$(chat_eval_out_trained)" || _has_summary "$(chat_eval_tag "${size}" "TOLD-b0p1-e3")" "$(chat_eval_out_trained)"; then
      printf "%-12s %-6s %-10s %-10s %-10s\n" "TOLD" "${label}" "$(_ckpt_ready "${ckpt}" && echo ok || echo missing)" "done" "filled"
    else
      printf "%-12s %-6s %-10s %-10s %-10s\n" "TOLD" "${label}" "$(_ckpt_ready "${ckpt}" && echo ok || echo missing)" "todo" "—"
    fi
  done
  for size in "${CHAT_SIZES[@]}"; do
    local label ckpt tag
    label=$(chat_tag_label "${size}")
    ckpt=$(chat_ckpt_gad "${size}")
    tag=$(chat_eval_tag "${size}" "GAD-b0p1-e3")
    if _has_summary "${tag}" "$(chat_eval_out_trained)"; then
      printf "%-12s %-6s %-10s %-10s %-10s\n" "GAD" "${label}" "$(_ckpt_ready "${ckpt}" && echo ok || echo missing)" "done" "filled"
    else
      printf "%-12s %-6s %-10s %-10s %-10s\n" "GAD" "${label}" "$(_ckpt_ready "${ckpt}" && echo missing || echo missing)" "todo" "—"
    fi
  done
  for size in "${CHAT_SIZES[@]}"; do
    local label ckpt tag
    label=$(chat_tag_label "${size}")
    ckpt=$(chat_ckpt_dpo "${size}")
    tag=$(chat_eval_tag "${size}" "DPO")
    if _has_summary "${tag}" "$(chat_eval_out_dpo)"; then
      printf "%-12s %-6s %-10s %-10s %-10s\n" "DPO" "${label}" "$(_ckpt_ready "${ckpt}" && echo ok || echo missing)" "done" "filled"
    else
      printf "%-12s %-6s %-10s %-10s %-10s\n" "DPO" "${label}" "$(_ckpt_ready "${ckpt}" && echo ok || echo missing)" "todo" "—"
    fi
  done
  for size in "${CHAT_SIZES[@]}"; do
    local label ckpt tag
    label=$(chat_tag_label "${size}")
    ckpt=$(chat_ckpt_dposft "${size}")
    tag=$(chat_eval_tag "${size}" "SFT-DPO")
    if _has_summary "${tag}" "$(chat_eval_out_dpo)"; then
      printf "%-12s %-6s %-10s %-10s %-10s\n" "SFT+DPO" "${label}" "$(_ckpt_ready "${ckpt}" && echo ok || echo missing)" "done" "filled"
    else
      printf "%-12s %-6s %-10s %-10s %-10s\n" "SFT+DPO" "${label}" "$(_ckpt_ready "${ckpt}" && echo missing || echo missing)" "todo" "—"
    fi
  done
}

cmd_step0_prep() {
  echo "[step0] ultrafeedback data"
  bash recipe/TOLD/scripts/train/prep_ultrafeedback.sh 0
  mkdir -p "${DPO_BASE}" "${GAD_SAVE_ROOT}" "${REPO_ROOT}/logs_v1"
}

cmd_step1_eval_base() {
  echo "[step1] Base chat eval (both sizes)"
  if [[ "${CHAT_FAMILY}" == "llama32" ]]; then
    _submit sbatch "${REPO_ROOT}/recipe/TOLD/llama32/submit_eval_base.slurm"
  else
    export CONDA_ENV_PATH="${CONDA_EVAL_PATH}"
    export RUN_ALPACA=1 RUN_MT=1 RUN_ARENA=0
    for size in "${CHAT_SIZES[@]}"; do
      local model tag max_len
      model=$(chat_model_path "${size}")
      tag=$(chat_eval_tag "${size}" "Base")
      max_len=$(chat_max_model_len "${size}")
      OUT_DIR=$(chat_eval_out_base) MAX_MODEL_LEN="${max_len}" \
        bash recipe/TOLD/scripts/eval/eval_chat.sh "${model}" "${tag}"
    done
  fi
}

cmd_step2_train_all() {
  for size in "${CHAT_SIZES[@]}"; do
    chat_submit_seqkd "${size}"
    chat_submit_told "${size}"
    chat_submit_gad "${size}"
  done
}

cmd_step2_train_seqkd() {
  for size in "${CHAT_SIZES[@]}"; do chat_submit_seqkd "${size}"; done
}

cmd_step2_train_told() {
  for size in "${CHAT_SIZES[@]}"; do chat_submit_told "${size}"; done
}

cmd_step2_train_gad() {
  for size in "${CHAT_SIZES[@]}"; do chat_submit_gad "${size}"; done
}

cmd_step2_train_gad_one() {
  local size=${1:?usage: step2-train-gad-one <size>}
  chat_submit_gad "${size}"
}

cmd_step3_eval_trained() {
  echo "[step3] SeqKD + TOLD + GAD trained eval"
  if [[ "${CHAT_FAMILY}" == "llama32" ]]; then
    _submit sbatch "${REPO_ROOT}/recipe/TOLD/llama32/submit_eval_trained.slurm"
  else
    echo "TODO: add recipe/TOLD/qwen35/submit_eval_trained.slurm (mirror llama32)" >&2
    exit 1
  fi
}

cmd_step4_wait_gad_1b() {
  if [[ "${CHAT_FAMILY}" != "llama32" ]]; then
    echo "[step4] re-run step3-eval-trained after GAD train completes for all sizes"
    cmd_step3_eval_trained
    return
  fi
  echo "[step4] GAD 1B: ensure training finished, then re-submit trained eval"
  chat_submit_gad 1b
  echo "After job completes: bash recipe/TOLD/scripts/chat_table_pipeline.sh step3-eval-trained"
}

cmd_step5_dpo_merge_warmup() {
  echo "[step5a] merge TOLD warmup checkpoints for SFT+DPO"
  for size in "${CHAT_SIZES[@]}"; do
    _merge_fsdp_actor "$(chat_warmup_fsdp_ckpt "${size}")"
  done
}

cmd_step5_dpo_gen() {
  local dpo_dir
  dpo_dir=$(chat_dpo_script_dir)
  if [[ ! -f "${dpo_dir}/submit_generate_rejected.sh" ]]; then
    echo "ERROR: DPO scripts missing at ${dpo_dir}" >&2
    echo "  For qwen35: cp -r recipe/SPIN_VERL/llama32/submit_{generate_rejected,dpo_train,dposft_train}.sh ${dpo_dir}/" >&2
    echo "  Then change 'source .../llama32/common_env' -> qwen35/common_env and function names." >&2
    exit 1
  fi
  for size in "${CHAT_SIZES[@]}"; do
    _submit sbatch --export=ALL,SIZE="${size}",TRACK=dpo,OUTPUT_PATH="$(chat_dpo_pairs_path dpo "${size}")" \
      "${dpo_dir}/submit_generate_rejected.sh"
    _submit sbatch --export=ALL,SIZE="${size}",TRACK=dposft,WARMUP_CKPT="$(chat_warmup_hf_merge "${size}")",OUTPUT_PATH="$(chat_dpo_pairs_path dposft "${size}")" \
      "${dpo_dir}/submit_generate_rejected.sh"
  done
}

cmd_step5_dpo_train() {
  local dpo_dir
  dpo_dir=$(chat_dpo_script_dir)
  for size in "${CHAT_SIZES[@]}"; do
    _submit sbatch --export=ALL,SIZE="${size}",DPO_DATA="$(chat_dpo_pairs_path dpo "${size}")" \
      "${dpo_dir}/submit_dpo_train.sh"
    _submit sbatch --export=ALL,SIZE="${size}",INIT_MODEL="$(chat_warmup_hf_merge "${size}")",DPO_DATA="$(chat_dpo_pairs_path dposft "${size}")" \
      "${dpo_dir}/submit_dposft_train.sh"
  done
}

cmd_step5_dpo_all() {
  cmd_step5_dpo_merge_warmup
  cmd_step5_dpo_gen
  echo "[step5] wait for gen jobs, then: bash recipe/TOLD/scripts/chat_table_pipeline.sh step5-dpo-train"
}

cmd_step5_eval_dpo() {
  export CONDA_ENV_PATH="${CONDA_EVAL_PATH}"
  export RUN_ALPACA=1 RUN_MT=1 RUN_ARENA=0
  local out
  out=$(chat_eval_out_dpo)
  for size in "${CHAT_SIZES[@]}"; do
    local max_len tag ckpt
    max_len=$(chat_max_model_len "${size}")
    tag=$(chat_eval_tag "${size}" "DPO")
    ckpt=$(chat_ckpt_dpo "${size}")
    OUT_DIR="${out}" MAX_MODEL_LEN="${max_len}" \
      bash recipe/TOLD/scripts/eval/eval_chat.sh "${ckpt}" "${tag}"
    tag=$(chat_eval_tag "${size}" "SFT-DPO")
    ckpt=$(chat_ckpt_dposft "${size}")
    OUT_DIR="${out}" MAX_MODEL_LEN="${max_len}" \
      bash recipe/TOLD/scripts/eval/eval_chat.sh "${ckpt}" "${tag}"
  done
}

cmd_step6_scrape() {
  python3 - <<'PY'
import json, glob, os

family = os.environ.get("CHAT_FAMILY", "llama32")
roots = {
    "llama32": ["outputs/fastchat_eval_llama32_base",
                "outputs/fastchat_eval_llama32_trained",
                "outputs/fastchat_eval_llama32_dpo"],
    "qwen35": ["outputs/fastchat_eval_qwen35_base",
               "outputs/fastchat_eval_qwen35_trained",
               "outputs/fastchat_eval_qwen35_dpo"],
}
print(f"=== Scrape CHAT_FAMILY={family} ===")
for root in roots.get(family, []):
    for f in sorted(glob.glob(root + "/summary_*.json")):
        d = json.load(open(f))
        m = d.get("metrics", {})
        if not m:
            continue
        tag = d.get("tag", os.path.basename(f))
        lc, wr = m.get("AE-LC"), m.get("AE-WR")
        print(f"{tag:42s}  LC={lc*100:.2f}%  WR={wr*100:.2f}%  "
              f"MT1={m.get('MT-1T','—'):.2f}  MT2={m.get('MT-2T','—'):.2f}  [{f}]")
PY
}

cmd_help() {
  cat <<EOF
Chat table pipeline (CHAT_FAMILY=${CHAT_FAMILY})

Environment (set once per session):
  export CHAT_FAMILY=llama32    # or qwen35
  cd ${REPO_ROOT}

Commands — run in order for a fresh family:
  step0-prep              Shared ultrafeedback data + dirs
  step1-eval-base         Base row (AE + MT)
  step2-train-all         SeqKD + TOLD + GAD (all sizes)
  step2-train-{seqkd,told,gad}     Per-method training
  step2-train-gad-one <size>       Single-size GAD retry
  step3-eval-trained      SeqKD / TOLD / GAD eval batch
  step4-wait-gad-1b       Llama: finish GAD 1B then re-eval
  step5-dpo-merge-warmup  Merge warmup for SFT+DPO
  step5-dpo-gen           Generate rejected pairs (dpo + dposft)
  step5-dpo-train         DPO + SFT+DPO training
  step5-dpo-all           merge + gen (train after gen jobs finish)
  step5-eval-dpo          DPO / SFT+DPO chat eval
  step6-scrape            Print numbers for manual table fill
  status                  Quick checklist

Llama-3.2 — remaining to fill §1.2 (2026-07-03):
  1. step3-eval-trained          # SeqKD/TOLD/GAD-3B (job may already be queued)
  2. step4-wait-gad-1b         # after GAD 1B train
  3. step5-dpo-all && (wait) step5-dpo-train && step5-eval-dpo
  4. step6-scrape

Qwen3.5 — only change CHAT_FAMILY + secrets.env, then step0 → step6.
  DPO scripts: copy from recipe/SPIN_VERL/llama32/ to recipe/SPIN_VERL/qwen35/ first.
EOF
}

case "${CMD}" in
  status) cmd_status "$@" ;;
  step0-prep) cmd_step0_prep "$@" ;;
  step1-eval-base) cmd_step1_eval_base "$@" ;;
  step2-train-all) cmd_step2_train_all "$@" ;;
  step2-train-seqkd) cmd_step2_train_seqkd "$@" ;;
  step2-train-told) cmd_step2_train_told "$@" ;;
  step2-train-gad) cmd_step2_train_gad "$@" ;;
  step2-train-gad-one) cmd_step2_train_gad_one "$@" ;;
  step3-eval-trained) cmd_step3_eval_trained "$@" ;;
  step4-wait-gad-1b) cmd_step4_wait_gad_1b "$@" ;;
  step5-dpo-merge-warmup) cmd_step5_dpo_merge_warmup "$@" ;;
  step5-dpo-gen) cmd_step5_dpo_gen "$@" ;;
  step5-dpo-train) cmd_step5_dpo_train "$@" ;;
  step5-dpo-all) cmd_step5_dpo_all "$@" ;;
  step5-eval-dpo) cmd_step5_eval_dpo "$@" ;;
  step6-scrape) cmd_step6_scrape "$@" ;;
  help|*) cmd_help ;;
esac
