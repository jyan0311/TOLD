#!/usr/bin/env bash
# Checkpoint / naming manifest for Qwen3.5 Chat table experiments.
# Sourced by chat_table_pipeline.sh — do not run directly.

CHAT_FAMILY=qwen35
CHAT_SIZES=(0.8b 4b)
CHAT_LARGE_SIZE=4b

source "${REPO_ROOT}/recipe/TOLD/qwen35/common_env.sh"

chat_model_path() { qwen35_model_path "$1"; }
chat_exp_suffix() { qwen35_exp_suffix "$1"; }
chat_sft_lr() { echo "8e-5"; }

chat_tag_label() {
  local size="$1"
  case "${size}" in
    0.8b|0.8B|08b) echo "0.8B" ;;
    4b|4B) echo "4B" ;;
    *) echo "${size}" ;;
  esac
}

chat_eval_tag() {
  echo "Qwen35-$(chat_tag_label "$1")-$2"
}

chat_eval_out_base() { echo "outputs/fastchat_eval_qwen35_base"; }
chat_eval_out_trained() { echo "outputs/fastchat_eval_qwen35_trained"; }
chat_eval_out_dpo() { echo "outputs/fastchat_eval_qwen35_dpo"; }

chat_max_model_len() {
  local size="$1"
  if [[ "${size}" == "${CHAT_LARGE_SIZE}" ]]; then
    echo 40960
  else
    echo 32768
  fi
}

chat_warmup_actor_ckpt() {
  local suffix
  suffix=$(chat_exp_suffix "$1")
  echo "${REPO_ROOT}/checkpoints/SPIN_VERL_B_CHAT_IGDSTN/B4_igdstn_restart_warmup_base_${suffix}/global_step_39/actor"
}

chat_warmup_hf_merge() {
  echo "$(chat_warmup_actor_ckpt "$1")/hf_merge"
}

chat_ckpt_seqkd() {
  local suffix
  suffix=$(chat_exp_suffix "$1")
  echo "${REPO_ROOT}/checkpoints/SPIN_VERL_B1_CHAT/B1_sft_restart_base_${suffix}/global_step_714"
}

chat_ckpt_told() {
  local suffix
  suffix=$(chat_exp_suffix "$1")
  echo "${REPO_ROOT}/checkpoints/TOLD_CHAT/told_${suffix}/global_step_800/actor"
}

chat_ckpt_gad() {
  local suffix
  suffix=$(chat_exp_suffix "$1")
  echo "${GAD_SAVE_ROOT}/GAD_ultrafeedback/gad_${suffix}/global_step_115/actor"
}

chat_ckpt_dpo() {
  echo "${DPO_BASE}/dpo_$(chat_exp_suffix "$1")"
}

chat_ckpt_dposft() {
  echo "${DPO_BASE}/dposft_$(chat_exp_suffix "$1")"
}

chat_dpo_pairs_path() {
  local track="$1" size="$2"
  local suffix
  suffix=$(chat_exp_suffix "${size}")
  echo "${DPO_BASE}/b1_train_dpo_pairs_${suffix}_${track}_10000.jsonl"
}

chat_dpo_script_dir() {
  echo "${REPO_ROOT}/recipe/SPIN_VERL/qwen35"
}

chat_submit_seqkd() {
  local size="$1" suffix model
  suffix=$(chat_exp_suffix "${size}")
  model=$(chat_model_path "${size}")
  MODEL_PATH="${model}" EXPERIMENT_NAME="seqkd_${suffix}" WANDB_NAME="seqkd_${suffix}" \
    sbatch "${REPO_ROOT}/recipe/TOLD/slurm/submit_seqkd_restart_1p5b.slurm"
}

chat_submit_told() {
  local size="$1" suffix model
  suffix=$(chat_exp_suffix "${size}")
  model=$(chat_model_path "${size}")
  MODEL_PATH="${model}" EXPERIMENT_NAME="told_${suffix}" WANDB_NAME="told_${suffix}" \
    TOTAL_STEPS=800 \
    sbatch "${REPO_ROOT}/recipe/TOLD/slurm/submit_train_restart_1p5b.slurm"
}

chat_submit_gad() {
  local size="$1" suffix model
  suffix=$(chat_exp_suffix "${size}")
  model=$(chat_model_path "${size}")
  MODEL_PATH="${model}" EXPERIMENT_NAME="gad_${suffix}" SAVE_ROOT="${GAD_SAVE_ROOT}" \
    sbatch "${REPO_ROOT}/recipe/TOLD/slurm/submit_gad_chat.slurm"
}
