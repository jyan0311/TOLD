#!/usr/bin/env bash
# Checkpoint / naming manifest for Llama-3.2 Chat table experiments.
# Sourced by chat_table_pipeline.sh — do not run directly.

CHAT_FAMILY=llama32
CHAT_SIZES=(1b 3b)
CHAT_LARGE_SIZE=3b   # use MAX_MODEL_LEN=40960

source "${REPO_ROOT}/recipe/TOLD/llama32/common_env.sh"

chat_model_path() { llama32_model_path "$1"; }
chat_exp_suffix() { llama32_exp_suffix "$1"; }
chat_sft_lr() { llama32_sft_lr "$1"; }

chat_tag_label() {
  local size="$1"
  case "${size}" in
    1b|1B) echo "1B" ;;
    3b|3B) echo "3B" ;;
    *) echo "${size}" ;;
  esac
}

chat_eval_tag() {
  echo "Llama32-$(chat_tag_label "$1")-$2"
}

chat_eval_out_base() { echo "outputs/fastchat_eval_llama32_base"; }
chat_eval_out_trained() { echo "outputs/fastchat_eval_llama32_trained"; }
chat_eval_out_dpo() { echo "outputs/fastchat_eval_llama32_dpo"; }

chat_max_model_len() {
  local size="$1"
  if [[ "${size}" == "${CHAT_LARGE_SIZE}" ]]; then
    echo 40960
  else
    echo 32768
  fi
}

# TOLD warmup FSDP dir (1-epoch SFT before IGD); used by SFT+DPO rejected gen & init.
chat_warmup_fsdp_ckpt() {
  local suffix
  suffix=$(chat_exp_suffix "$1")
  echo "${REPO_ROOT}/checkpoints/SPIN_VERL_B_CHAT_IGDSTN/B4_igdstn_restart_warmup_base_${suffix}_warmup/global_step_39"
}

chat_warmup_hf_merge() {
  echo "$(chat_warmup_fsdp_ckpt "$1")/hf_merge"
}

chat_ckpt_seqkd() {
  local suffix
  suffix=$(chat_exp_suffix "$1")
  echo "${REPO_ROOT}/checkpoints/SPIN_VERL_B1_CHAT/B1_sft_restart_base_${suffix}/global_step_714"
}

chat_ckpt_told() {
  local size="$1"
  if [[ "${size}" == "1b" || "${size}" == "1B" ]]; then
    echo "${REPO_ROOT}/checkpoints/SPIN_VERL_B_CHAT_IGDSTN/B4_igdstn_restart_warmup_base_llama32_1b/global_step_800/actor"
  else
    echo "${REPO_ROOT}/checkpoints/TOLD_CHAT/told_chat_llama32_3b_b0p1_e3/global_step_115/actor"
  fi
}

chat_ckpt_gad() {
  local size="$1"
  if [[ "${size}" == "1b" || "${size}" == "1B" ]]; then
    echo "${GAD_SAVE_ROOT}/gad_ultrafeedback_llama32_1b/global_step_115/actor"
  else
    echo "${GAD_SAVE_ROOT}/gad_ultrafeedback_llama32_3b/global_step_115/actor"
  fi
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
  echo "${REPO_ROOT}/recipe/SPIN_VERL/llama32"
}

chat_submit_seqkd() {
  local size="$1"
  local slurm model exp lr
  if [[ "${size}" == "1b" ]]; then
    slurm=recipe/SPIN_VERL/submit_b1_chat_sft_restart_base_1p5b.slurm
    exp=B1_sft_restart_base_llama32_1b
    lr=8e-5
  else
    slurm=recipe/SPIN_VERL/submit_b1_chat_sft_restart_base_3b.slurm
    exp=B1_sft_restart_base_llama32_3b
    lr=5e-5
  fi
  model=$(chat_model_path "${size}")
  MODEL_PATH="${model}" EXPERIMENT_NAME="${exp}" WANDB_NAME="${exp}" LR="${lr}" \
    sbatch --export=ALL,HF_TOKEN,HUGGING_FACE_HUB_TOKEN \
    "${REPO_ROOT}/${slurm}"
}

chat_submit_told() {
  local size="$1"
  local slurm model exp ref
  if [[ "${size}" == "1b" ]]; then
    slurm=recipe/SPIN_VERL/submit_b4_chat_igdstn_restart_warmup_1p5b.slurm
    exp=B4_igdstn_restart_warmup_base_llama32_1b
    ref=B1_sft_restart_base_llama32_1b
  else
    # 3B full TOLD via TOLD_CHAT pipeline (BETA=0.1, 3 epochs)
    MODEL_PATH=$(chat_model_path 3b) \
      EXPERIMENT_NAME=told_chat_llama32_3b_b0p1_e3 \
      BETA=0.1 TRAIN_EPOCHS=3 SFT_WARMUP_EPOCHS=0 \
      sbatch --job-name=told_chat_train \
        --export=ALL,HF_TOKEN,HUGGING_FACE_HUB_TOKEN \
        "${REPO_ROOT}/recipe/TOLD/slurm/submit_train.slurm"
    return 0
  fi
  model=$(chat_model_path "${size}")
  MODEL_PATH="${model}" EXPERIMENT_NAME="${exp}" WANDB_NAME="${exp}" B1_REF_EXPERIMENT="${ref}" \
    sbatch --export=ALL,HF_TOKEN,HUGGING_FACE_HUB_TOKEN \
    "${REPO_ROOT}/${slurm}"
}

chat_submit_gad() {
  local size="$1"
  MODEL_PATH=$(chat_model_path "${size}") \
    EXPERIMENT_NAME="gad_ultrafeedback_llama32_${size}_b0p1_e3" \
    WANDB_NAME="gad_ultrafeedback_llama32_${size}_b0p1_e3" \
    SAVE_ROOT="${GAD_SAVE_ROOT}" \
    BETA=0.1 TRAIN_EPOCHS=3 SFT_WARMUP_EPOCHS=0 \
    sbatch --job-name="gad_uf_${size}" \
      --export=ALL,HF_TOKEN,HUGGING_FACE_HUB_TOKEN,GAD_SAVE_ROOT \
      "${REPO_ROOT}/recipe/TOLD/slurm/submit_gad_chat.slurm"
}
