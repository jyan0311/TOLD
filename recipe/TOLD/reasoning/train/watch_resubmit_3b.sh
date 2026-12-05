#!/usr/bin/env bash
###############################################################################
# Monitor 3B IGD job until global_step_<TARGET_STEP> is saved on disk,
# then cancel the running Slurm job and resubmit for resume training.
#
# Typical use (login node, background):
#   cd ${REPO_ROOT}
#   nohup bash recipe/TOLD/reasoning/train/watch_resubmit_3b.sh \
#       > logs_our/watch_resubmit_3b.log 2>&1 &
#
# Dry-run (only watch, no scancel / no sbatch):
#   DRY_RUN=1 bash recipe/TOLD/reasoning/train/watch_resubmit_3b.sh
#
# Environment overrides:
#   JOB_ID=58047714          # Slurm job to cancel after save
#   TARGET_STEP=500          # Wait for this checkpoint
#   RESUBMIT_TIME=48:00:00   # Requested wall time for new job
#   IGD_SAVE_FREQ=100        # Denser saves on resume (see note below)
#   IGD_MAX_CKPT=3           # Keep at most 3 IGD checkpoints on disk (auto-delete older)
#   POLL_SEC=60              # Poll interval
#   DRY_RUN=1                # Skip scancel/sbatch
###############################################################################
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"

JOB_ID="${JOB_ID:-58047714}"
TARGET_STEP="${TARGET_STEP:-500}"
RESUBMIT_TIME="${RESUBMIT_TIME:-24:00:00}"
IGD_SAVE_FREQ="${IGD_SAVE_FREQ:-100}"
IGD_MAX_CKPT="${IGD_MAX_CKPT:-3}"
POLL_SEC="${POLL_SEC:-60}"
DRY_RUN="${DRY_RUN:-0}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-told_seqkd_bt_llama32_3b_openr1}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/TOLD/${EXPERIMENT_NAME}}"
STEP_DIR="${CKPT_ROOT}/global_step_${TARGET_STEP}"
ACTOR_DIR="${STEP_DIR}/actor"
TRACKER_FILE="${CKPT_ROOT}/latest_checkpointed_iteration.txt"
SUBMIT_SCRIPT="${SUBMIT_SCRIPT:-recipe/TOLD/reasoning/train/submit_3b.slurm}"
LOG_GLOB="${LOG_GLOB:-logs_our/sft_then_igd_${JOB_ID}.out}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

checkpoint_ready() {
  [[ -d "${ACTOR_DIR}" ]] || return 1
  # Require at least one FSDP model shard from rank 0
  compgen -G "${ACTOR_DIR}/model_world_size_*_rank_0.pt" > /dev/null || return 1
  return 0
}

write_tracker() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] would write ${TRACKER_FILE} -> ${TARGET_STEP}"
    return 0
  fi
  mkdir -p "${CKPT_ROOT}"
  echo "${TARGET_STEP}" > "${TRACKER_FILE}"
  log "Wrote tracker: ${TRACKER_FILE} = $(cat "${TRACKER_FILE}")"
}

cancel_job() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] would run: scancel ${JOB_ID}"
    return 0
  fi
  if squeue -h -j "${JOB_ID}" &>/dev/null; then
    log "Cancelling Slurm job ${JOB_ID} ..."
    scancel "${JOB_ID}"
    # Wait until job leaves queue (max ~5 min)
    for _ in $(seq 1 60); do
      if ! squeue -h -j "${JOB_ID}" &>/dev/null; then
        log "Job ${JOB_ID} is no longer in queue."
        return 0
      fi
      sleep 5
    done
    log "WARNING: job ${JOB_ID} still in queue after scancel; continuing anyway."
  else
    log "Job ${JOB_ID} not in queue (already finished or cancelled)."
  fi
}

resubmit_job() {
  local cmd=(
    sbatch
    --time="${RESUBMIT_TIME}"
  )
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] would run:"
    log "  IGD_SAVE_FREQ=${IGD_SAVE_FREQ} IGD_MAX_CKPT=${IGD_MAX_CKPT} ${cmd[*]} ${SUBMIT_SCRIPT}"
    return 0
  fi
  log "Resubmitting: IGD_SAVE_FREQ=${IGD_SAVE_FREQ} IGD_MAX_CKPT=${IGD_MAX_CKPT} ${cmd[*]} ${SUBMIT_SCRIPT}"
  # shellcheck disable=SC2086
  NEW_JOB_ID=$(IGD_SAVE_FREQ="${IGD_SAVE_FREQ}" IGD_MAX_CKPT="${IGD_MAX_CKPT}" "${cmd[@]}" "${SUBMIT_SCRIPT}" | awk '{print $NF}')
  log "New job submitted: ${NEW_JOB_ID}"
  log "Monitor: tail -f logs_our/sft_then_igd_${NEW_JOB_ID}.out"
  log "Resume should log: [SPIN_VERL] Resuming from .../global_step_${TARGET_STEP}"
}

show_status() {
  local latest_step=""
  if [[ -f "${LOG_GLOB}" ]]; then
    latest_step=$(rg -o "step:[0-9]+" "${LOG_GLOB}" 2>/dev/null | tail -1 | cut -d: -f2 || true)
  fi
  log "poll | job=${JOB_ID} target=global_step_${TARGET_STEP} | log_step=${latest_step:-unknown} | ckpt_ready=$(checkpoint_ready && echo yes || echo no)"
}

main() {
  log "=== watch_and_resubmit_3b_igd ==="
  log "REPO_ROOT=${REPO_ROOT}"
  log "JOB_ID=${JOB_ID} TARGET_STEP=${TARGET_STEP} CKPT_ROOT=${CKPT_ROOT}"
  log "RESUBMIT_TIME=${RESUBMIT_TIME} IGD_SAVE_FREQ=${IGD_SAVE_FREQ} IGD_MAX_CKPT=${IGD_MAX_CKPT} DRY_RUN=${DRY_RUN}"
  log "Waiting for checkpoint: ${STEP_DIR}/actor/model_world_size_*_rank_0.pt"
  log "Log file (optional): ${LOG_GLOB}"

  if checkpoint_ready; then
    log "Checkpoint already exists — skipping wait."
  else
    while true; do
      show_status
      if checkpoint_ready; then
        log "Checkpoint global_step_${TARGET_STEP} is ready."
        break
      fi
      # Also accept log evidence (save can finish slightly after dir appears)
      if [[ -f "${LOG_GLOB}" ]] && rg -q "global_step_${TARGET_STEP}/actor/model_world_size" "${LOG_GLOB}" 2>/dev/null; then
        sleep 30
        if checkpoint_ready; then
          log "Checkpoint confirmed after log save message."
          break
        fi
      fi
      sleep "${POLL_SEC}"
    done
  fi

  write_tracker
  cancel_job
  resubmit_job
  log "Done."
}

main "$@"
