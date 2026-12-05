#!/usr/bin/env bash
# Verify outputs of submit_sft_continue.slurm (SFT continuation run).
#
# Usage:
#   bash recipe/TOLD/reasoning/train/verify_sft_continue.sh \
#     --experiment seqkd_llama32_1b_openr1_ep2to5 \
#     --job-id 58130601 \
#     --extra-epochs 4
#
# Optional:
#   --init-model PATH   expected init hf_merge (1ep SFT)
#   --smoke-load        load ep5 with transformers (needs verl_high)
#   --eval-ep N         submit LightEval n=1 for hf_merge_epN (needs sbatch)

set -eo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
WANDB_PROJECT=${WANDB_PROJECT:-TOLD}
EXPERIMENT_NAME=""
JOB_ID=""
EXTRA_EPOCHS=4
INIT_MODEL=""
SMOKE_LOAD=0
EVAL_EP=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --experiment) EXPERIMENT_NAME="$2"; shift 2 ;;
    --job-id) JOB_ID="$2"; shift 2 ;;
    --extra-epochs) EXTRA_EPOCHS="$2"; shift 2 ;;
    --init-model) INIT_MODEL="$2"; shift 2 ;;
    --smoke-load) SMOKE_LOAD=1; shift ;;
    --eval-ep) EVAL_EP="$2"; shift 2 ;;
    -h|--help)
      sed -n '1,20p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${EXPERIMENT_NAME}" ]]; then
  echo "ERROR: --experiment is required" >&2
  exit 1
fi

CKPT_ROOT="${REPO_ROOT}/checkpoints/${WANDB_PROJECT}/${EXPERIMENT_NAME}"
LOG_TRAIN="${REPO_ROOT}/logs/${EXPERIMENT_NAME}_${JOB_ID}.log"
LOG_SLURM="${REPO_ROOT}/logs/sft_continue_${JOB_ID}.out"

fail=0
pass() { echo "[PASS] $*"; }
warn() { echo "[WARN] $*"; }
fail_msg() { echo "[FAIL] $*"; fail=1; }

echo "=== SFT continue verification ==="
echo "experiment : ${EXPERIMENT_NAME}"
echo "ckpt_root  : ${CKPT_ROOT}"
echo "extra_ep   : ${EXTRA_EPOCHS}"
[[ -n "${JOB_ID}" ]] && echo "job_id     : ${JOB_ID}"

# 1) Slurm job status
if [[ -n "${JOB_ID}" ]]; then
  if command -v sacct >/dev/null 2>&1; then
    state=$(sacct -j "${JOB_ID}" --format=JobID,State,ExitCode -n -P 2>/dev/null | head -1 || true)
    if [[ -n "${state}" ]]; then
      echo "sacct      : ${state}"
      if [[ "${state}" == *"COMPLETED"* && "${state}" == *"0:0"* ]]; then
        pass "Slurm job ${JOB_ID} COMPLETED with exit 0"
      else
        fail_msg "Slurm job ${JOB_ID} not COMPLETED/0:0 (${state})"
      fi
    else
      warn "sacct returned empty for job ${JOB_ID}"
    fi
  fi
fi

# 2) Logs
if [[ -n "${JOB_ID}" && -f "${LOG_SLURM}" ]]; then
  if grep -q '\[done\] checkpoints under' "${LOG_SLURM}"; then
    pass "Slurm log contains merge completion marker"
  else
    fail_msg "Missing [done] in ${LOG_SLURM}"
  fi
  if grep -q 'Saving checkpoint to:' "${LOG_TRAIN}" 2>/dev/null || grep -q 'Saving checkpoint to:' "${LOG_SLURM}"; then
    pass "Training checkpoints were saved"
  else
    fail_msg "No 'Saving checkpoint to:' found in logs"
  fi
else
  warn "Slurm log not found: ${LOG_SLURM}"
fi

# 3) Derive steps/epoch from log if possible
STEPS_PER_EPOCH=""
if [[ -f "${LOG_SLURM}" ]]; then
  STEPS_PER_EPOCH=$(grep -o 'steps_per_epoch=[0-9]*' "${LOG_SLURM}" | head -1 | cut -d= -f2 || true)
fi
if [[ -z "${STEPS_PER_EPOCH}" ]]; then
  STEPS_PER_EPOCH=2862
  warn "Using default steps_per_epoch=${STEPS_PER_EPOCH}"
else
  pass "steps_per_epoch=${STEPS_PER_EPOCH}"
fi

# 4) FSDP checkpoints (one per extra epoch)
echo "--- FSDP checkpoints ---"
for ((i=1; i<=EXTRA_EPOCHS; i++)); do
  step=$(( i * STEPS_PER_EPOCH ))
  step_dir="${CKPT_ROOT}/global_step_${step}"
  if [[ -d "${step_dir}/model_world_size_1_rank_0.pt" || -f "${step_dir}/model_world_size_1_rank_0.pt" ]]; then
    pass "global_step_${step} exists"
  elif [[ -d "${step_dir}" ]]; then
    pass "global_step_${step} dir exists"
  else
    fail_msg "Missing ${step_dir}"
  fi
done

# 5) HF merges ep(1+1)..ep(1+EXTRA_EPOCHS)
echo "--- HF merged checkpoints ---"
for ((cum_ep=2; cum_ep<=1+EXTRA_EPOCHS; cum_ep++)); do
  hf_dir="${CKPT_ROOT}/hf_merge_ep${cum_ep}"
  if [[ -f "${hf_dir}/config.json" && -f "${hf_dir}/model.safetensors" ]]; then
    sz=$(du -sh "${hf_dir}/model.safetensors" | awk '{print $1}')
    pass "hf_merge_ep${cum_ep} OK (model.safetensors ${sz})"
  else
    fail_msg "Incomplete hf_merge_ep${cum_ep} (need config.json + model.safetensors)"
  fi
done

# 6) hf_merge symlink -> last epoch
LAST_EP=$(( 1 + EXTRA_EPOCHS ))
if [[ -L "${CKPT_ROOT}/hf_merge" ]]; then
  target=$(readlink -f "${CKPT_ROOT}/hf_merge")
  expected=$(readlink -f "${CKPT_ROOT}/hf_merge_ep${LAST_EP}")
  if [[ "${target}" == "${expected}" ]]; then
    pass "hf_merge -> hf_merge_ep${LAST_EP}"
  else
    fail_msg "hf_merge points to ${target}, expected ${expected}"
  fi
else
  fail_msg "hf_merge symlink missing under ${CKPT_ROOT}"
fi

# 7) latest_checkpointed_iteration.txt
tracker="${CKPT_ROOT}/latest_checkpointed_iteration.txt"
if [[ -f "${tracker}" ]]; then
  latest=$(tr -d '[:space:]' < "${tracker}")
  expected=$(( EXTRA_EPOCHS * STEPS_PER_EPOCH ))
  if [[ "${latest}" == "${expected}" ]]; then
    pass "latest_checkpointed_iteration=${latest}"
  else
    warn "latest_checkpointed_iteration=${latest}, expected ${expected}"
  fi
else
  fail_msg "Missing ${tracker}"
fi

# 8) Init model path (optional)
if [[ -n "${INIT_MODEL}" ]]; then
  if [[ -f "${INIT_MODEL}/config.json" ]]; then
    pass "init MODEL_PATH exists: ${INIT_MODEL}"
  else
    fail_msg "init MODEL_PATH invalid: ${INIT_MODEL}"
  fi
fi

# 9) Loss trend from training log
LOG_FOR_LOSS="${LOG_TRAIN}"
[[ ! -f "${LOG_FOR_LOSS}" && -f "${LOG_SLURM}" ]] && LOG_FOR_LOSS="${LOG_SLURM}"
if [[ -f "${LOG_FOR_LOSS}" ]]; then
  echo "--- train/loss at epoch boundaries ---"
  python3 - <<'PY' "${LOG_FOR_LOSS}" "${STEPS_PER_EPOCH}" "${EXTRA_EPOCHS}"
import re, sys
log_path, steps_per_epoch, extra_epochs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pat = re.compile(r"step:(\d+) - train/loss:([0-9.]+)")
losses = {}
with open(log_path, encoding="utf-8", errors="ignore") as f:
    for line in f:
        m = pat.search(line)
        if m:
            losses[int(m.group(1))] = float(m.group(2))
for ep in range(1, extra_epochs + 1):
    step = ep * steps_per_epoch
    if step in losses:
        print(f"  epoch {ep}/{extra_epochs} (step {step}): train/loss={losses[step]:.4f}")
    else:
        print(f"  epoch {ep}/{extra_epochs} (step {step}): train/loss=MISSING")
if "Final validation metrics" in open(log_path, encoding="utf-8", errors="ignore").read():
    print("  final val/loss logged")
PY
fi

# 10) Optional smoke load
if [[ "${SMOKE_LOAD}" -eq 1 ]]; then
  echo "--- smoke load hf_merge_ep${LAST_EP} ---"
  if [[ -n "${CONDA_EXE:-}" ]]; then
    eval "$("${CONDA_EXE}" shell.bash hook)"
  elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
  elif [[ -f "/scratch/mg61/jyan0311/conda/etc/profile.d/conda.sh" ]]; then
    source "/scratch/mg61/jyan0311/conda/etc/profile.d/conda.sh"
  fi
  conda activate "${CONDA_ENV:-verl_high}" 2>/dev/null || true
  python3 - <<PY
from transformers import AutoModelForCausalLM, AutoTokenizer
path = "${CKPT_ROOT}/hf_merge_ep${LAST_EP}"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="cpu")
ids = tok.apply_chat_template([{"role":"user","content":"2+2=?"}], add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=16, do_sample=False)
text = tok.decode(out[0], skip_special_tokens=True)
print("[PASS] smoke generate:", text[-80:])
PY
fi

# 11) Optional eval submit
if [[ -n "${EVAL_EP}" ]]; then
  EVAL_MODEL="${CKPT_ROOT}/hf_merge_ep${EVAL_EP}"
  echo "--- submit LightEval n=1 for ep${EVAL_EP} ---"
  echo "sbatch --export=ALL,MODEL_PATH=${EVAL_MODEL},EXPERIMENT_TAG=seqkd_1b_ep${EVAL_EP} \\"
  echo "  ${REPO_ROOT}/recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm"
fi

echo "=== summary ==="
if [[ "${fail}" -eq 0 ]]; then
  echo "ALL CHECKS PASSED"
  echo "Use for downstream:"
  echo "  ep2: ${CKPT_ROOT}/hf_merge_ep2"
  echo "  ep5: ${CKPT_ROOT}/hf_merge_ep5  (also ${CKPT_ROOT}/hf_merge)"
  exit 0
else
  echo "SOME CHECKS FAILED (see above)"
  exit 1
fi
