# Llama-3.2 helpers

Thin wrappers around the canonical chat scripts:

| File | Role |
|------|------|
| `common_env.sh` | `REPO_ROOT` / HF / conda path helpers |
| `secrets.env.example` | copy to `secrets.env` for `HF_TOKEN` |
| `submit_gad.sh` | sbatch GAD via `slurm/submit_gad_chat.slurm` |
| `run_eval_llama32_*.sh` / `submit_eval_base.slurm` | base-model AE/MT eval |

Prefer `recipe/TOLD/scripts/train/train_*.sh` for training and `scripts/eval/eval_chat.sh` for evaluating arbitrary checkpoints.
