# Reasoning distillation (OpenR1)

Canonical package: [`recipe/TOLD`](../recipe/TOLD) — scripts under [`recipe/TOLD/reasoning/`](../recipe/TOLD/reasoning).

| Method | Entry |
|--------|--------|
| SeqKD | `reasoning/train/run_seqkd.sh` / `submit_seqkd.slurm` |
| TOLD | `reasoning/train/run_sft_then_igd.sh` / `submit_told_qwen35_*.slurm` |
| GAD | `reasoning/train/run_gad.sh` / `submit_gad.slurm` |
| DPO / SFT+DPO | `reasoning/train/run_offline_dpo.py` + `reasoning/data/gen_dpo_pairs.py` |

Eval: LightEval pass@1 — see `recipe/TOLD/reasoning/eval/EVAL_LIGHTEVAL_N1.md` (AIME'24/25, MATH-500, GPQA-Diamond).

Config knobs (Hydra `algorithm`):

| Knob | TOLD (reasoning) | GAD |
|------|------------------|-----|
| `training_mode` | `stn` | `rollout` |
| `loss_mode` / `loss_type` | `told` / `told_sft_bt` | `gad` / `igd_distill` |
| `spin_beta` | often `0.1` | often `5` |

## Data

OpenR1-Math style parquet (e.g. Hugging Face `wh-zhu/train_openr1_8k`). Set:

```bash
export REPO_ROOT=/path/to/verl   # with recipe/TOLD overlaid
export HF_HOME=/path/to/hf_cache
export OPENR1_DATA=/path/to/openr1/parquet_or_data_dir
export CACHE_ROOT=$HF_HOME
```

Training scripts can normalize / convert messages into a local cache under `$REPO_ROOT` artifacts.

## Train (examples)

```bash
cd "$VERL_ROOT"

# SeqKD
bash recipe/TOLD/reasoning/train/run_seqkd.sh 0 "$OPENR1_DATA" Qwen/Qwen2.5-3B

# TOLD (SFT warmup + STN BT stage); Slurm examples for Qwen3.5:
sbatch recipe/TOLD/reasoning/train/submit_told_qwen35_0.8b.slurm
sbatch recipe/TOLD/reasoning/train/submit_told_qwen35_4b.slurm

# GAD
sbatch recipe/TOLD/reasoning/train/submit_gad.slurm
```

Paper-oriented walkthroughs (sanitized):

- [`recipe/TOLD/reasoning/docs/QWEN35_OPENR1_SUITE.md`](../recipe/TOLD/reasoning/docs/QWEN35_OPENR1_SUITE.md)
- [`recipe/TOLD/reasoning/docs/LLAMA32_OPENR1_REASONING.md`](../recipe/TOLD/reasoning/docs/LLAMA32_OPENR1_REASONING.md)

## Evaluate

```bash
# after merging FSDP → HF (verl.model_merger)
sbatch recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm /path/to/hf_merge
# or table helper:
sbatch recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm
```

Default protocol for our tables is **n=1** LightEval pass@1 (see `eval/EVAL_LIGHTEVAL_N1.md`). Do not mix with older avg@k HPD protocols when filling paper cells.
