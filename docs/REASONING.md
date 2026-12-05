# Reasoning distillation (OpenR1)

Canonical package: [`recipe/TOLD_IGD`](../recipe/TOLD_IGD).

| Method | Entry |
|--------|--------|
| SeqKD | `train/run_seqkd.sh` / `train/submit_seqkd.slurm` |
| TOLD | `train/run_sft_then_igd.sh` / `train/submit_told_qwen35_*.slurm` |
| GAD | `train/run_gad.sh` / `train/submit_gad.slurm` |
| DPO / SFT+DPO | `train/run_offline_dpo.py` + `data/gen_dpo_pairs.py` |

Eval: LightEval pass@1 — see `recipe/TOLD_IGD/eval/EVAL_LIGHTEVAL_N1.md` (AIME'24/25, MATH-500, GPQA-Diamond).

## Data

OpenR1-Math style parquet (e.g. Hugging Face `wh-zhu/train_openr1_8k`). Set:

```bash
export REPO_ROOT=/path/to/verl   # with recipe/TOLD_IGD overlaid
export HF_HOME=/path/to/hf_cache
export OPENR1_DATA=/path/to/openr1/parquet_or_data_dir
export CACHE_ROOT=$HF_HOME
```

Training scripts can normalize / convert messages into a local cache under `$REPO_ROOT` artifacts.

## Train (examples)

```bash
cd "$VERL_ROOT"

# SeqKD
bash recipe/TOLD_IGD/train/run_seqkd.sh 0 "$OPENR1_DATA" Qwen/Qwen2.5-3B

# TOLD (SFT warmup + STN BT stage); Slurm examples for Qwen3.5:
sbatch recipe/TOLD_IGD/train/submit_told_qwen35_0.8b.slurm
sbatch recipe/TOLD_IGD/train/submit_told_qwen35_4b.slurm

# GAD
sbatch recipe/TOLD_IGD/train/submit_gad.slurm
```

Paper-oriented walkthroughs (sanitized):

- [`recipe/TOLD_IGD/docs/QWEN35_OPENR1_SUITE.md`](../recipe/TOLD_IGD/docs/QWEN35_OPENR1_SUITE.md)
- [`recipe/TOLD_IGD/docs/LLAMA32_OPENR1_REASONING.md`](../recipe/TOLD_IGD/docs/LLAMA32_OPENR1_REASONING.md)

## Evaluate

```bash
# after merging FSDP → HF (verl.model_merger)
sbatch recipe/TOLD_IGD/eval/submit_hpd_lighteval_single.slurm /path/to/hf_merge
# or table helper:
sbatch recipe/TOLD_IGD/eval/submit_lighteval_table_n1.slurm
```

Default protocol for our tables is **n=1** LightEval pass@1 (see `eval/EVAL_LIGHTEVAL_N1.md`). Do not mix with older avg@k HPD protocols when filling paper cells.
