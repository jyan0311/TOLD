# Chat / dialogue distillation

Canonical package: [`recipe/TOLD`](../recipe/TOLD). Scripts: `recipe/TOLD/scripts/`.

Loss: `told_sft_bt` in `recipe/TOLD/losses.py` (`L_SFT + L_BT`). GAD uses `igd_distill` in `gad_losses.py`.

> For **math / OpenR1** training and LightEval, see [REASONING.md](REASONING.md) (`recipe/TOLD/reasoning/`). Same `recipe.TOLD.main` entrypoint; different scripts and β defaults.

## Data

**Paper:** dialogue distillation uses **teacher-generated conversations**.

**Open-source helper:** the same trainers accept UltraFeedback-style parquet (chosen responses). Prepare with:

```bash
cd "$VERL_ROOT"
bash recipe/TOLD/scripts/train/prep_ultrafeedback.sh 0
# writes data/ultrafeedback_b1/*.parquet under REPO_ROOT
```

Any parquet matching the dataset schema (prompt + teacher target) can be pointed to via `TRAIN_DATA` / `VAL_DATA`.

## Train

```bash
# SeqKD (chosen-only SFT)
bash recipe/TOLD/scripts/train/train_seqkd.sh 0 Qwen/Qwen2.5-1.5B-Instruct

# TOLD
bash recipe/TOLD/scripts/train/train_told_chat.sh 0 Qwen/Qwen2.5-1.5B-Instruct

# GAD (on-policy)
bash recipe/TOLD/scripts/train/train_gad_chat.sh 0 Qwen/Qwen2.5-1.5B-Instruct
```

Slurm wrappers: `recipe/TOLD/slurm/`. Llama-3.2 helpers: `recipe/TOLD/llama32/`. Qwen3.5 helpers: `recipe/TOLD/qwen35/`.

> Some `llama32/` / `scripts/lib/` helpers still hard-code **paper-run checkpoint names** from our cluster experiments. For a clean start, use `scripts/train/train_*.sh` above and point `TRAIN_DATA` / `MODEL_PATH` at your own paths.

Typical chat TOLD knobs (see scripts): `BETA=5.0`, `DELTA_CLIP=3.0`, `DISABLE_REF_SYNC=true`.

## Evaluate (AE / MT)

```bash
export CONDA_ENV_PATH=/path/to/eval_env   # vLLM-capable
export MAX_MODEL_LEN=32768 RUN_ALPACA=1 RUN_MT=1 RUN_ARENA=0
bash recipe/TOLD/scripts/eval/eval_chat.sh /path/to/hf_or_ckpt my_tag
```

Summaries report **AE-LC**, **AE-WR**, **MT-1T**, **MT-2T** (optional Arena).

## Note on Chat DPO

Offline DPO for the **reasoning** suite lives in `recipe/TOLD/reasoning/train/run_offline_dpo.py`. This release focuses on SeqKD / GAD / TOLD for dialogue.
