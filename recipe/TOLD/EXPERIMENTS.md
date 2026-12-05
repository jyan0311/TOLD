# Experiments (Chat package)

Public quickstart: [../../docs/CHAT.md](../../docs/CHAT.md).

## Coverage

| Method | Train | Chat eval |
|--------|-------|-----------|
| SeqKD | `scripts/train/train_seqkd.sh` | `scripts/eval/eval_chat.sh` |
| TOLD | `scripts/train/train_told_chat.sh` | same |
| GAD | `scripts/train/train_gad_chat.sh` | same |
| Base | — | eval only |

Losses: `losses.py` (`told_sft_bt`), `gad_losses.py` (`igd_distill`).

Reasoning / OpenR1 table reproduction: use [`../TOLD_IGD`](../TOLD_IGD) and [../../docs/REASONING.md](../../docs/REASONING.md).

## Minimal commands

```bash
export REPO_ROOT=/path/to/verl
cd "$REPO_ROOT"
bash recipe/TOLD/scripts/train/prep_ultrafeedback.sh 0
bash recipe/TOLD/scripts/train/train_told_chat.sh 0 Qwen/Qwen2.5-1.5B-Instruct

export MAX_MODEL_LEN=32768 RUN_ALPACA=1 RUN_MT=1 RUN_ARENA=0
bash recipe/TOLD/scripts/eval/eval_chat.sh /path/to/checkpoint my_run
```

Set `REPO_ROOT`, `HF_HOME`, `CKPT_ROOT`, and (for Llama) `HF_TOKEN` via env or `llama32/secrets.env` (never commit secrets).
