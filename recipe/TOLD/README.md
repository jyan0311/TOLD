# `recipe/TOLD` — unified chat + reasoning

verl recipe for **TOLD** (`L_SFT + L_BT`), **GAD**, and **SeqKD**. One entrypoint for both dialogue and OpenR1 reasoning.

**Start here (public docs):**

- [../../docs/INSTALL.md](../../docs/INSTALL.md)
- [../../docs/CHAT.md](../../docs/CHAT.md)
- [../../docs/REASONING.md](../../docs/REASONING.md)
- [../../README.md](../../README.md)

## Layout

```text
main.py, trainer.py, dataset.py, losses.py, gad_losses.py, utils.py
config/trainer.yaml
scripts/train/      # chat: SeqKD / TOLD / GAD (+ UltraFeedback prep)
scripts/eval/       # AE / MT / Arena
llama32/ qwen35/    # optional env helpers + thin submit wrappers
slurm/
reasoning/
  train/ eval/ data/ docs/   # OpenR1 + LightEval + offline DPO
```

Entry: `python -m recipe.TOLD.main` (from a verl root with this package under `recipe/`).

### Config keys (chat and reasoning)

| Purpose | Preferred | Legacy alias |
|---------|-----------|--------------|
| STN vs rollout | `algorithm.training_mode=stn\|rollout` | inferred from loss name |
| Loss | `algorithm.loss_mode=told\|seqkd\|gad` | `algorithm.loss_type=told_sft_bt\|igd_distill` |
| BT temperature | `algorithm.spin_beta` | `dpo_beta` |

Chat scripts typically use `loss_type=told_sft_bt` and `spin_beta=5.0`. Reasoning TOLD scripts set `training_mode=stn`, `loss_mode=told`, `spin_beta=0.1`.
