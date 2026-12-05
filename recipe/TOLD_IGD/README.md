# `recipe/TOLD_IGD` — Reasoning distillation

verl recipe for OpenR1-Math style **TOLD**, **SeqKD**, **GAD**, and offline **DPO / SFT+DPO**, with LightEval helpers.

**Start here (public docs):**

- [../../docs/INSTALL.md](../../docs/INSTALL.md)
- [../../docs/REASONING.md](../../docs/REASONING.md)
- [../../README.md](../../README.md)

## Layout

```text
main.py, trainer.py, dataset.py, losses.py, losses_gad.py
config/trainer.yaml
train/   # launchers + Slurm
eval/    # LightEval n=1 protocol
docs/    # Qwen3.5 / Llama-3.2 suite notes
data/gen_dpo_pairs.py
```

Entry: `python -m recipe.TOLD_IGD.main`.

For **chat / UltraFeedback** AE–MT tables, use sibling package [`../TOLD`](../TOLD).
