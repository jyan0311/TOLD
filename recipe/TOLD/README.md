# `recipe/TOLD` — Chat distillation

verl recipe for **TOLD** (\(L_{\mathrm{SFT}}+L_{\mathrm{BT}}\)), **GAD**, and **SeqKD** on UltraFeedback-style chat data, plus AE / MT eval scripts.

**Start here (public docs):**

- [../../docs/INSTALL.md](../../docs/INSTALL.md)
- [../../docs/CHAT.md](../../docs/CHAT.md)
- [../../README.md](../../README.md)

## Layout

```text
main.py, trainer.py, dataset.py, losses.py, gad_losses.py, utils.py
config/trainer.yaml
scripts/train/   # SeqKD / TOLD / GAD (+ legacy OpenR1 helpers)
scripts/eval/    # AE / MT / Arena
llama32/ qwen35/ slurm/
```

Entry: `python -m recipe.TOLD.main` (from a verl root with this package under `recipe/`).

For **reasoning / OpenR1** tables, use sibling package [`../TOLD_IGD`](../TOLD_IGD).
