# Deprecated: `recipe/TOLD_IGD`

Reasoning (OpenR1) training and eval now live under the unified package:

- **Code / entrypoint:** `recipe/TOLD` (`python -m recipe.TOLD.main`)
- **Scripts / docs:** `recipe/TOLD/reasoning/{train,eval,docs,data}/`

Shared losses:

- TOLD / SeqKD+BT → `recipe/TOLD/losses.py`
- GAD → `recipe/TOLD/gad_losses.py`

See [docs/REASONING.md](../../docs/REASONING.md).
