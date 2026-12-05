# TOLD

Official code release for our **AACL-IJCNLP** paper on **T**oken-level **O**n-policy **L**earning for **D**istillation (TOLD).

TOLD distills a strong teacher into a student with a simple objective:

\[
L = L_{\mathrm{SFT}} + L_{\mathrm{BT}}
\]

- \(L_{\mathrm{SFT}}\): token NLL on the teacher response (SeqKD / supervised term)
- \(L_{\mathrm{BT}}\): token-level Bradley–Terry preference between the teacher token and a single **STN** negative token sampled from the student (with a frozen reference for the advantage)

This repository contains **verl recipes** for both settings used in the paper:

| Suite | Package | Data | Eval |
|-------|---------|------|------|
| **Chat / dialogue** | [`recipe/TOLD`](recipe/TOLD) | UltraFeedback | AlpacaEval (AE-LC / AE-WR), MT-Bench |
| **Reasoning** | [`recipe/TOLD_IGD`](recipe/TOLD_IGD) | OpenR1-Math | LightEval (AIME / MATH-500 / GPQA) |

Baselines shipped alongside TOLD: **SeqKD**, **GAD** (on-policy IGD-distill), and (reasoning) **offline DPO / SFT+DPO**.

## Repository layout

```text
recipe/TOLD/       # Chat training + AE/MT eval (python -m recipe.TOLD.main)
recipe/TOLD_IGD/   # Reasoning training + LightEval (python -m recipe.TOLD_IGD.main)
docs/INSTALL.md    # How to attach recipes to a verl install
docs/CHAT.md       # Chat quickstart
docs/REASONING.md  # Reasoning quickstart
```

This repo **does not** vendor the full [verl](https://github.com/volcengine/verl) stack. Install verl separately, then copy or symlink `recipe/*` into your `$VERL_ROOT/recipe/` (see [docs/INSTALL.md](docs/INSTALL.md)).

## Quick start

```bash
# 1) Install verl (editable) and set VERL_ROOT
# 2) Overlay recipes
cp -r recipe/TOLD recipe/TOLD_IGD "$VERL_ROOT/recipe/"
cd "$VERL_ROOT"

# Chat: prepare UltraFeedback parquet, then train TOLD
bash recipe/TOLD/scripts/train/prep_ultrafeedback.sh 0
bash recipe/TOLD/scripts/train/train_told_chat.sh 0 Qwen/Qwen2.5-1.5B-Instruct

# Reasoning: OpenR1 SeqKD warmup + TOLD (example Qwen3.5-0.8B Slurm)
sbatch recipe/TOLD_IGD/train/submit_told_qwen35_0.8b.slurm
```

More detail: [docs/CHAT.md](docs/CHAT.md), [docs/REASONING.md](docs/REASONING.md).

## Method sketch

1. Sample / take the teacher completion \(y^+\) on the student prompt.
2. At each teacher token position, sample one negative token \(\tilde{a}\) (STN; temperature 1.0, top-\(p\) 0.9 in our chat defaults).
3. Optimize \(L_{\mathrm{SFT}} + \lambda_{\mathrm{BT}} L_{\mathrm{BT}}\) with a frozen reference policy for the BT scores (optionally without periodic ref sync).

Hyper-parameters used in the paper tables are documented in the suite READMEs and launch scripts (`BETA`, `DELTA_CLIP`, `LAMBDA_BT`, …).

## Citation

If you use this code, please cite our AACL-IJCNLP paper (update title/authors in [`CITATION.cff`](CITATION.cff) to match the camera-ready):

```bibtex
@inproceedings{told-aacl,
  title     = {TOLD: Token-level On-policy Learning for Distillation},
  author    = {/* authors */},
  booktitle = {Proceedings of AACL-IJCNLP},
  year      = {2025}
}
```

## Acknowledgements

Built on [verl](https://github.com/volcengine/verl). Chat eval tooling can pull in FastChat / AlpacaEval / Arena-Hard under `third_party/evals` at runtime.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
