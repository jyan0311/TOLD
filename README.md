# TOLD

Official code for **Token-Level On-Policy Contrastive Learning for Black-box Distillation Without Full Rollouts** (AACL-IJCNLP 2026 / Volume 1: Long Papers).

**TOLD** distills a strong (possibly black-box) teacher into a student with:

```text
L = L_SFT + L_BT
```

- `L_SFT`: token NLL on the teacher response (SeqKD / supervised term)
- `L_BT`: token-level Bradley–Terry term between the teacher token and one **STN** negative token (no full student rollouts required for the contrastive signal)

This repository provides **verl recipes** (not a fork of verl). You must install [verl](https://github.com/volcengine/verl) separately and overlay `recipe/` into your `$VERL_ROOT` — see [docs/INSTALL.md](docs/INSTALL.md).

| Suite | Location | Paper data | Open-source data helper | Eval |
|-------|----------|------------|-------------------------|------|
| **Chat / dialogue** | [`recipe/TOLD/scripts/`](recipe/TOLD/scripts) | Teacher-generated dialogues (paper) | UltraFeedback prep scripts supported | AlpacaEval (AE-LC / AE-WR), MT-Bench |
| **Reasoning** | [`recipe/TOLD/reasoning/`](recipe/TOLD/reasoning) | OpenR1-Math | same | LightEval (AIME / MATH-500 / GPQA) |

Shared core (one package): `python -m recipe.TOLD.main` with `losses.py` (`L_SFT + L_BT`) and `gad_losses.py` (GAD).

Baselines included: **SeqKD**, **GAD** (on-policy IGD-distill), and (reasoning) **offline DPO / SFT+DPO**.

**Chat data note.** In the paper, dialogue distillation uses **teacher-generated conversations**. The open-source chat package also ships UltraFeedback preparation (`prep_ultrafeedback.sh`) so others can run the same training/eval pipeline without regenerating teacher dialogues. Either parquet format that matches the dataset schema works.

## Dependency: verl

```text
TOLD (this repo)                 verl (install separately)
├── recipe/TOLD/           ──►   $VERL_ROOT/recipe/TOLD/
│   ├── losses / trainer         shared chat + reasoning entrypoint
│   ├── scripts/                 chat train / eval
│   └── reasoning/               OpenR1 train / eval / docs
└── docs/
```

```bash
# after installing verl (editable) and setting VERL_ROOT:
cp -r recipe/TOLD "$VERL_ROOT/recipe/"
# or symlink. Then run all training/eval commands from $VERL_ROOT.
```

(`recipe/TOLD_IGD` is a thin deprecation shim only; do not rely on it for new work.)

## Project layout

```text
TOLD/
├── README.md
├── LICENSE                   # Apache-2.0
├── CITATION.cff
├── docs/
│   ├── INSTALL.md
│   ├── CHAT.md
│   └── REASONING.md
└── recipe/
    └── TOLD/                 # python -m recipe.TOLD.main
        ├── main.py
        ├── trainer.py
        ├── dataset.py
        ├── losses.py         # L_SFT + L_BT (told / seqkd aliases)
        ├── gad_losses.py     # GAD / igd_distill
        ├── config/trainer.yaml
        ├── scripts/train/    # chat: SeqKD / TOLD / GAD (+ UltraFeedback prep)
        ├── scripts/eval/     # AE / MT / Arena
        ├── llama32/ qwen35/  # optional env / thin submit helpers
        ├── slurm/
        └── reasoning/
            ├── train/        # OpenR1: SeqKD / TOLD / GAD / offline DPO + Slurm
            ├── eval/         # LightEval n=1
            ├── data/         # gen_dpo_pairs.py
            └── docs/         # Qwen3.5 / Llama-3.2 suite notes
```

## Quick start

```bash
# 1) Install verl (editable) → export VERL_ROOT=...
# 2) Overlay recipe/TOLD into $VERL_ROOT/recipe/
# 3) Chat:
bash recipe/TOLD/scripts/train/train_told_chat.sh 0 Qwen/Qwen2.5-1.5B-Instruct
# 4) Reasoning:
sbatch recipe/TOLD/reasoning/train/submit_told_qwen35_0.8b.slurm
```

Details: [docs/INSTALL.md](docs/INSTALL.md), [docs/CHAT.md](docs/CHAT.md), [docs/REASONING.md](docs/REASONING.md).

## Citation

```bibtex
@inproceedings{yang2026token,
  title={Token-Level On-Policy Contrastive Learning for Black-box Distillation Without Full Rollouts},
  author={Yang, Jian and Lim, Chern Hong and Vu, Thuy-Trang},
  booktitle={Proceedings of the 15th International Joint Conference on Natural Language Processing and the 5th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={705--718},
  year={2026}
}
```

Paper: [ACL Anthology](https://aclanthology.org/2026.aacl-long.34/) · see also [CITATION.cff](CITATION.cff).
