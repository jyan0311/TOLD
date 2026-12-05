# TOLD

Official code for **Token-Level On-Policy Contrastive Learning for Black-box Distillation Without Full Rollouts** (IJCNLP–AACL 2025 / Volume 1: Long Papers).

**TOLD** distills a strong (possibly black-box) teacher into a student with:

```text
L = L_SFT + L_BT
```

- `L_SFT`: token NLL on the teacher response (SeqKD / supervised term)
- `L_BT`: token-level Bradley–Terry term between the teacher token and one **STN** negative token (no full student rollouts required for the contrastive signal)

This repository provides **verl recipes** (not a fork of verl). You must install [verl](https://github.com/volcengine/verl) separately and overlay `recipe/` into your `$VERL_ROOT` — see [docs/INSTALL.md](docs/INSTALL.md).

| Suite | Package | Paper data | Open-source data helper | Eval |
|-------|---------|------------|-------------------------|------|
| **Chat / dialogue** | [`recipe/TOLD`](recipe/TOLD) | Teacher-generated dialogues (paper) | UltraFeedback prep scripts supported | AlpacaEval (AE-LC / AE-WR), MT-Bench |
| **Reasoning** | [`recipe/TOLD_IGD`](recipe/TOLD_IGD) | OpenR1-Math | same | LightEval (AIME / MATH-500 / GPQA) |

Baselines included: **SeqKD**, **GAD** (on-policy IGD-distill), and (reasoning) **offline DPO / SFT+DPO**.

**Chat data note.** In the paper, dialogue distillation uses **teacher-generated conversations**. The open-source chat package also ships UltraFeedback preparation (`prep_ultrafeedback.sh`) so others can run the same training/eval pipeline without regenerating teacher dialogues. Either parquet format that matches the dataset schema works.

## Dependency: verl

```text
TOLD (this repo)          verl (install separately)
├── recipe/TOLD/    ──►   $VERL_ROOT/recipe/TOLD/
├── recipe/TOLD_IGD/──►   $VERL_ROOT/recipe/TOLD_IGD/
└── docs/                 + verl core (FSDP, Ray, STN, sft_trainer, ...)
```

```bash
# after installing verl (editable) and setting VERL_ROOT:
cp -r recipe/TOLD recipe/TOLD_IGD "$VERL_ROOT/recipe/"
# or symlink. Then run all training/eval commands from $VERL_ROOT.
```

## Project layout

```text
TOLD/
├── README.md                 # this file
├── LICENSE                   # Apache-2.0
├── CITATION.cff
├── docs/
│   ├── INSTALL.md            # attach recipes to a verl install
│   ├── CHAT.md               # dialogue quickstart
│   └── REASONING.md          # OpenR1 / LightEval quickstart
└── recipe/                   # copy or symlink into $VERL_ROOT/recipe/
    ├── TOLD/                 # Chat: python -m recipe.TOLD.main
    │   ├── main.py
    │   ├── trainer.py
    │   ├── dataset.py
    │   ├── losses.py         # L_SFT + L_BT (told_sft_bt)
    │   ├── gad_losses.py     # GAD baseline
    │   ├── config/
    │   ├── scripts/train/    # SeqKD / TOLD / GAD (+ UltraFeedback prep)
    │   ├── scripts/eval/     # AE / MT / Arena
    │   ├── llama32/
    │   ├── qwen35/
    │   └── slurm/
    └── TOLD_IGD/             # Reasoning: python -m recipe.TOLD_IGD.main
        ├── main.py
        ├── trainer.py
        ├── dataset.py
        ├── losses.py
        ├── losses_gad.py
        ├── config/
        ├── data/gen_dpo_pairs.py
        ├── train/            # SeqKD / TOLD / GAD / offline DPO + Slurm
        ├── eval/             # LightEval n=1 protocol
        └── docs/             # Qwen3.5 / Llama-3.2 suite notes
```

## Quick start

```bash
# 1) Install verl (editable) → export VERL_ROOT=...
# 2) Overlay recipes (see Dependency above)
cd "$VERL_ROOT"

# Chat (open-source path: UltraFeedback). Paper used teacher-generated dialogues.
bash recipe/TOLD/scripts/train/prep_ultrafeedback.sh 0
bash recipe/TOLD/scripts/train/train_told_chat.sh 0 Qwen/Qwen2.5-1.5B-Instruct

# Reasoning (OpenR1) — example Slurm for Qwen3.5-0.8B
sbatch recipe/TOLD_IGD/train/submit_told_qwen35_0.8b.slurm
```

More detail: [docs/CHAT.md](docs/CHAT.md), [docs/REASONING.md](docs/REASONING.md).

## Method sketch

1. Take the teacher completion `y+` on the student prompt (paper chat: teacher-generated dialogues; open-source helper: UltraFeedback chosen responses).
2. At each teacher token, sample one negative token with **STN** (no full student rollout for the BT contrast).
3. Optimize `L_SFT + λ_BT · L_BT` with a frozen reference for BT scores.

Hyper-parameters (`BETA`, `DELTA_CLIP`, `LAMBDA_BT`, …) are set in the launch scripts for each suite.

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

## Acknowledgements

Built on [verl](https://github.com/volcengine/verl). Chat eval may clone FastChat / AlpacaEval / Arena-Hard under `third_party/evals` at runtime.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
