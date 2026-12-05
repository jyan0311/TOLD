# Installation

TOLD ships as **verl recipes**. You need a working verl environment with FSDP training, Ray, and (for GAD / some evals) vLLM. Chat and reasoning TOLD both rely on **STN** (single-token negative) scoring inside the actor/ref path (`log_probs_neg` / reference negatives).

## 1. Install verl

```bash
git clone https://github.com/volcengine/verl.git
cd verl
# follow upstream docs for CUDA / torch / flash-attn; then:
pip install -e .
export VERL_ROOT="$(pwd)"
```

Use a Python environment that matches your cluster (we used Python 3.12 + CUDA builds compatible with A100).

## 2. Overlay this repository

```bash
git clone https://github.com/jyan0311/TOLD.git /path/to/TOLD
cp -r /path/to/TOLD/recipe/TOLD "$VERL_ROOT/recipe/"
# or: ln -s /path/to/TOLD/recipe/TOLD "$VERL_ROOT/recipe/TOLD"
```

After overlay, the entrypoint is:

- `python -m recipe.TOLD.main`  (chat and reasoning)

Optional: copy `recipe/TOLD_IGD` only if you need the deprecation shim for old import paths.

## 3. Slurm headers

Example `.slurm` files may still contain **cluster-specific** `#SBATCH` lines (partition / account / nodelist). Override or edit them for your site before `sbatch`.

## 4. Environment variables

Scripts prefer env overrides over hard-coded cluster paths:

| Variable | Meaning |
|----------|---------|
| `REPO_ROOT` | verl root that contains `recipe/` (defaults to auto-detect from script location when possible) |
| `HF_HOME` / `CACHE_ROOT` | Hugging Face cache |
| `CKPT_ROOT` | Checkpoint root |
| `OPENR1_DATA` | Local OpenR1 parquet directory |
| `CONDA_TRAIN_PATH` / `CONDA_EVAL_PATH` | Optional conda envs for train vs eval |
| `HF_TOKEN` | For gated Llama models (put in `secrets.env`, never commit) |

Copy examples:

```bash
cp recipe/TOLD/llama32/secrets.env.example recipe/TOLD/llama32/secrets.env
# edit HF_TOKEN=...
```

## 5. Optional eval stacks

- **Chat**: scripts under `recipe/TOLD/scripts/eval/` may clone FastChat / alpaca_eval / arena-hard into `third_party/evals`.
- **Reasoning**: LightEval via your eval conda env; see `recipe/TOLD/reasoning/eval/EVAL_LIGHTEVAL_N1.md`.

## 6. Sanity check

```bash
cd "$VERL_ROOT"
python -c "from recipe.TOLD.losses import get_loss_fn; from recipe.TOLD.gad_losses import gad_distill_loss; print('ok')"
python -m py_compile recipe/TOLD/losses.py recipe/TOLD/gad_losses.py recipe/TOLD/trainer.py
```
