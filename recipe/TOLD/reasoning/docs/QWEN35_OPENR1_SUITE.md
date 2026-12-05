# Qwen3.5 OpenR1 对比实验完整命令

复现论文表格中的 **7 行方法**（Base / DPO / SFT+DPO / SeqKD / GAD / TOLD），在 **Qwen3.5-0.8B** 与 **Qwen3.5-4B** 上运行。

评测基准（与表格一致）：**AIME'24, AIME'25, MATH (math500), GPQA**

---

## 覆盖性检查

| 表格行 | 含义 | TOLD 支持 | 脚本 |
|--------|------|---------------|------|
| **Base** | 原始基座评测 | ✅ | `eval/submit_hpd_lighteval_single.slurm` |
| **DPO (w/o SFT)** | 从 SeqKD ckpt 出发，纯 DPO | ✅ | `train/submit_offline_dpo.slurm` + `SFT_WEIGHT=0` |
| **SFT+DPO** | 从 SeqKD ckpt 出发，联合 SFT+DPO | ✅ | `train/submit_offline_dpo.slurm` + `SFT_WEIGHT=1` |
| **SeqKD** | 1 epoch teacher SFT | ✅ | `train/run_seqkd.sh` |
| **GAD** | 在线 on-policy IGD-distill | ✅ | `train/submit_gad.slurm` |
| **TOLD (Ours)** | 1 epoch SFT + SeqKD+BT (β=0.1) | ✅ | `train/submit_told_qwen35_*.slurm` |

> **说明**：DPO / SFT+DPO 与旧 Qwen 实验一致——**不是从 raw base 直接训**，而是先从 SeqKD checkpoint 初始化，再用离线 DPO 数据对。

---

## 0. 公共环境变量

在 login node 执行一次：

```bash
export REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
cd "$REPO_ROOT"

export CACHE_ROOT=${HF_HOME:-$REPO_ROOT/.cache/huggingface}
export HF_HOME=$CACHE_ROOT
export TRAIN_FILE=$CACHE_ROOT/hub/datasets--wh-zhu--train_openr1_8k/snapshots/522422c036c0b2072043ad9022634320e8a044f8/data

# 评测基准（与表格列名对应）
export BENCHMARKS="aime24 aime25 math500 gpqa"
export MAX_MODEL_LEN=32768
export MAX_RESPONSE_LEN=8192
```

---

## 1. Qwen3.5-0.8B

### 公共变量

```bash
export MODEL_TAG=qwen35_0.8b
export MODEL_PATH_BASE="Qwen/Qwen3.5-0.8B"   # 或本地 cache 路径
export SUITE_ROOT=$REPO_ROOT/experiments/qwen35_openr1_suite
export MODEL_ROOT=$SUITE_ROOT/$MODEL_TAG
mkdir -p $MODEL_ROOT/{checkpoints,data,evals,logs}
```

### 1.1 Base（仅评测）

```bash
RUN_NAME=base_${MODEL_TAG}_openr1 \
OUT_DIR=$MODEL_ROOT/evals \
BENCHMARKS="$BENCHMARKS" \
MAX_MODEL_LEN=$MAX_MODEL_LEN \
MAX_RESPONSE_LEN=$MAX_RESPONSE_LEN \
sbatch $REPO_ROOT/recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm \
  "$MODEL_PATH_BASE"
```

### 1.2 SeqKD（1 epoch teacher SFT）

```bash
ARTIFACT_ROOT=$MODEL_ROOT \
WANDB_PROJECT=TOLD \
EXPERIMENT_NAME=seqkd_${MODEL_TAG}_openr1 \
MODEL_PATH=$MODEL_PATH_BASE \
TRAIN_FILE=$TRAIN_FILE \
SFT_EPOCHS=1 \
sbatch --time=24:00:00 $REPO_ROOT/recipe/TOLD/reasoning/train/submit_seqkd.slurm
```

完成后设置 SeqKD HF 路径（供 DPO 使用）：

```bash
export MODEL_PATH_SEQKD=$MODEL_ROOT/checkpoints/TOLD/seqkd_${MODEL_TAG}_openr1/hf_merge
# 若路径不同，以实际 merge 输出为准
```

评测 SeqKD：

```bash
RUN_NAME=seqkd_${MODEL_TAG}_openr1 \
OUT_DIR=$MODEL_ROOT/evals \
BENCHMARKS="$BENCHMARKS" \
sbatch $REPO_ROOT/recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm \
  "$MODEL_PATH_SEQKD"
```

### 1.3 生成 DPO pairs（8 卡并行）

```bash
for i in 0 1 2 3 4 5 6 7; do
  MODEL_PATH=$MODEL_PATH_SEQKD \
  DATA_PATH=$TRAIN_FILE \
  OUTPUT_DIR=$MODEL_ROOT/data/dpo_pairs \
  SHARD_IDX=$i NUM_SHARDS=8 \
  sbatch $REPO_ROOT/recipe/TOLD/reasoning/train/submit_gen_dpo_pairs.slurm
done

# 全部 shard 完成后合并
cat $MODEL_ROOT/data/dpo_pairs/shard_*_of_8.jsonl > \
  $MODEL_ROOT/data/dpo_pairs/merged_all.jsonl
```

### 1.4 DPO (w/o SFT)

```bash
MODEL_PATH=$MODEL_PATH_SEQKD \
REF_MODEL_PATH=$MODEL_PATH_SEQKD \
DATA_PATH=$MODEL_ROOT/data/dpo_pairs/merged_all.jsonl \
OUTPUT_DIR=$MODEL_ROOT/checkpoints/dpo_wo_sft \
SFT_WEIGHT=0.0 \
DPO_WEIGHT=1.0 \
BETA=0.1 \
sbatch --time=24:00:00 $REPO_ROOT/recipe/TOLD/reasoning/train/submit_offline_dpo.slurm
```

评测：

```bash
RUN_NAME=dpo_wo_sft_${MODEL_TAG}_openr1 \
OUT_DIR=$MODEL_ROOT/evals \
BENCHMARKS="$BENCHMARKS" \
sbatch $REPO_ROOT/recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm \
  $MODEL_ROOT/checkpoints/dpo_wo_sft/final
```

### 1.5 SFT+DPO

```bash
MODEL_PATH=$MODEL_PATH_SEQKD \
REF_MODEL_PATH=$MODEL_PATH_SEQKD \
DATA_PATH=$MODEL_ROOT/data/dpo_pairs/merged_all.jsonl \
OUTPUT_DIR=$MODEL_ROOT/checkpoints/sft_dpo \
SFT_WEIGHT=1.0 \
DPO_WEIGHT=1.0 \
BETA=0.1 \
sbatch --time=24:00:00 $REPO_ROOT/recipe/TOLD/reasoning/train/submit_offline_dpo.slurm
```

评测：

```bash
RUN_NAME=sft_dpo_${MODEL_TAG}_openr1 \
OUT_DIR=$MODEL_ROOT/evals \
BENCHMARKS="$BENCHMARKS" \
sbatch $REPO_ROOT/recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm \
  $MODEL_ROOT/checkpoints/sft_dpo/final
```

### 1.6 GAD

```bash
ARTIFACT_ROOT=$MODEL_ROOT \
WANDB_PROJECT=TOLD \
EXPERIMENT_NAME=gad_${MODEL_TAG}_openr1 \
MODEL_PATH=$MODEL_PATH_BASE \
TRAIN_FILE=$TRAIN_FILE \
VAL_FILE=$TRAIN_FILE \
SFT_WARMUP_EPOCHS=1 \
BETA=5 \
sbatch --time=48:00:00 $REPO_ROOT/recipe/TOLD/reasoning/train/submit_gad.slurm
```

评测最新 checkpoint：

```bash
LATEST_GAD=$(ls -d $MODEL_ROOT/checkpoints/TOLD/gad_${MODEL_TAG}_openr1/global_step_* | sort -V | tail -n1)
RUN_NAME=gad_${MODEL_TAG}_openr1 \
OUT_DIR=$MODEL_ROOT/evals \
BENCHMARKS="$BENCHMARKS" \
sbatch $REPO_ROOT/recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm \
  "$LATEST_GAD/actor"
```

### 1.7 TOLD (Ours)

Loss: \(\mathcal{L} = L_{\text{SFT}} + L_{\text{BT}}\), \(\beta=0.1\)

```bash
export MODEL_PATH=$MODEL_PATH_BASE
export EXPERIMENT_NAME=told_${MODEL_TAG}_openr1
export BETA=0.1
export LAMBDA_SFT=1.0
export LAMBDA_BT=1.0
export SFT_EPOCHS=1
export IGD_TOTAL_EPOCHS=5
sbatch --time=48:00:00 $REPO_ROOT/recipe/TOLD/reasoning/train/submit_told_qwen35_0.8b.slurm
```

评测：

```bash
LATEST_TOLD=$(ls -d $MODEL_ROOT/checkpoints/TOLD/told_${MODEL_TAG}_openr1/global_step_* | sort -V | tail -n1)
RUN_NAME=told_${MODEL_TAG}_openr1 \
OUT_DIR=$MODEL_ROOT/evals \
BENCHMARKS="$BENCHMARKS" \
sbatch $REPO_ROOT/recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm \
  "$LATEST_TOLD/actor"
```

---

## 2. Qwen3.5-4B

将 `MODEL_TAG` 与模型路径替换为 4B 即可，其余流程相同。

### 公共变量

```bash
export MODEL_TAG=qwen35_4b
export MODEL_PATH_BASE="Qwen/Qwen3.5-4B"
export SUITE_ROOT=$REPO_ROOT/experiments/qwen35_openr1_suite
export MODEL_ROOT=$SUITE_ROOT/$MODEL_TAG
mkdir -p $MODEL_ROOT/{checkpoints,data,evals,logs}
```

### 2.1 Base

```bash
RUN_NAME=base_${MODEL_TAG}_openr1 \
OUT_DIR=$MODEL_ROOT/evals \
BENCHMARKS="$BENCHMARKS" \
sbatch $REPO_ROOT/recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm \
  "$MODEL_PATH_BASE"
```

### 2.2 SeqKD

```bash
ARTIFACT_ROOT=$MODEL_ROOT \
EXPERIMENT_NAME=seqkd_${MODEL_TAG}_openr1 \
MODEL_PATH=$MODEL_PATH_BASE \
SFT_EPOCHS=1 \
sbatch --time=24:00:00 $REPO_ROOT/recipe/TOLD/reasoning/train/submit_seqkd.slurm
```

### 2.3 – 2.5 DPO pairs / DPO / SFT+DPO

与 0.8B 相同，替换 `MODEL_TAG` 和 `MODEL_PATH_SEQKD`：

```bash
export MODEL_PATH_SEQKD=$MODEL_ROOT/checkpoints/TOLD/seqkd_${MODEL_TAG}_openr1/hf_merge
# 然后执行 1.3 – 1.5 中的命令
```

### 2.6 GAD

```bash
ARTIFACT_ROOT=$MODEL_ROOT \
EXPERIMENT_NAME=gad_${MODEL_TAG}_openr1 \
MODEL_PATH=$MODEL_PATH_BASE \
SFT_WARMUP_EPOCHS=1 \
BETA=5 \
sbatch --time=48:00:00 $REPO_ROOT/recipe/TOLD/reasoning/train/submit_gad.slurm
```

### 2.7 TOLD

```bash
export MODEL_PATH=$MODEL_PATH_BASE
export EXPERIMENT_NAME=told_${MODEL_TAG}_openr1
export IGD_TOTAL_EPOCHS=3    # 4B 可用 3 epoch（与 Qwen2.5-3B 对齐）
sbatch --time=48:00:00 $REPO_ROOT/recipe/TOLD/reasoning/train/submit_told_qwen35_4b.slurm
```

---

## 3. 方法 ↔ 代码映射

| 方法 | Loss / 训练方式 | `loss_mode` | `training_mode` |
|------|----------------|-------------|-----------------|
| SeqKD | teacher NLL (verl SFT) | — | — |
| DPO | offline sigmoid DPO | — | — |
| SFT+DPO | offline SFT + DPO | — | — |
| GAD | α-divergence IGD-distill | `gad` | `rollout` |
| TOLD | \(L_{\text{SFT}} + L_{\text{BT}}\) token-level | `told` | `stn` |

核心代码：

- `recipe/TOLD/losses.py` — TOLD (SeqKD+BT)
- `recipe/TOLD/gad_losses.py` — GAD
- `recipe/TOLD/reasoning/train/run_offline_dpo.py` — 离线 DPO / SFT+DPO
- `recipe/TOLD/reasoning/data/gen_dpo_pairs.py` — DPO 负样本生成

---

## 4. 推荐执行顺序（每个模型）

```
Base 评测
  → SeqKD 训练 + 评测
  → 生成 DPO pairs（依赖 SeqKD ckpt）
  → DPO(w/o SFT) + SFT+DPO（可并行）
  → GAD（独立，从 base 出发）
  → TOLD（独立，从 base 出发）
```

GAD 与 TOLD 互不依赖，可与 DPO 流水线并行提交（注意 GPU 配额）。

---

## 5. 注意事项

1. **Wall time**：TOLD / GAD 全量 OpenR1 (~45k) 建议 `--time=48:00:00`。
2. **Qwen3.5 chat template**：`run_seqkd.sh` 默认 `AUTO_PATCH_CHAT_TEMPLATE=1`，无 template 的 base 模型会自动 patch。
3. **DPO 显存**：离线 DPO 默认 1 GPU；4B 若 OOM，设 `GRAD_ACCUM=32` 或启用 `--gradient_checkpointing`。
4. **评测环境**：`submit_hpd_lighteval_single.slurm` 使用 `verl_eval` conda 环境跑 LightEval；训练用 `verl_high`。
5. **旧 SPIN_VERL**：本套件完全独立，不 import `recipe/SPIN_VERL`。

---

## 6. 快速自检（不跑全量）

```bash
# 检查模块可导入
python3 -c "from recipe.TOLD.losses import get_loss_fn; from recipe.TOLD.gad_losses import gad_distill_loss; print('ok')"

# 1-step dry run 需 GPU，此处仅验证脚本语法
bash -n recipe/TOLD/reasoning/train/run_sft_then_igd.sh
bash -n recipe/TOLD/reasoning/train/run_gad.sh
bash -n recipe/TOLD/reasoning/train/run_seqkd.sh
```
