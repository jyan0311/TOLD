# Llama-3.2 OpenR1 Reasoning 实验执行手册

对应 `补充实验.md` **§2.2**（AIME'24 / AIME'25 / MATH-500 / GPQA-Diamond，pass@1）。

> **与 Chat 管线完全独立**：Chat 用 UltraFeedback；Reasoning 用 OpenR1 + LightEval。

## 1. 代码支持情况（`recipe/TOLD/reasoning`）

**Reasoning 默认评测：LightEval pass@1（n=1）**  
→ `recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm`  
→ 说明：[`eval/EVAL_LIGHTEVAL_N1.md`](../eval/EVAL_LIGHTEVAL_N1.md)（参考 job `58127018`）

| 表格行 | 支持 | 脚本 | 备注 |
|--------|:----:|------|------|
| **评测（默认）** | ✅ | `eval/submit_lighteval_table_n1.slurm` | AIME/MATH/GPQA，n=1 |
| Base | ✅ | 同上 + `*_chatml` 权重 | 无 chat template 会 FAIL |
| SeqKD | ✅ | `train/submit_seqkd.slurm` | = 1ep OpenR1 SFT |
| **TOLD** | ✅ | `train/submit_{1b,3b}.slurm` | β=0.1，warmup 1ep |
| GAD | ✅ | `train/submit_gad.slurm` | β=5，warmup 1ep |
| DPO / SFT+DPO | ✅ | `submit_gen_dpo_pairs` + `submit_offline_dpo` | |

**非默认**（勿与默认协议混填表）：`run_eval_hpd.sh`（HPD avg@4/8）、`run_openr1.sh`。

**重要**：旧 job `58069314` 的 `global_step_3570` 是 **纯 SeqKD**（`LAMBDA_BT=0`），**不能**当作 TOLD(β=0.1) 结果。

## 2. 公共环境（每次提交前）

```bash
export REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
cd $REPO_ROOT
mkdir -p logs logs_our logs_STN

export TRAIN_FILE=$REPO_ROOT/data/train_openr1_8k/train_openr1_8k_normalized_full.parquet
export CACHE_ROOT=${HF_HOME:-$REPO_ROOT/.cache/huggingface}
export HF_HOME=$CACHE_ROOT

# TOLD Stage2：规避 vLLM KV cache OOM（3B 必设）
export ROLLOUT_MAX_MODEL_LEN=32768
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.15

# TOLD loss
export BETA=0.1 LAMBDA_SFT=1.0 LAMBDA_BT=1.0

# W&B（可选）
# export WANDB_API_KEY=...
# export WANDB_API_KEY_FILE=$HOME/.wandb_api_key
```

**已规避的历史问题**：
- 数据路径：默认已改为 `data/train_openr1_8k/...parquet`（不再用 HF snapshot 目录）
- Slurm 时限：`submit_1b/3b.slurm` 默认 **48h**
- 3B vLLM：`ROLLOUT_MAX_MODEL_LEN=32768`

## 3. 复用已有 SFT warmup（可选，推荐）

旧 OpenR1 SFT 已 symlink 到 TOLD 目录，Stage1 会自动 skip：

```bash
# 1B（已存在则跳过）
ln -sfn $REPO_ROOT/checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_1b_openr1_sft1ep/hf_merge \
  $REPO_ROOT/checkpoints/TOLD/told_seqkd_bt_llama32_1b_openr1_sft1ep/hf_merge

# 3B
ln -sfn $REPO_ROOT/checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_3b_openr1_sft1ep/hf_merge \
  $REPO_ROOT/checkpoints/TOLD/told_seqkd_bt_llama32_3b_openr1_sft1ep/hf_merge
```

## 4. 训练命令（按依赖顺序）

### 4.0 Base 评测（填表第一行）

```bash
# 1B Base（需 Instruct tokenizer）
export MODEL_PATH=$CACHE_ROOT/Llama_32_1B
export TOKENIZER_PATH=$CACHE_ROOT/Llama_32_1B_Instruct   # 按本地缓存路径调整
export BENCHMARKS="aime24 aime25 math500 gpqa"
export AIME24_N=4 AIME25_N=4 MATH500_N=8 GPQA_N=8
export MAX_MODEL_LEN=32768

sbatch --export=ALL,MODEL_PATH,TOKENIZER_PATH,BENCHMARKS,AIME24_N,AIME25_N,MATH500_N,GPQA_N,MAX_MODEL_LEN \
  recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm

# 3B：改 MODEL_PATH=$CACHE_ROOT/Llama_32_3B，TOKENIZER_PATH=...3B_Instruct
```

### 4.1 SeqKD（OpenR1 SFT 1 epoch）

```bash
# --- 1B ---
export MODEL_PATH=$CACHE_ROOT/Llama_32_1B
export WANDB_PROJECT=TOLD
export EXPERIMENT_NAME=seqkd_llama32_1b_openr1
export SFT_EPOCHS=1

sbatch --time=24:00:00 --export=ALL,TRAIN_FILE,MODEL_PATH,WANDB_PROJECT,EXPERIMENT_NAME,SFT_EPOCHS \
  recipe/TOLD/reasoning/train/submit_seqkd.slurm

# --- 3B ---
export MODEL_PATH=$CACHE_ROOT/Llama_32_3B
export EXPERIMENT_NAME=seqkd_llama32_3b_openr1
sbatch --time=24:00:00 --export=ALL,TRAIN_FILE,MODEL_PATH,WANDB_PROJECT,EXPERIMENT_NAME,SFT_EPOCHS \
  recipe/TOLD/reasoning/train/submit_seqkd.slurm
```

产物：`checkpoints/TOLD/${EXPERIMENT_NAME}/hf_merge`（或 `global_step_*` 需 merge）。

### 4.2 TOLD（L_SFT + L_BT，β=0.1）

```bash
# --- 1B（~29h，2×A100）---
export MODEL_PATH=$CACHE_ROOT/Llama_32_1B
export WANDB_PROJECT=TOLD
export EXPERIMENT_NAME=told_seqkd_bt_llama32_1b_openr1
export SFT_EPOCHS=1 IGD_TOTAL_EPOCHS=5

sbatch --export=ALL,TRAIN_FILE,MODEL_PATH,WANDB_PROJECT,EXPERIMENT_NAME,\
BETA,LAMBDA_SFT,LAMBDA_BT,SFT_EPOCHS,IGD_TOTAL_EPOCHS,\
ROLLOUT_MAX_MODEL_LEN,ROLLOUT_GPU_MEMORY_UTILIZATION \
  recipe/TOLD/reasoning/train/submit_1b.slurm

# --- 3B（建议 3 epoch，2×A100）---
export MODEL_PATH=$CACHE_ROOT/Llama_32_3B
export EXPERIMENT_NAME=told_seqkd_bt_llama32_3b_openr1
export IGD_TOTAL_EPOCHS=3

sbatch --export=ALL,TRAIN_FILE,MODEL_PATH,WANDB_PROJECT,EXPERIMENT_NAME,\
BETA,LAMBDA_SFT,LAMBDA_BT,SFT_EPOCHS,IGD_TOTAL_EPOCHS,\
ROLLOUT_MAX_MODEL_LEN,ROLLOUT_GPU_MEMORY_UTILIZATION \
  recipe/TOLD/reasoning/train/submit_3b.slurm
```

**3B 从旧 ckpt 续训**（若有 `global_step_500`）：

```bash
CKPT=$REPO_ROOT/checkpoints/TOLD/told_seqkd_bt_llama32_3b_openr1
mkdir -p $CKPT
cp -a $REPO_ROOT/checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_3b_openr1/global_step_500 $CKPT/
echo 500 > $CKPT/latest_checkpointed_iteration.txt
# 再提交 submit_3b.slurm
```

### 4.3 GAD

```bash
export MODEL_PATH=$CACHE_ROOT/Llama_32_1B   # 或 3B
export WANDB_PROJECT=TOLD
export EXPERIMENT_NAME=gad_openr1_llama32_1b
export BETA=5 IGD_TOTAL_EPOCHS=3

sbatch --time=48:00:00 --export=ALL,TRAIN_FILE,MODEL_PATH,WANDB_PROJECT,EXPERIMENT_NAME,BETA,IGD_TOTAL_EPOCHS \
  recipe/TOLD/reasoning/train/submit_gad.slurm
```

### 4.4 DPO / SFT+DPO

```bash
# Step A: 从 SeqKD hf_merge 生成 rejected pairs（8 shard 示例）
SEQKD_HF=$REPO_ROOT/checkpoints/TOLD/seqkd_llama32_1b_openr1/hf_merge
export MODEL_PATH=$SEQKD_HF
export DATA_PATH=$TRAIN_FILE
export OUT_DIR=$REPO_ROOT/data/openr1_8k_dpo_llama32_1b
export NUM_SHARDS=8

for i in $(seq 0 7); do
  SHARD_IDX=$i sbatch --export=ALL,MODEL_PATH,DATA_PATH,OUT_DIR,NUM_SHARDS,SHARD_IDX \
    recipe/TOLD/reasoning/train/submit_gen_dpo_pairs.slurm
done

# 合并
cat $OUT_DIR/shard_*.jsonl > $OUT_DIR/merged_all.jsonl

# Step B: DPO w/o SFT
export MODEL_PATH=$CACHE_ROOT/Llama_32_1B
export REF_MODEL_PATH=$MODEL_PATH
export DATA_PATH=$OUT_DIR/merged_all.jsonl
export OUTPUT_DIR=$REPO_ROOT/checkpoints/DPO_Train/dpo_llama32_1b_openr1
export SFT_WEIGHT=0.0 BETA=0.1

sbatch --export=ALL,MODEL_PATH,REF_MODEL_PATH,DATA_PATH,OUTPUT_DIR,SFT_WEIGHT,BETA \
  recipe/TOLD/reasoning/train/submit_offline_dpo.slurm

# Step C: SFT+DPO（改 SFT_WEIGHT=1.0，OUTPUT_DIR=.../dposft_llama32_1b_openr1）
```

## 5. Reasoning 评测（填 §2.2 表）

论文表格采样：**AIME avg@4，MATH/GPQA avg@8**。

```bash
# 本地交互式（merge + eval）
export AIME24_N=4 AIME25_N=4 MATH500_N=8 GPQA_N=8
export BENCHMARKS="aime24 aime25 math500 gpqa"
export MAX_MODEL_LEN=32768

# FSDP actor ckpt → 自动 merge 在 submit 脚本内完成
CKPT=$REPO_ROOT/checkpoints/TOLD/told_seqkd_bt_llama32_1b_openr1/global_step_XXXX/actor
export MODEL_PATH=$CKPT
export RUN_NAME=llama32_1b_told_stepXXXX

sbatch --export=ALL,MODEL_PATH,RUN_NAME,BENCHMARKS,AIME24_N,AIME25_N,MATH500_N,GPQA_N,MAX_MODEL_LEN \
  recipe/TOLD/reasoning/eval/submit_hpd_lighteval_single.slurm
```

或：

```bash
bash recipe/TOLD/reasoning/eval/run_openr1.sh $CKPT
```

结果目录：`outputs_jyan/hpd_eval_lighteval/` 或 `outputs/openr1_eval/`。

## 6. Qwen3.5 Reasoning（§2.3）

见 `docs/QWEN35_OPENR1_SUITE.md`；submit 脚本：
- `train/submit_told_qwen35_0.8b.slurm`
- `train/submit_told_qwen35_4b.slurm`
