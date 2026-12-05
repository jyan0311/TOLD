# Reasoning 默认评测：LightEval pass@1（n=1）

> **默认入口**：`recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm`  
> **参考成功 job**：`58127018`（`logs/eval_lighteval_n1_58127018.out`）  
> **协议**：与历史 `outputs/hpd_eval_lighteval/*` 一致，用于填 `补充实验.md` §2 Reasoning 表。

---

## 1. 评测什么

| 表格列 | LightEval task | n |
|--------|----------------|:-:|
| AIME'24 | `aime24\|0` | **1** |
| AIME'25 | `aime25\|0` | **1** |
| MATH-500 | `math_500\|0` | **1** |
| GPQA-Diamond | `gpqa:diamond\|0` | **1** |

- 指标：**pass@1**（每题 **单次** 采样，`eff.avg.@k = 1`）
- 解码：temperature **0.7**，top_p **0.95**，`max_model_len=32768`，`max_new_tokens=10240`
- 后端：`lighteval vllm`（`verl_eval` 环境）
- FSDP ckpt：先在 `verl_high` 中自动 merge

**不要**用 benchmark key `math`（必须是 `math500`）。

---

## 2. 调用链（job 58127018）

```text
sbatch recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm
  ├─ Phase1 (verl_high): resolve_model_eval_path → FSDP merge（若需要）
  └─ Phase2 (verl_eval): bash recipe/TOLD/reasoning/eval/submit_hpd_lighteval.slurm
         └─ lighteval vllm ...  (aime24 / aime25 / math500 / gpqa)
```

参考日志关键行：

```text
[info] protocol=LightEval pass@1 n=1
[info] benchmarks=aime24 aime25 math500 gpqa
[info] n: aime24=1 aime25=1 math500=1 gpqa=1
[info] model_path=.../Llama_32_1B_chatml
[info] run_name=llama32_1b_base_lighteval_n1
[aime24] score=0.0000 metric=avg@n:n=1 effective_n=1
[aime25] score=0.0000 metric=avg@n:n=1 effective_n=1
[math500] score=0.0180 metric=pass@k:k=1&n=1 effective_n=1
[gpqa] score=0.2576 metric=gpqa_pass@k:k=1 effective_n=1
Done.
```

---

## 3. 提交命令

```bash
export REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
cd $REPO_ROOT
mkdir -p logs

export MODEL_PATH=<HF_DIR_OR_CKPT_ROOT>
export RUN_NAME=<tag>_lighteval_n1

sbatch --export=ALL,MODEL_PATH,RUN_NAME \
  recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm
```

### 常用 MODEL_PATH

| 方法 | 路径 |
|------|------|
| Base 1B | `checkpoints/IGD_sft_then_igd/_prepared_models/Llama_32_1B_chatml` |
| Base 3B | `checkpoints/IGD_sft_then_igd/_prepared_models/Llama_32_3B_chatml` |
| SeqKD 1B | `checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_1b_openr1_sft1ep/hf_merge` |
| SeqKD 3B | `checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_3b_openr1_sft1ep/hf_merge` |
| TOLD 1B | `checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_1b_openr1`（读 `latest_*`，需为 **3570**） |
| TOLD 3B | `checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_3b_openr1` |
| GAD | `checkpoints/TOLD/gad_openr1_llama32_{1b,3b}/...`（训完后） |

**Llama Base 必须用 `*_chatml`**（裸 `Llama_32_*` 无 chat template，会 FAIL）。

### 一键示例（Base + SeqKD）

```bash
export REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
cd $REPO_ROOT

submit_n1() {
  export MODEL_PATH="$1" RUN_NAME="$2"
  sbatch --export=ALL,MODEL_PATH,RUN_NAME \
    recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm
}

submit_n1 "$REPO_ROOT/checkpoints/IGD_sft_then_igd/_prepared_models/Llama_32_1B_chatml" "llama32_1b_base_lighteval_n1"
submit_n1 "$REPO_ROOT/checkpoints/IGD_sft_then_igd/_prepared_models/Llama_32_3B_chatml" "llama32_3b_base_lighteval_n1"
submit_n1 "$REPO_ROOT/checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_1b_openr1_sft1ep/hf_merge" "llama32_1b_seqkd_lighteval_n1"
submit_n1 "$REPO_ROOT/checkpoints/IGD_sft_then_igd/sft1ep_then_igd_stn_asym_llama32_3b_openr1_sft1ep/hf_merge" "llama32_3b_seqkd_lighteval_n1"
```

---

## 4. 结果在哪、怎么填表

| 文件 | 路径 |
|------|------|
| Slurm 日志 | `logs/eval_lighteval_n1_<JOBID>.out` |
| Summary | `outputs/hpd_eval_lighteval/<RUN_NAME>/hpd_align_summary.txt` |
| CSV | `outputs/hpd_eval_lighteval/<RUN_NAME>/hpd_align_summary.csv` |

Summary 中 **Score 为 0–1**，填 `补充实验.md` 时 **×100**：

| Score | 填表 |
|------:|-----:|
| 0.0180 | **1.80** |
| 0.2576 | **25.76** |

Job `58127018`（Base 1B）示例：

| AIME'24 | AIME'25 | MATH-500 | GPQA |
|--------:|--------:|---------:|-----:|
| 0.00 | 0.00 | 1.80 | 25.76 |

---

## 5. 日志里的「乱码」是否正常？

**正常。** 常见两类：

1. **ANSI 颜色码 + `Processed prompts: xx%`**：vLLM/tqdm 进度条，IDE 里看起来花。
2. **超长 WARNING**（`We did not manage to extract a prediction`）：模型生成了无法解析的答案（如 `×`、`•`），LightEval 把 Pred 打进日志。弱 Base 上很常见，**不代表评测失败**。

以 summary 的 `score=` / `Done.` 为准，不要用 WARNING 长行判断成败。

---

## 6. 与其它脚本的关系（默认只用本协议）

| 脚本 | 用途 | 是否默认 |
|------|------|:--------:|
| **`submit_lighteval_table_n1.slurm`** | LightEval n=1，四项表格指标 | **是** |
| `submit_hpd_lighteval_single.slurm` | 通用 LightEval（默认可能含 gsm8k） | 否 |
| `submit_eval_hpd.slurm` / `run_eval_hpd.sh` | HPD 原生，avg@4/avg@8 | 否（另一套协议） |
| `run_openr1.sh` | open-r1 风格（T=0.6，默认 n 更大） | 否 |

**同一张表内不要混用** LightEval n=1 与 HPD avg@k。若某行曾用 HPD 填过（如早期 SeqKD），应用本脚本 **重评** 后再填表。

---

## 7. 环境依赖

| 阶段 | Conda |
|------|--------|
| Merge FSDP | `verl_high` |
| LightEval | `verl_eval` |

脚本内已写死路径：`/scratch/mg61/jyan0311/conda/envs/{verl_high,verl_eval}`。
