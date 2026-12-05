# TOLD Reasoning 评测

## 默认脚本（请只用这个填 §2 表）

```bash
MODEL_PATH=... RUN_NAME=... \
  sbatch --export=ALL,MODEL_PATH,RUN_NAME \
  recipe/TOLD/reasoning/eval/submit_lighteval_table_n1.slurm
```

- **协议**：LightEval pass@1，**n=1**，四项：AIME'24 / AIME'25 / MATH-500 / GPQA
- **文档**：[EVAL_LIGHTEVAL_N1.md](EVAL_LIGHTEVAL_N1.md)
- **参考成功 run**：job `58127018`，`logs/eval_lighteval_n1_58127018.out`

结果：`outputs/hpd_eval_lighteval/<RUN_NAME>/hpd_align_summary.txt`（Score ×100 填表）。
