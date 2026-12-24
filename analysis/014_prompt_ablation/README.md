# 014 测试时移除文本提示词

这项测试复用 `save/014_DataV4_NoES100_EqualRel_A_4seeds/runtime` 和 12 份原验证集选出的最佳检查点。只写本目录中的新文件。每个种子依次运行 Shared-Private TR4、LoRA1、LoRA16。每个模型对 45,859 个测试样本做无提示预测，保留原任务路由。

## 复现

在 TR 项目根目录运行。以下示例使用已分配给调用者的一张 GPU，四个种子顺序执行。可以在分配好的四张卡上分别运行对应种子。若需再次计算，请给 `evaluate_014.py` 传入新的 `--out` 目录。默认路径会跳过已完成且检查点哈希一致的模型。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export TR_CUDA_MEMORY_FRACTION=0.055 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
p=analysis/014_prompt_ablation
for seed in 7 2025 3407 42
do
  CUDA_VISIBLE_DEVICES="${GPU_ID:?set GPU_ID to the assigned GPU}" .venv/bin/python -B "$p/evaluate_014.py" --seed "$seed" || exit 1
done
.venv/bin/python -B "$p/summarize.py"
.venv/bin/python -B "$p/report.py"
.venv/bin/python -B "$p/plot.py"
python -B "$p/workbook.py"
```

汇总脚本读取本目录的 `results/`。评估使用项目的 Python 3.11 环境。导出电子表格的环境另需 openpyxl，本次使用 3.1.5。绘图使用 Matplotlib 和系统的 Noto Sans CJK 字体。分析和统计脚本无需 GPU。重新计算到其他输出目录时，可将汇总、报告和工作簿脚本放在新的同级分析目录下，评估结果放在其中的 `results/`。

## 数据口径

- `results/seed*/方法/*.csv` 为逐样本配对输出。原提示预测来自 014 各自的 `test_outputs`，空字符串按无效类别计分。`prompt_replay` 只在重新运行的对照部分填入。C-MAPSS 使用完整测试集对照，分类各复跑首批 128 条。其余分类样本直接使用已存档的原始预测。
- `evaluate_014.py` 按原始 FP32、评估批量 128 和 014 分词器构建批次，将送入模型的文本 ID 和文本掩码都切成零列，保留原 30 个时序位置。分类继续用原生成函数，省略只影响记录的标签损失计算，回归使用 26 个词元的概率期望。没有重新训练或按新的测试结果选模。
- `summarize.py` 按 SHA-256、样本序号和标签检查记录，独立重算固定类别 Macro-F1、准确率、无效输出率、RMSE、MAE 和综合误差。综合误差使用每个种子训练集的 RUL 标准差，逐种子计算后再平均。
- `summary.csv`、`paired_by_seed.csv` 中的 delta 一律是移除提示后减原指标，F1 为 0～1，准确率和无效输出率为 0～100。报告和工作簿统一用正数表示变差，F1、准确率和无效输出率的变化按百分点报告。
- `drop_contrasts.csv` 中正值表示对应 LoRA 方法的退化量高于 TR4。`verification.csv` 包含检查点及配对表的哈希、控制复跑数和最大差异。`summary.json` 还包括分类预测改变、对错转移和回归偏差等诊断。
