# 017 组实验 · 无输入提示词

017 对应 016 最初的七种方法和四个种子，共 28 次独立训练。每个模型联合训练 CWRU-v4 十分类、C-MAPSS-full 剩余寿命预测和 TEP-v4 均衡 21 分类。按方法及种子与 016 配对，用于检验移除输入文本提示对精度和速度的影响。

## 唯一的实验改动

`--prompt-length 0` 在训练、验证、最终测试、分类生成、数值回归和 DPCC 参考批次中都跳过提示词分词、查表和拼接。编码器的输入只包含 `Linear(28,768)` 投影后的 30 个时序位置，掩码为等长全 1。没有提示词、空字符串结束符或占位符。投影后沿用 016 的编码器入口精度。任务标识继续供采样、适配器路由、输出解码和指标计算使用。解码器起始符、监督标签及原数值词表保持不变。

| 设置 | 016 | 017 |
|---|---|---|
| 编码器输入长度 | 30 + 24 = 54 | 30 |
| 训练 / 验证和测试 | BF16 混合精度 / FP32 | BF16 混合精度 / FP32 |
| 训练 / 评估批量 | 64 / 128 | 64 / 128 |
| 训练与选模 | 100 轮，最低综合验证相对误差 | 相同 |

所有方法独立从同一份 T5-base 初始化。相同种子使用相同的训练验证划分、采样计划、训练步数及学习率计划。各次训练禁用早停，保留最佳 20 份权重，并以验证集 `equal_relative` 最小的单个检查点进行最终测试，同分时取较早者。仅在相同 GPU、并行负载、方法和批量下比较实测单步时间。算子 FLOPs 不包括优化器、数据处理及 DPCC 的额外计算。

## 队列

每个种子的原七种方法依次为 SP-TR4、LoRA1、LoRA16、纯共享 TR4、SP-TR3、DPCC-SP-TR4 和编码 SP-TR4。DPCC 与 FFN 的固定 `stack_sign` 编码各自独立作用于 SP-TR4。训练仅查询和使用 GPU 3、4、5、6，依次固定 seed 7、2025、3407、42。

`prepare` 只创建待启动队列和冻结代码，不启动 GPU 训练。启动后每卡默认合计最多 5 个 016 和 017 训练进程，检查原有作业和 GPU UUID，连续两次检查可用显存至少 20 GiB，启动间隔至少 25 秒。保留 016 的 OOM 重试和 GPU 6 保护策略。

从项目根目录首次准备并核对配置。已有目录会保留，不能重复执行准备命令。

```bash
BATCH="$PWD/save/017_CWRUv4_FullCMAPSS_TEPv4_BF16_P0_NoES100_EqualRel_A_4seeds"
.venv/bin/python -B run_batch017.py prepare --batch "$BATCH"
.venv/bin/python -B "$BATCH/runtime/run_batch017.py" verify --batch "$BATCH"
.venv/bin/python -Bu "$BATCH/runtime/scripts/smoke_017.py" "$BATCH"
.venv/bin/python -B run_batch017.py status --batch "$BATCH"
```

## 等待 016 的 DPCC 结果后自动启动

已准备的 017 批次保留冻结的训练代码、数据划分及全部 28 条命令。交接调度器单独存放在 `handoff/`。它每 10 秒读取一次 016 的 `dpcc/summary.json` 及四个种子队列，经核对每个种子的 DPCC 训练已满 100 轮、最终测试通过校验且进程正常退出后，才开始调度全部四个种子的 017 队列。任一 DPCC 失败、仍在运行或结果未通过校验时，继续等待。无需等待 016 的其他方法全部结束。

`scheduler.json` 显示实时状态，`handoff.json` 保留最后一次触发检查。017 仅有原七种方法。016 仍在运行的编码 SP-TR4、SP-TR1 等均计入每卡合计 5 个训练任务上限。首次使用下列命令保存调度器版本并开始等待，已有 `handoff/` 时跳过第一条。若调度器退出，可在第二条命令后追加 `--resume`。请使用交接版调度器恢复，原始版本没有纳入随后追加的 016 SP-TR1。

```bash
.venv/bin/python -B run_batch017.py freeze-handoff --batch "$BATCH"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -Bu "$BATCH/handoff/run_batch017.py" run --batch "$BATCH" --after-dpcc
```

汇总写入 `comparison.md`、`summary.json`、`per_seed.csv` 和 `paired_deltas.csv`。DPCC 和编码方法分别与相同种子的 SP-TR4 比较。
