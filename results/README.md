# TR 实验结果

下表列出 001 至 014 的正式测试。同一次测试在多个报告中出现时只计一次。011 只完成了部分训练和验证。012 续训和 013 的 150 轮对照单独列出。

[013 与 014 对比 PDF](reports/TR_013_014.pdf) · [对比 Excel](reports/TR_013_014.xlsx) · [014 跨域结果](014_DataV4_NoES100_EqualRel_A_4seeds/comparison.md) · [010 与 012 权重分析](../analysis/010_012_weight_diagnostics/DIAGNOSTIC_REPORT.md)

| 批次 | 对比内容 | 种子数 | 测试记录数 | 结果 |
| --- | --- | ---: | ---: | --- |
| 001 | LoRA16 与两种 TR 计算方式 | 4 | 12 | [汇总](001_LoRA16_FFNcross_UV_GroupedUV_4seeds/summary.json) |
| 002 | 子层与整块适配 | 2 | 4 | [均值](002_SublayerTR_vs_BlockCross_UV_2seeds/two_seed_mean.csv) · [明细](002_SublayerTR_vs_BlockCross_UV_2seeds/per_seed.csv) |
| 003 | LoRA1 与 TR 秩 4、秩 1 | 4 | 12 | [汇总](003_LoRA1_vs_FFNcross_GroupedUV_4seeds/summary.json) · [明细](003_LoRA1_vs_FFNcross_GroupedUV_4seeds/per_seed.csv) |
| 004 | 任务独立层核与共享层核 | 2 | 4 | [汇总](004_TaskLayerCores_vs_Shared_GroupedUV_2seeds/summary.json) · [明细](004_TaskLayerCores_vs_Shared_GroupedUV_2seeds/per_seed.csv) |
| 005 | Shared-Private 与 Core Bank | 4 | 8 | [汇总](005_LayerRouting_SharedPrivate_vs_CoreBank_UV_4seeds/summary.json) · [明细](005_LayerRouting_SharedPrivate_vs_CoreBank_UV_4seeds/per_seed.csv) |
| 006 | C-MAPSS 四个子集上的 5 种方法 | 4 | 20 | [汇总](006_FullCMAPSS_5methods_4seeds/summary.json) · [明细](006_FullCMAPSS_5methods_4seeds/per_seed.csv) |
| 007 | 更新 CWRU、C-MAPSS，含三次追加共 12 种方法 | 4 | 48 | [汇总](007_DataV2_5methods_4seeds/summary.json) · [明细](007_DataV2_5methods_4seeds/per_seed.csv) |
| 008 | 6 种方法，固定训练 100 轮 | 4 | 24 | [汇总](008_DataV2_NoES100_4seeds/summary.json) · [明细](008_DataV2_NoES100_4seeds/per_seed.csv) |
| 009 | 6 种方法，按三个任务的相对误差均值选模 | 4 | 24 | [汇总](009_DataV2_NoES100_EqualRel_4seeds/summary.json) · [明细](009_DataV2_NoES100_EqualRel_4seeds/per_seed.csv) |
| 010 | 输出方式、TR 秩、Shared-Private 消融、稀疏路由及 LSTM 基线 | 4 | 56 | [扩展 Excel](010_DataV2_NoES100_EqualRel_AC_4seeds/A_comparison/010_results.xlsx) · [去重明细](010_DataV2_NoES100_EqualRel_AC_4seeds/all_runs.csv) |
| 011 | PSM-v2，训练中止 | 4 | 0 | [停训轮次与验证表现](011_AllV2_NoES100_EqualRel_A_4seeds/comparison.md) |
| 012 | TEP 二分类，100 轮 | 4 | 12 | [结果](012_TEP_NoES100_EqualRel_A_4seeds/comparison.md) · [明细](012_TEP_NoES100_EqualRel_A_4seeds/per_seed.csv) |
| 012 续训 | 从各自最佳检查点追加 50 轮 | 4 | 12 | [结果](012_TEP_Extend50_EqualRel_A_4seeds/comparison.md) · [配对差值](012_TEP_Extend50_EqualRel_A_4seeds/source_deltas.csv) |
| 013 | C-MAPSS-full 与 TEP 二分类，前 100 轮选模 | 4 | 12 | [结果](013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds/comparison.md) · [明细](013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds/at_100/per_seed.csv) |
| 013 对照 | 仅种子 42，前 150 轮选模 | 1 | 3 | [结果](013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds/at_150/comparison.md) · [配对差值](013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds/paired_deltas.csv) |
| 014 | CWRU 跨负载、FD004 跨域预测与 TEP 21 分类 | 4 | 12 | [结果](014_DataV4_NoES100_EqualRel_A_4seeds/comparison.md) · [明细](014_DataV4_NoES100_EqualRel_A_4seeds/per_seed.csv) |

## 013 与 014 的主要结果

两组都从前 100 轮中按验证误差选模。SP-TR4 在 013 和 014 上的平均综合测试误差分别为 0.17607 和 0.27180。与 LoRA1 相比，组内相对降幅分别为 4.84% 和 5.82%。与 LoRA16 相比，分别降低 4.73% 和 7.46%。

- 013 覆盖 C-MAPSS 四个子集的 707 台测试发动机。SP-TR4 的 RMSE 在四个种子上均最低。参见 [013 详细 PDF](reports/TR_013.pdf) 和 [Excel](reports/TR_013.xlsx)。
- 014 将 FD004 的 248 台测试发动机作为目标域。SP-TR4 的平均 RMSE 为 24.55，低于 LoRA1 的 25.31 和 LoRA16 的 26.06。逐种子分别为 2 胜和 3 胜。TEP 宏 F1 在四个种子上均为 SP-TR4 最高。
- 013 与 014 的分类任务、寿命预测测试域和学习率计划均有变化。综合误差按组内比较。评估域偏移时应固定测试发动机，并分别报告各方法的 RMSE 和 MAE。

## 010 各项对比

- [A 与 C 的输出对比](010_DataV2_NoES100_EqualRel_AC_4seeds/comparison.md)覆盖 24 次训练。TR4、LoRA1、LoRA16 在每个种子上分别用数字期望 A 和整数文本 C 预测 RUL，形成 [12 对结果](010_DataV2_NoES100_EqualRel_AC_4seeds/paired.csv)。
- [固定 A 的五种适配器对比](010_DataV2_NoES100_EqualRel_AC_4seeds/A_TR_ranks/comparison.md)覆盖 20 次训练。其中 12 次复用主实验的 A 输出，另 8 次为 TR2、TR1 的追加实验。
- [010 A 和 LSTM 综合对比](010_DataV2_NoES100_EqualRel_AC_4seeds/A_comparison/comparison.md)加入纯共享 TR4、三种稀疏路由、TR3 和独立训练的两层 LSTM，共 11 种方法、44 次测试。消融对比按共同种子计算纯共享 TR4 减去 Shared-Private TR4 的差值。各方法沿用相同的 010 划分及选模方式。LSTM 的分类任务直接输出类别，寿命任务与 A 同用 26 档期望解码。
- [原 32 次测试 Excel](010_DataV2_NoES100_EqualRel_AC_4seeds/TR_010_实验结果.xlsx)保留初次归档的 A、C 和 TR 秩对比。
- [合并明细](010_DataV2_NoES100_EqualRel_AC_4seeds/all_runs.csv)按输出、适配器和种子去重。另含 12 次 C 方式测试。各原始报告的 `per_seed.csv` 和 `summary.json` 保留原统计范围。
- [收敛曲线预览](reports/010_A_convergence.png)和[交互图](reports/010_A_convergence.html)覆盖其中 8 种方法的 32 次训练。下载 HTML 后可切换指标、种子与轮次范围。

## 补充分析

- [010 与 012 的权重诊断](../analysis/010_012_weight_diagnostics/DIAGNOSTIC_REPORT.md)比较 LoRA1、LoRA16 和 SP-TR4 的[单层更新](../analysis/010_012_weight_diagnostics/TR_WEIGHTS.md)、[跨层共享](../analysis/010_012_weight_diagnostics/JOINT.md)和[表示维度](../analysis/010_012_weight_diagnostics/DIMENSIONS.md)。仓库收录报告、图表、汇总和报告引用的统计表。逐层中间文件可在持有原始检查点的环境用[复现脚本](../analysis/010_012_weight_diagnostics/run_all.sh)生成。
- [012 的 TEP 二分类预检](012_tep_cpu_validation/summary.md)、[TEP 分类任务分析](../analysis/tep_task_probe/README.md)和 [C-MAPSS v3 可行性分析](reports/C_MAPSS_v3_feasibility_012.xlsx)用于解释数据处理选择，未计入正式测试。

## 如何比较

001–005 的 C-MAPSS 仅使用 FD001，006 扩展至四个子集。007–010 使用 `cwru-v2`、`cmapss-v2` 和 `psm-old`。PSM-old 的训练与测试窗口存在时间点重叠，详见[划分核查](../analysis/010_012_weight_diagnostics/INVENTORY.md)。跨批次比较前请核对数据划分、早停策略与选模标准。历史批次的设置与复现方法见[实验交接文档](../docs/EXPERIMENT_HANDOVER.md)。

RMSE、MAE 越低越好，CWRU 宏 F1、PSM 正类 F1 越高越好。配对报告先对同种子的结果求差，再统计均值与样本标准差。文件中的运行路径指向训练服务器，仓库中只保留实验配置与结果，不含数据集和模型权重。
