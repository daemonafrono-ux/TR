# TR 实验结果

下表按批次列出测试记录，同一批次的多份报告只计一次。010 的补充实验按种子完成情况自动更新，表中注明计划总量。可通过各批次的 JSON 查看统计量，或下载 CSV 核对逐种子结果。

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
| 010 | 输出方式、TR 秩、稀疏路由及 LSTM 基线 | 4 | 计划 52 | [扩展 Excel](010_DataV2_NoES100_EqualRel_AC_4seeds/A_comparison/010_results.xlsx) · [去重明细](010_DataV2_NoES100_EqualRel_AC_4seeds/all_runs.csv) |

## 010 各项对比

- [A 与 C 的输出对比](010_DataV2_NoES100_EqualRel_AC_4seeds/comparison.md)覆盖 24 次训练。TR4、LoRA1、LoRA16 在每个种子上分别用数字期望 A 和整数文本 C 预测 RUL，形成 [12 对结果](010_DataV2_NoES100_EqualRel_AC_4seeds/paired.csv)。
- [固定 A 的五种适配器对比](010_DataV2_NoES100_EqualRel_AC_4seeds/A_TR_ranks/comparison.md)覆盖 20 次训练。其中 12 次复用主实验的 A 输出，另 8 次为 TR2、TR1 的追加实验。
- [010 A 和 LSTM 综合对比](010_DataV2_NoES100_EqualRel_AC_4seeds/A_comparison/comparison.md)加入三种稀疏路由、TR3 和独立训练的两层 LSTM，共 10 种方法、计划 40 次测试。各方法沿用相同的 010 划分及选模方式。LSTM 的分类任务直接输出类别，寿命任务与 A 同用 26 档期望解码。
- [原 32 次测试 Excel](010_DataV2_NoES100_EqualRel_AC_4seeds/TR_010_实验结果.xlsx)保留初次归档的 A、C 和 TR 秩对比。
- [合并明细](010_DataV2_NoES100_EqualRel_AC_4seeds/all_runs.csv)按输出、适配器和种子去重。另含 12 次 C 方式测试。各原始报告的 `per_seed.csv` 和 `summary.json` 保留原统计范围。

## 如何比较

001–005 的 C-MAPSS 仅使用 FD001，006 扩展至四个子集。007–010 使用 `cwru-v2`、`cmapss-v2` 和 `psm-old`。跨批次比较前请核对数据划分、早停策略与选模标准。历史批次的设置与复现方法见[实验交接文档](../docs/EXPERIMENT_HANDOVER.md)。

RMSE、MAE 越低越好，CWRU 宏 F1、PSM 正类 F1 越高越好。配对报告先对同种子的结果求差，再统计均值与样本标准差。文件中的运行路径指向训练服务器，仓库中只保留实验配置与结果，不含数据集和模型权重。
