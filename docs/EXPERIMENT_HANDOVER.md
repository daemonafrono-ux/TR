# TR 项目实验交接文档（服务器 → 本地 Windows）

> 更新时间：2026-12-01 20:00 (CST)  
> 适用对象：在本地 Windows 电脑开展后续实验的研究者及本地 AI / Codex 助手。读完本文档即可完整接手全部历史结论、当前实验口径与本地对齐启动方式，**无需搬运服务器 `save/` 中的大体积 checkpoint**。

---

## 1. 研究目标与框架现状

本项目围绕冻结 `T5-base` 主干上的 **3-core Tensor Ring (TR) 参数高效微调（PEFT）** 开展多任务工业 PHM 时序自适应研究（故障诊断 + 剩余寿命预测 RUL + 异常检测）。

- **主框架**：`/trcore/` 纯 PyTorch 实现（无 Trainer 隐式逻辑），遵循统一协议 `tr-clean-v1`（单设备 eager FP32、无隐式 `empty_cache`、验证集选模后单次测测试集）。
- **核心模块**：
  - `trcore/adapters.py`：Matrix TR / Block TR / Sublayer TR、5 种精确收缩路径（`dense` / `uv` / `grouped_uv` / `icr_uv` / `direct`）、官方 PEFT LoRA。
  - `trcore/layer_routing.py`：任务条件层核路由（`shared_private` 门控私有残差层核、`core_bank` 共享原型软路由）。
  - `trcore/teacher.py`：可选 Mean Teacher 一致性正则（共享冻结主干、独立 EMA 教师模型、验证/选模/测试仅评估学生模型）。
  - `trcore/data.py`：确定性训练/验证划分（C-MAPSS 按引擎整机留出并仅用训练引擎重拟合 scaler；CWRU/PSM 按类别分层）。

---

## 2. 历史实验批次汇总（Batch 001 – 005，旧数据集口径）

以下全部批次运行于旧数据口径 `cwru_old + cmapss_old(仅FD001) + psm_old`，完整原始 JSON/CSV 已归档至仓库 `results/` 目录。

| 批次 | 实验主题 | 方法 | 种子数 | 可训练参数 | CWRU F1 | C-MAPSS FD001 RMSE | PSM F1 | 单轮纯训练耗时 (H100) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **001** | 主基线对比（`ffn_cross` vs LoRA16） | `lora16` (`alpha=32`) | 4 | 6,511,105 | 0.9184 ± 0.0092 | 16.0178 ± 1.3596 | 0.9077 ± 0.0236 | 94.9s |
| 001 | | `ffn_cross_uv` (TR r=4) | 4 | 443,905 | 0.9212 ± 0.0286 | 16.6431 ± 1.1170 | 0.9370 ± 0.0207 | 106.5s |
| 001 | | `ffn_cross_grouped_uv` (TR r=4) | 4 | 443,905 | **0.9480 ± 0.0186** | 16.8453 ± 1.3115 | **0.9385 ± 0.0047** | 94.7s |
| **002** | 粗粒度位置对比（子层 vs 整块） | `sublayer_uv` (TR r=4) | 2 | 146,881 | 0.8809 | 15.5347 | 0.9300 | 78.7s |
| 002 | | `block_cross_uv` (TR r=4) | 2 | 48,001 | 0.8112 | 15.4516 | 0.9437 | 72.4s |
| **003** | 近等参预算对比（~440K） | `lora1` (`alpha=2`) | 4 | 428,545 | 0.9433 ± 0.0445 | 16.6120 ± 0.6471 | 0.9426 ± 0.0141 | 91.5s |
| 003 | | `ffn_cross_grouped_uv` (TR r=4) | 4 | 443,905 | 0.9480 ± 0.0186 | 16.8453 ± 1.3115 | 0.9385 ± 0.0047 | 96.3s |
| 003 | （极小参数补充） | `ffn_cross_grouped_uv_rank1` | 4 | 49,345 | 0.9420 ± 0.0357 | 18.4903 ± 1.6260 | 0.9407 ± 0.0035 | 91.1s |
| **004** | 任务独立层核消融 | `shared_grouped_uv` | 2 | 443,905 | 0.9584 ± 0.0217 | 16.8938 ± 1.7552 | 0.9380 ± 0.0081 | 96.9s |
| 004 | | `task_layer_grouped_uv` (`--task-layer-cores`) | 2 | 450,049 | 0.8990 ± 0.0079 | **15.5633 ± 0.0425** | 0.9345 ± 0.0379 | 94.9s |
| **005** | 任务条件层核路由对比 | `shared_private_uv`（方法 A） | 4 | 453,697 | **0.9450 ± 0.0213** | 16.7218 ± 0.9480 | 0.9411 ± 0.0260 | 153.0s* |
| 005 | | `core_bank_uv`（方法 B） | 4 | 452,545 | 0.9250 ± 0.0623 | 16.6505 ± 1.1200 | 0.9419 ± 0.0075 | 145.4s* |

> `*` 批次 005 运行期间 GPU 存在共卡争抢，耗时高于独占卡基线。

### 历史核心结论（为何演进到 Batch 006）

1. **`ffn_cross_grouped_uv`（443K）以 1/15 参数量在 CWRU/PSM 上超越 `lora16`（6.51M）**，且 `grouped_uv` 与 `lora16` 速度持平（~95s/ep）。
2. **纯任务独立层核（004）**大幅压低 C-MAPSS RMSE（16.89 → 15.56），但导致小样本 CWRU 掉点（0.958 → 0.899）；**方法 A `shared_private_uv`（005）** 通过“共享层核 + 门控零初始化私有残差层核”恢复了 CWRU 精度（0.945）并保持 PSM 0.941，整体比 `core_bank_uv` 更稳、方差更小。
3. **数据集升级动因**：旧版 C-MAPSS 仅用单工况 FD001（100 引擎），旧版 CWRU 样本少且来源不明。Batch 006 升级到全量 4 子集多工况 C-MAPSS（FD001–FD004）与官方 64 文件 12k CWRU 4 分类，用于更严苛的大规模多任务检验。

---

## 3. 当前新数据集口径：`data/full-cmapss`

由 `scripts/full-cmapss/prepare_all.py` 生成，全部任务共享特征宽度 `input_dim=28`：

| 任务名 | 训练集形状 | 测试集形状 | 构建与划分规则 |
| --- | --- | --- | --- |
| `cmapss-full` | `(139798, 30, 28)` `float32` | `(707, 30, 28)` `float32` | FD001–FD004 全部 709 台训练引擎 / 707 台测试引擎，`window=30, rul_cap=125`，24 维特征右侧补零至 28 维。训练/验证按**子集分层、按引擎整机 80/20 留出**（567 训练引擎 / 142 验证引擎），仅用训练引擎原始周期重拟合 scaler |
| `cwru-12k-4` | `(7281, 30, 28)` `float32` | `(1819, 30, 28)` `float32` | 官方 `normal_baseline` 4 文件（48kHz→12kHz 零相位 4× 下采样）+ `12k_drive_end` 全部 60 文件，4 分类（0=Normal, 1=IR, 2=Ball, 3=OR）。单文件按时间前 80%/后 20% 切分并留 840 点隔离带、无重叠 840 点重塑 `(30, 28)`、仅训练集 z-score |
| `psm-old` | `(8806, 100, 28)` `float64` | `(2202, 100, 28)` `float64` | 历史 `psm_old` 逐字节拷贝（SHA256 一致） |

---

## 4. 服务器正在运行的 Batch 006 设置与当前进度

- **批次目录（服务器）**：`save/006_FullCMAPSS_5methods_4seeds`（GPU 3/4/5/6，4 种子各占 1 卡、单卡串行 5 种方法）
- **4 颗种子**：`7`, `42`, `3407`, `2025`（且 `--split-seed` 等于 `--seed`）
- **5 种对比方法**：
  1. `ffn_cross_grouped_uv`：`--method matrix_tr --sharing ffn_cross --compute grouped_uv --tr-rank 4`
  2. `ffn_cross_grouped_uv_teacher`：同上 + `--teacher`（`decay=0.999, weight=0.1, rampup=500, noise_std=0.01`）
  3. `lora16`：`--method lora16 --lora-alpha 32`
  4. `lora1`：`--method lora1 --lora-alpha 2`
  5. `shared_private_uv`：`--method matrix_tr --sharing ffn_cross --compute uv --tr-rank 4 --layer-routing shared_private`
- **统一公共超参（`tr-clean-v1`）**：
  - `--data-root data/full-cmapss --tasks cwru-12k-4 cmapss-full psm-old --output-mode hybrid`
  - `--epochs 100 --early-stopping --patience 10 --min-epochs 20 --min-delta 0.001 --balance-weight 0.1`
  - `--batch-size 64 --eval-batch-size 128 --learning-rate 0.0003 --warmup-ratio 0.1 --weight-decay 0.01`
  - `--adapter-dropout 0.1 --cross-kv-dropout independent --tr-rank 4 --tr-scale 1`
  - `--sampling softmax_size --validation-ratio 0.2 --prompt-length 128 --target-length 6 --keep-checkpoints 3 --profile-flops`

### 服务器阶段性结果快照（截至 2026-12-01 20:00，已完成 4/20，0 失败）

| 种子 | 方法 | 参数量 | 结束轮 (最优轮) | CWRU-12k-4 F1 (Acc) | C-MAPSS-Full RMSE | PSM-Old F1 (Acc) | 峰值分配显存 |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `7` | `ffn_cross_grouped_uv` | 443,905 | 47 (45) | 0.9943 (99.29%) | 15.9944 | 0.9602 (99.05%) | 18.91 GiB |
| `42` | `lora16` | 6,511,105 | 35 (25) | 0.9946 (99.34%) | 15.9507 | 0.9533 (98.86%) | 18.96 GiB |
| `3407` | `lora1` | 428,545 | 52 (42) | 0.9965 (99.56%) | 15.9177 | 0.9547 (98.86%) | 18.82 GiB |
| `2025` | `shared_private_uv` | 453,697 | 65 (55) | 0.9987 (99.84%) | 15.9314 | 0.9697 (99.27%) | 18.92 GiB |

> 服务器 006 全部 20 次实验完成后，会把最终 `summary.json` 与 `per_seed.csv` 更新至 `results/006_FullCMAPSS_5methods_4seeds/` 并推送到 GitHub。

### 划分对齐校验指纹（本地确认零偏差用）

在本地使用 `--data-root data/full-cmapss --tasks cwru-12k-4 cmapss-full psm-old --validation-ratio 0.2` 和以下 `--seed / --split-seed` 运行时，`validation_manifest.json` 应与下表样本量完全一致（各子集训练/验证引擎数固定为 FD001 `80/20`、FD002 `208/52`、FD003 `80/20`、FD004 `199/50`）：

| Seed | `cwru-12k-4` (train / val / test) | `cmapss-full` (train / val / test) | `psm-old` (train / val / test) |
| ---: | --- | --- | --- |
| `7` | 5,824 / 1,457 / 1,819 | 111,196 / 28,602 / 707 | 7,044 / 1,762 / 2,202 |
| `42` | 5,824 / 1,457 / 1,819 | 111,599 / 28,199 / 707 | 7,044 / 1,762 / 2,202 |
| `3407` | 5,824 / 1,457 / 1,819 | 112,672 / 27,126 / 707 | 7,044 / 1,762 / 2,202 |
| `2025` | 5,824 / 1,457 / 1,819 | 111,399 / 28,399 / 707 | 7,044 / 1,762 / 2,202 |

---

## 5. 本地 Windows 单卡启动命令模板（与 Batch 006 100% 同口径）

> 注意：`run_full_cmapss_comparison.py` 面向服务器 4 张 GPU 且调用 `.venv/bin/python`；在 Windows 本地单卡上请直接调用 `train.py`（原生跨平台，支持 `--gpu 0`）。

### ① 先跑 `--dry-run` 验证本地环境、数据与模型无误

```powershell
python train.py `
  --tasks cwru-12k-4 cmapss-full psm-old `
  --data-root data/full-cmapss `
  --model-path models/t5-base `
  --save-root save/local_exp `
  --output-mode hybrid --epochs 100 `
  --early-stopping --patience 10 --min-epochs 20 --min-delta 0.001 --balance-weight 0.1 `
  --batch-size 64 --eval-batch-size 128 `
  --learning-rate 0.0003 --warmup-ratio 0.1 --weight-decay 0.01 `
  --adapter-dropout 0.1 --cross-kv-dropout independent `
  --tr-rank 4 --tr-scale 1 --sampling softmax_size --validation-ratio 0.2 `
  --prompt-length 128 --target-length 6 --keep-checkpoints 3 --profile-flops `
  --seed 7 --split-seed 7 --gpu 0 `
  --method matrix_tr --sharing ffn_cross --compute grouped_uv `
  --name ffn_cross_grouped_uv --dry-run
```

### ② 去掉末尾 `--dry-run` 即可正式训练

- 跑 **基线锚点**（同机对照用）：保持 `--method matrix_tr --sharing ffn_cross --compute grouped_uv`
- 跑 **Mean Teacher**：加 `--teacher --name ffn_cross_grouped_uv_teacher`
- 跑 **Shared-Private UV**：改 `--compute uv --layer-routing shared_private --name shared_private_uv`
- 跑 **你新设计的方法**：保持前面所有公共参数和 `--seed 7 --split-seed 7` 不变，仅替换方法相关开关与 `--name` 即可确保与服务器 Batch 006 在相同数据、相同验证划分、相同选模/早停口径下公平对比。

> **显存提示**：在 `batch_size=64` 下单次运行峰值显存约 **19–21 GiB**（若本地 Windows 显卡为 24 GiB，建议先设 `$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`；若显卡显存小于 24 GiB，仅在本地调试时减小 `--batch-size`，正式对比实验仍需保持 `--batch-size 64` 以保证公平）。

---

## 6. 双端协作约定

1. **避免重复计算**：服务器正在跑完 Batch 006 全部 5 方法 × 4 种子，本地优先用于新方法研发、消融探索和代码调试。
2. **代码与轻量结果同步**：
   - 本地改完代码 / 新增方法并通过 CPU 单元测试后：`git add -A && git commit -m "..." && git push`
   - 切回服务器：`cd /home/xqf/projects/TR && git pull`
   - 大体积 `save/` 不入 Git；如需跨端汇总结论，仅把小体积 `summary.json` / `per_seed.csv` 归档进 `results/` 同步即可。
3. **跨机可比性**：不同型号 GPU / CUDA 版本存在微小 FP32 浮点顺序差异，且耗时不可跨机直比。本地探索验证有效的新方法，最终论文主表对比建议同步回服务器在同机环境下补齐 4 种子。
