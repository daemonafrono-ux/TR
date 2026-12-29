# TR：多任务工业时序自适应实验框架

[实验结果索引](results/README.md) · [010 输出方式对比](results/010_DataV2_NoES100_EqualRel_AC_4seeds/comparison.md) · [010 适配器对比](results/010_DataV2_NoES100_EqualRel_AC_4seeds/A_TR_ranks/comparison.md)

[014 数据处理和训练](scripts/data-v4/README.md) · [015 五种方法及运行说明](docs/BATCH015.md) · [016 混合精度与九方法对照](docs/BATCH016.md) · [017 无输入提示词](docs/BATCH017.md)

独立于历史项目 `TensorRing` 的干净实验框架。本项目仅复用准备好的数据集与预训练 T5-base 权重资产，**不复用**旧项目的 Python 模块、Trainer 子类、内置依赖、实验调度脚本或历史结果。

创建本框架不会自动启动任何训练实验，下文所有命令均为后续使用示例。

## 环境与资产组织

在本服务器上请统一使用 `.venv/bin/python`。该局部虚拟环境继承基础环境的 PyTorch 与科学计算包，并独立安装官方 `transformers==4.41.2` 与 `peft==0.10.0`，不修改旧环境。依赖版本锁定在 `requirements.txt` 中，每次实验运行都会自动记录库版本与模块路径，不存在运行时 `sys.path` 注入或 `LIB_BACKEND` 切换。

```text
/home/xqf/projects/
  TensorRing/                   历史项目（只读保留，不修改）
  TR/
    train.py                    所有方法统一的单一训练入口
    evaluate.py                 评估本框架保留的 checkpoint
    trcore/config.py            显式配置与参数兼容性校验
    trcore/adapters.py          TR 核、分组、收缩路径与官方 LoRA 封装
    trcore/layer_routing.py     可选的任务条件层核路由模块
    trcore/teacher.py           可选的 Mean Teacher 一致性正则模块
    trcore/model.py             数值时序嵌入与多任务输出路由
    trcore/data.py              NPY 数据加载、验证划分清单与采样器
    trcore/metrics.py           固定标签评测指标与多任务选模/早停策略
    trcore/engine.py            纯 PyTorch 训练与验证循环
    scripts/full-cmapss/        full-cmapss 数据集可移植预处理脚本与官方表缓存
    tests/                      纯 CPU 代数等价性与协议单元测试
    data/                       指向数据盘或只读历史数据的软链接（不入 Git）
    models/t5-base              指向预训练 T5-base 模型的软链接（不入 Git）
    save/                       指向 /mnt/sda/ps/xqf/projects/TR/save（不入 Git）
```

数据与模型资产均视为**只读**，请勿通过软链接直接修改源文件。新实验输出统一写入数据盘的 `save/`，不写入历史项目目录。在其他机器或本地电脑上使用时，将真实数据与模型放入对应目录，或通过 `--data-root`、`--model-path`、`--save-root` 指定路径即可。

在全新机器上配置环境时，先安装对应设备的 PyTorch 2.6，再执行：

```bash
python -m pip install -r requirements.txt
```

框架默认采用单设备 eager FP32。016 使用 `--train-precision bf16 --prompt-length 24`，训练前向采用混合精度，验证与测试使用 FP32。017 在 016 基础上使用 `--prompt-length 0`，编码器仅接收投影后的时序。各组内的精度和提示词长度保持一致。

## 适配方法与分组定义

T5-base 包含 12 层 Encoder 与 12 层 Decoder。矩阵级方法同时适配全部 192 个线性层位点：144 个注意力 `q/k/v/o` 投影与 48 个 FFN `wi/wo` 投影。每个同形状重复组共享 3 个可训练核（输出核零初始化，层核与输入核随机初始化），冻结主干始终保持原样、不被 detach。

| 方法 | 共享参数 (`--sharing` / `--block-sharing`) | 分组数 | 含义 |
|---|---|---:|---|
| `lora16` | 不适用 | 192 个独立适配器 | 官方 PEFT，rank=16，默认 alpha=32，覆盖 `q/k/v/o/wi/wo` |
| `lora1` | 不适用 | 192 个独立适配器 | 同上 192 位点，官方 PEFT，rank=1，默认 alpha=2 |
| `matrix_tr` | `--sharing separate` | 16 | Encoder 自注意力、Decoder 自注意力、Decoder 交叉注意力各自独立，FFN 按编解码器独立 |
| `matrix_tr` | `--sharing ffn_cross` | 14 | 同上，但 Encoder/Decoder 的 `wi` 共享一组、`wo` 共享一组 |
| `matrix_tr` | `--sharing self_attn_cross` | 10 | 在上基础上，Encoder/Decoder 自注意力投影跨栈共享 |
| `matrix_tr` | `--sharing attn_cross` | 6 | 三类注意力按投影位点全共享，且 `wi/wo` 跨栈共享 |
| `block_tr` | `--block-sharing separate` | 2 | 每个 Block 一个旁路：12 个 Encoder 旁路与 12 个 Decoder 旁路分别成组 |
| `block_tr` | `--block-sharing block_cross` | 1 | 全部 24 个 Block 旁路共享同一组 |
| `sublayer_tr` | 按编解码栈与子层角色固定 | 5 | 60 个 pre-norm 旁路：Encoder 自注意力/FFN，Decoder 自注意力/交叉注意力/FFN |

每个子层返回 `original_sublayer(x) + TR_adapter(x)`。适配器读取 LayerNorm 之前的输入（冻结 T5 子层内部已包含残差），注意力缓存与位置偏置透传不变。在 rank=4 时，5 个 `sublayer_tr` 组共含 123,840 个参数（不含公共任务头），而单个 `block_cross` 组为 24,960 个参数。

`block_tr` 形式为 `frozen_block(H_l) + adapter_l(H_l)`，跨越整个 Block（包括 Decoder 交叉注意力与 FFN），不会替换注意力、跳过主干或把残差移至 T5 末端。

每次运行都会自动导出 `adapter_groups.json`（完整模块路径与切片索引）与 `parameters.json`（每个可训练张量的形状与参数量）。公共时序投影层以及 hybrid 模式下的回归头同样参与训练。

## 计算路径（`--compute`）

对于每一层 $l$，有效增量权重满足：

$$W[i, o] = \sum_{a, b, c} L[a, l, b]\, I[b, i, c]\, O[c, o, a]$$

| `--compute` | Matrix TR | Block TR | 执行方式 |
|---|---|---|---|
| `dense` | 支持 | 支持 | 先显式重构 $W$，再计算 $X W$ |
| `uv` | 支持 | 支持 | 精确分解为秩不超过 $R^2$ 的因子，按 $(X U_l) V$ 计算 |
| `grouped_uv` | 支持 | 支持 | 每次外层前向每组一次性构造全部 $U_l$，复用共享的 $V$ |
| `icr_uv` | 支持 | **不支持** | 其余位点用 `grouped_uv`；对 Decoder 交叉注意力 K/V 缓存输入与输入核的收缩结果 |
| `direct` | 支持 | 支持 | 依次收缩输入、输入核、层切片与输出核 |

以上 5 种计算路径均**不引入** SVD、秩截断、额外参数或数值近似（但浮点累加顺序差异仍可能带来训练轨迹差异）。所有中间缓存均由外层显式 forward/generate 作用域管理并在 `finally` 中清空，绝不 detach 或跨优化步残留。`icr_uv` 对应历史分组加 ICR 路径（而非 `icr_only`）。

ICR 无法复用 Block 级输入（各层输入 $H_l$ 不同），因此 `--method block_tr --compute icr_uv` 会显式报错而不会静默回退。LoRA 的计算由 PEFT 提供，`--compute` 仅对 TR 方法生效。

### Dropout 公平性策略

默认 `--cross-kv-dropout shared` **同时作用于 matrix TR 与 LoRA**：Decoder 交叉注意力 K 跨层共享适配器输入 dropout 掩码，V 共享另一份掩码。这与历史 052/053 对照策略一致，并使 ICR 在非零 dropout 下保持代数有效；主干原始 dropout 不受影响。需要明确说明的是，这是与 TR 掩码对齐的 LoRA 对照组，而非完全未改动的标准 LoRA dropout。

`--cross-kv-dropout independent` 为 LoRA 与 TR 恢复常规的逐适配器独立 dropout；当 `adapter_dropout > 0` 时不能与 `icr_uv` 组合。切勿将 `icr_uv + shared` 与 `uv + independent` 当作纯收缩顺序消融直接对比。`block_tr` 各层输入不同，默认使用独立掩码。

## 统一训练协议（`tr-clean-v1`）

- **默认任务与批大小**：`cwru` + `cmapss`（FD001）+ `psm`，使用完整预处理数据，训练 `batch_size=64` / 验证与测试 `eval_batch_size=128`。
- **任务扩展**：支持 `--tasks cwru xjtu-sy psm`（历史 XJTU 数据），以及 `--data-root data/full-cmapss --tasks cwru-12k-4 cmapss-full psm-old`（全量 C-MAPSS + 12k 4 分类 CWRU + 原 PSM）。训练过程不做隐式下载或原地重处理。
- 数值窗口 `[B, T, 28]` 经可训练 `Linear(28, 768)` 映射后拼接在任务提示词嵌入**之前**。文本提示词默认补齐至长度 128，016 补齐至 24，017 完全移除输入提示词。
- **混合输出模式（`--output-mode hybrid`，默认）**：分类任务（CWRU/PSM）使用 T5 文本交叉熵；RUL 回归任务（C-MAPSS/XJTU）使用单个固定 Decoder 查询向量 + 线性回归头 + Sigmoid 输出 + 归一化 MSE（缩放系数：C-MAPSS 为 125，XJTU 为 100，`--regression-weight 1`）。
- **纯文本模式（`--output-mode text`）**：全部任务走 T5 生成；显式 `--target-length 6`，标签超长直接报错而非静默截断；解码采用贪心搜索，最大长度 10。
- **模型与优化器**：冻结预训练 T5-base，`adapter_dropout=0.1`，TR 默认 `rank=4, scale=1`，LoRA16 默认 `alpha=32`。公共任务头使用独立于适配方法的确定性初始化器。优化器为 AdamW（`lr=3e-4`、`weight_decay=0.01` 且排除 bias/LayerNorm、`betas=(0.9, 0.999)`、`eps=1e-8`、梯度裁剪 `1.0`、线性学习率调度、`warmup_ratio=0.1`、无梯度累积）。
- **验证、保存与早停**：每轮结束后在验证集评测一次，仅保留**综合得分最低的 3 个 checkpoint**；训练结束加载最优 checkpoint 在未改动测试集上评测并导出全部逐样本预测 CSV。默认上限 100 轮，早停 `patience=10`、`min_epochs=20`（且需完成 warmup）、显著提升阈值 `min_delta=0.001`。
- **多任务选模得分**：$\text{score} = \max_k e_k + 0.1 \cdot \text{mean}_k(e_k)$，其中分类误差为 $1 - \text{F1}$，C-MAPSS 为 $\text{RMSE}/125$，XJTU 为 $\text{RMSE}/100$。选模按原始最小值记录最优 checkpoint，早停耐心计数由显著提升锚点控制。传入 `--no-early-stopping` 可固定跑满指定轮数。
- **无隐式机制**：不包含逐步 `empty_cache`、隐藏教师模型、辅助对比损失、专家路由、动态秩或隐式队列；Mean Teacher、任务独立层核与层路由均需通过显式参数开启。

### 数据划分、采样与指标口径

- **严格划分**：强制区分 train / validation / test，不提供 `legacy_test` 选项，测试集成员与顺序保持原始不变。C-MAPSS 按**引擎整机**留出 20% 作为验证集（`cmapss-full` 按 FD001–FD004 子集分层按引擎留出），并仅用训练引擎原始周期重新拟合归一化参数；CWRU/PSM 按类别分层划分窗口。历史 CWRU/PSM 原始 `.npy` 缺少录制文件 ID 与原始 scaler 来源，本框架在 manifest 的 `limitations` 字段中显式记录这一局限。
- **清单复用**：可通过 `--split-manifest /abs/path/validation_manifest.json` 复用已有划分与 scaler（会校验数据 SHA256、索引、种子、比例与 C-MAPSS scaler，仅允许数据目录迁移）。训练种子与划分种子不同时可使用 `--split-seed`。
- **采样策略**：默认 `--sampling softmax_size` 保持历史任务采样概率 $\text{softmax}(N_k / \sum_j N_j)$，但使用独立于方法的局部 RNG 与打乱队列。加权策略将一个 epoch 严格定义为 $\lceil \sum_k N_k / B \rceil$ 个满 batch，循环取样时不丢弃尾部样本；`--sampling proportional` / `uniform` 可显式切换权重；`--sampling exhaustive` 每轮恰好遍历全部样本一次并保留尾部不完整 batch。
- **评测指标**：CWRU 使用固定合法类别计算 macro-F1，PSM 使用正类（标签 `1`）F1；非法文本输出保持非法并统计 `invalid_rate`，不强行映射为合法负类；文本模式非数值/非有限 RUL 按 0 计分并记录失效率，数值回归出现非有限值立即中止。Accuracy/MCC 以百分比报告，F1 位于 $[0, 1]$，RUL 误差保持原始单位。

上述规范化修正改变了与历史 `TensorRing` 的实验协议，复用资产与结构并不意味着逐比特复现旧轨迹。请在本框架统一口径下运行所有对比方法，勿将新旧框架结果混并对比。

### PSM 按完整异常段分组

`psm-grouped` 复用 010 的两条原始序列、窗口长度 100、步长 20 和末点标签。它保留 `psm-old` 的假设，将没有人工标注的 `train.csv` 当作正常，缺失值补零。两份 CSV 交界的重复分钟只保留有标注的一份。25 维均值和标准差仅由实际训练窗口计算，再补 3 个零通道。

每条序列分别留出尾部约 20% 做测试。前段按天分组，距异常不足 100 分钟的日界线不切分。固定划分种子 42，根据时长、异常窗口数和事件数选择接近前段 20% 的验证块，所有训练种子共用同一份划分。不同集合间至少隔离 100 分钟。训练、验证和测试各有 6,880、1,610、2,189 个窗口。原始区间、文件哈希和标准化统计见 `data/data_processed_v2/psm-grouped/summary.json`。

该设置用于比较不同事件上的表现。训练和验证块在时间上交错，两个来源的测试段也不构成全局时间留出。历史 010 已使用过这两条原始序列。跨时间评估仍可使用 011 的 `psm-v2`。

```bash
# 仅在尚未生成数据的机器上执行
.venv/bin/python scripts/data-v2/prepare_psm_grouped.py

# 检查三任务配置和文件，不启动训练
.venv/bin/python train.py --dry-run --device cpu --data-root data/data_processed_v2 \
  --tasks cwru-v2 cmapss-v2 psm-grouped --output-mode numeric_expectation \
  --method matrix_tr --compute grouped_uv --layer-routing shared_private
```

## 常用命令示例

在项目根目录下执行（以下均不会自动触发）：

```bash
# 安全自检：仅校验配置与资产存在性，不加载模型、不占 GPU
.venv/bin/python train.py --method matrix_tr --sharing ffn_cross --compute uv --dry-run

# 单次训练示例（显式指定单张 GPU）
.venv/bin/python train.py --method lora16 --gpu 4 --seed 7
.venv/bin/python train.py --method matrix_tr --sharing ffn_cross --compute uv --gpu 4 --seed 7
.venv/bin/python train.py --method matrix_tr --sharing separate --compute dense --gpu 4 --seed 7
.venv/bin/python train.py --method matrix_tr --sharing self_attn_cross --compute grouped_uv --gpu 4 --seed 7
.venv/bin/python train.py --method matrix_tr --sharing attn_cross --compute icr_uv --gpu 4 --seed 7
.venv/bin/python train.py --method block_tr --block-sharing separate --compute direct --gpu 4 --seed 7
.venv/bin/python train.py --method block_tr --block-sharing block_cross --compute uv --gpu 4 --seed 7

# 其他常用开关：
# --tasks cwru cmapss psm --output-mode hybrid --batch-size 64
# --data-root data/full-cmapss --tasks cwru-12k-4 cmapss-full psm-old
# --teacher  (开启 Mean Teacher：decay=0.999, weight=0.1, rampup=500, noise_std=0.01)
# --epochs 100 --patience 10 --seed 42
# --no-early-stopping --epochs 20
# --profile-flops   (可选，仅在训练前统计 PyTorch 支持算子的前反向 FLOPs)

# 独立评估本框架保存的 checkpoint（写入带时间戳子目录，不覆盖原测试结果）
.venv/bin/python evaluate.py --run save/RUN_DIRECTORY --checkpoint best --gpu 4

# 运行全部纯 CPU 单元测试（合成微型数据，不跑正式训练）
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s tests -v
```

每次运行都会生成自动编号和时间戳的目录，标准输出同步写入 `train.log`，并保存配置、完整命令、代码快照、依赖版本、GPU 信息、数据与主干 SHA256、适配器分组与参数清单、采样计数、逐任务验证日志、Top-3 checkpoint 索引、测试预测 CSV 与耗时统计。

Checkpoint **仅保存可训练权重**及 epoch/step/验证指标（不含优化器状态），加载时需配合未改动的预训练主干与相同配置，不支持静默加载旧 `TensorRing` 权重。

耗时统计将“纯训练阶段耗时”（含数据整理、前反向、优化器与日志，并在边界同步 CUDA）与“验证/保存”及“最终测试”分离；显式同时报告实际步数与步均/轮均耗时。

## 各实验批次说明

### 批次 001：四颗种子主对比（`run_four_seed_comparison.py`）

外部队列脚本，复现 043/048 全量训练口径与原始划分清单，在 3 种方法（LoRA16、`ffn_cross` UV、`ffn_cross` Grouped UV）上使用独立 cross-K/V dropout。支持 `.venv/bin/python run_four_seed_comparison.py status` 查看状态，结果汇总于 `save/001_LoRA16_FFNcross_UV_GroupedUV_4seeds/summary.json`。

### 批次 002：子层级 vs Block 级两颗种子对比（`run_sublayer_comparison.py`）

在种子 7 和 3407 上复现批次 001 协议与划分清单，对比 `sublayer_tr` 与 `block_cross`（均使用普通 UV），输出位于 `save/002_SublayerTR_vs_BlockCross_UV_2seeds`。

### 批次 003：近等参预算四颗种子对比（`run_budget_comparison.py`）

对比 `lora1`（alpha=2，总可训练参数 428,545）与 rank-4 `ffn_cross` Grouped UV（443,905），均适配 192 个线性位点，4 颗种子按 GPU 3/4/5/6 轮换顺序串行执行，输出位于 `save/003_LoRA1_vs_FFNcross_GroupedUV_4seeds`。

### 批次 004：可选任务独立 TR 层核（`--task-layer-cores` / `run_task_core_comparison.py`）

`--task-layer-cores` 仅适用于 `matrix_tr` 且默认关闭。输入核、输出核与分组保持共享，每个任务拥有独立层核副本（初始化完全一致且不额外消耗 RNG）；每步仅当前 batch 对应任务的层核参与前向、反向与 AdamW 更新。在 3 任务、rank=4、`ffn_cross` 下增加 6,144 个参数（450,049 vs 443,905）。对比脚本结果保存于 `save/004_TaskLayerCores_vs_Shared_GroupedUV_2seeds`。

### 批次 005：可选层核路由（`--layer-routing` / `run_layer_routing_comparison.py`）

默认 `--layer-routing none` 与原有共享 TR 逐比特一致。对于 `matrix_tr`：

- `--layer-routing shared_private`：在共享层核之外增加带逐层 Sigmoid 门控（初始 0.5）的零初始化任务私有残差层核（T5-base / rank=4 / `ffn_cross` / 3 任务下总可训练参数 453,697）。
- `--layer-routing core_bank`：以共享原型库 + 任务/深度 Softmax 路由替代层核（默认 `--routing-bank-size 0` 为每组按深度设原型，总参数 452,545；`size=8` 为 447,233；`--routing-temperature` 默认 1.0）。

两种模式均支持全部 5 种计算路径，与 `--task-layer-cores` 互斥，独立实现在 `trcore/layer_routing.py`，最终最优 checkpoint 的路由诊断导出至 `routing_weights.json`。`run_layer_routing_comparison.py` 提供 `prepare / run / status / summarize`，结果保存于 `save/005_LayerRouting_SharedPrivate_vs_CoreBank_UV_4seeds`。

### 批次 006：全量 C-MAPSS + 12k CWRU 4 分类五方法四颗种子对比（`run_full_cmapss_comparison.py`）

使用 `data/full-cmapss`（由 `scripts/full-cmapss/prepare_all.py` 生成）上的 3 个任务：`cwru-12k-4`（64 个官方 12k DE + 下采样 Normal 文件，按录制时间前 80%/后 20% 留 840 点隔离带切分）、`cmapss-full`（FD001–FD004 全部 709 台训练引擎 / 707 台测试引擎，按子集分层按引擎留出验证集）与 `psm-old`（历史 PSM 逐字节拷贝）。

在 4 颗种子（7、42、3407、2025）× GPU 3/4/5/6 上按轮换顺序单卡串行对比 5 种方法（保持 `tr-clean-v1` 其余口径一致）：

1. `ffn_cross_grouped_uv`（`matrix_tr`, `ffn_cross`, `grouped_uv`, `tr_rank=4`）
2. `ffn_cross_grouped_uv_teacher`（同上，开启 `--teacher` Mean Teacher：共享冻结主干，独立 EMA 教师模型，先跑教师前向再跑带噪学生前向，验证/保存/测试仅使用学生模型）
3. `lora16`（`lora_alpha=32`）
4. `lora1`（`lora_alpha=2`）
5. `shared_private_uv`（批次 005 方法 A：`matrix_tr`, `ffn_cross`, `uv`, `tr_rank=4`, `--layer-routing shared_private`）

脚本支持 `prepare / run / status / summarize`，立即上卡不等待空闲、单方法容错不中断整卡队列，输出位于 `save/006_FullCMAPSS_5methods_4seeds`。

## 010 组 · A 与 C 的配对实验

010 组从 009 中选取 `shared_private_grouped_uv`、`lora1`、`lora16` 三种适配方法，每种都用 7、42、3407、2025 四个种子分别跑 A 和 C，共 24 次训练、12 对结果。所有任务使用冻结的 T5 原生 `lm_head`。CWRU 与 PSM 沿用 009 的生成和评测流程。两种输出模式只改变 C-MAPSS 路径，保留既有 `hybrid` 和 `text` 供历史实验复现。

| 输出 | 训练 | 推理 |
|---|---|---|
| A · `--output-mode numeric_expectation` | 只输入一个 Decoder 起始符，在 0、5、…、125 的 26 个独立数字 Token 上计算硬标签交叉熵 | 用这 26 个 logits 的 softmax 概率对数值求期望 |
| C · `--output-mode integer_text` | C-MAPSS 使用整数字符串，保留原生序列交叉熵和目标长度 6 | 用最大长度 10 的贪心生成，解析有限数值，无法解析时按 0 计分并报告无效率 |

A 按数值查找词表 ID，按顺序记录在 `group_config.json` 中。每份 009 训练划分恰好覆盖所有 26 档。只有交叉熵的标签使用最近档，RMSE 和 MAE 始终使用原始测试标签，连续预测也不取整。C 的整数约束用于训练标签，推理沿用自由生成。两者的 loss 含义不同，比较时以相同适配方法和种子的测试指标为准。

使用 009 的原始数据和 4 份划分。每轮以三个误差（CWRU 和 PSM 的 1 − F1、C-MAPSS 的 RMSE 除以训练集 RUL 标准差）的均值选模。保留 20 个最优检查点，不早停，100 轮结束后用验证集得分最好的检查点评测测试集。准备时将 24 条命令逐条与 009 中对应的 12 份已运行配置核对，仅允许输出模式、实验名、保存和清单路径、GPU 不同。

```bash
# 在 TR 根目录，prepare 只用于新建批次，已有目录会被保护
.venv/bin/python run_batch010_v2_outputs.py prepare
BATCH="$PWD/save/010_DataV2_NoES100_EqualRel_AC_4seeds"
.venv/bin/python "$BATCH/runtime/run_batch010_v2_outputs.py" run --batch "$BATCH"
# 查询已有批次
.venv/bin/python run_batch010_v2_outputs.py status
.venv/bin/python run_batch010_v2_outputs.py summarize
```

调度器每 30 秒检查，连续 3 次无计算进程、显存占用 ≤ 1024 MiB、空闲显存 ≥ 90000 MiB、利用率 ≤ 5% 即可分配种子。每张卡固定一个种子，最多同时使用 4 张卡。每张卡并行最多 3 次训练，启动间隔至少 25 秒，启动前检查空闲显存 ≥ 26000 MiB。如调度器中断，可在原运行命令末尾加 `--resume`，会跳过已完成项、接管仍在运行的子进程，失败项从头训练。

`scheduler.json` 记录最近一次 GPU 观察，`seed*/queue_status.json` 记录进程及队列。每次训练结束后自动刷新 `comparison.md`、`paired.csv`、`comparison.csv`、`per_seed.csv` 及 `summary.json`。配对差值方向为 A − C，按每种适配方法统计已完成配对的均值和样本标准差。

### 010 补充实验 · 固定 A 输出比较适配器

沿用 010 的 A 输出和 4 个种子，复用已有的 TR rank 4、LoRA1、LoRA16。新增 `shared_private_grouped_uv` 的 rank 2 和 rank 1，各 4 次训练。补充队列位于原目录下的 `A_TR_ranks/`，共 8 个任务。原 24 个任务照常运行，A 的适配器对比只统计 5 × 4 = 20 个任务。原 A/C 配对报告独立保留。

每个种子沿用原 GPU UUID。原队列中该种子的任务全部派发后，补充调度器按 rank 2、rank 1 的顺序补位。新旧队列合计每卡并发上限为 3，遇到原任务等待重试、其他进程占用或显存不足时暂停派发。补充实验使用原始划分文件和训练代码，逐条对照已启动的 rank 4 配置，仅改变 rank、实验名和保存位置。

```bash
# 在项目根目录查询补充队列和 A 的合并报告
.venv/bin/python run_batch010_tr_ranks.py status
.venv/bin/python run_batch010_tr_ranks.py summarize

# 仅在首次追加时准备，要求 010 四个种子的原 TR 已分配 GPU 且保存了配置
BATCH="$PWD/save/010_DataV2_NoES100_EqualRel_AC_4seeds/A_TR_ranks"
.venv/bin/python run_batch010_tr_ranks.py prepare
.venv/bin/python "$BATCH/runtime/run_batch010_tr_ranks.py" run --batch "$BATCH" --resume
```

`A_TR_ranks/comparison.md` 自动汇总各方法的已完成种子、测试指标及相对 LoRA1 的同种子配对差值。`summary.json` 中 `expected_runs` 为 A 对比总数 20，`supplement_expected_runs` 为新增任务数 8。

### 010 补充实验 · 固定 A 输出比较稀疏路由的 K 值

沿用 010 的 `cwru-v2`、`cmapss-v2`、`psm-old` 及各个种子的原划分清单。以相同种子已完成的 A 模式 TR rank 4 为参考，核对全部训练和选模参数。模型改用 `--layer-routing sparse_routing`，通过 `--sparse-top-k` 设置每个任务在编码器和解码器中分别启用 TR 的层数，默认值为 8。每层的原始 T5 计算均保留。

GPU 3、4、5、6 依次运行种子 42、3407、7、2025。每张卡并行比较 K=4、6、8，共 12 次训练。结果位于 `save/010_DataV2_NoES100_EqualRel_AC_4seeds/A_TR_sparse/`。每次测试完成后，`comparison.md` 自动更新同种子下与 Shared-Private TR rank 4、LoRA1、LoRA16 的配对差值。

```bash
.venv/bin/python run_batch010_sparse.py status
.venv/bin/python run_batch010_sparse.py verify
.venv/bin/python run_batch010_sparse.py summarize
```

### 010 补充实验 · TR rank 3 与共享 LSTM

两组复用 010 对应种子的 `validation_manifest.json`，使用 `cwru-v2`、`cmapss-v2`、`psm-old` 联合训练。每组在 3～6 号卡上并行运行种子 7、42、3407、2025，固定 100 轮、关闭早停，使用 `softmax_size` 采样、批大小 64、10% 预热和峰值 0.0003 的线性学习率调度。验证集按 `equal_relative` 选模，保留 20 个检查点，训练结束后测试验证分数最好的模型。

| 补充目录 | GPU 3 / 4 / 5 / 6 对应的种子 | 方法 | 可训练参数 |
|---|---:|---|---:|
| `A_TR_r3` | 7 / 3407 / 42 / 2025 | 复用原 010 的 T5 训练代码和 A 输出，`shared_private_grouped_uv` 只将秩从 4 调到 3 | 264,768 |
| `A_LSTM` | 42 / 3407 / 7 / 2025 | 从头训练的两层单向 LSTM，隐藏维度 188，层间 dropout 0.1 | 454,240 |

LSTM 共享编码器，对最后的隐藏状态分别接 4、26、2 维线性层。与 A 相同，寿命任务在 0、5、…、125 这 26 个候选值上使用硬标签交叉熵和期望解码。两项分类使用交叉熵和最大概率类别。LSTM 不加载 T5 和文本提示，适合与其他方法做完整模型对比。性能分析工具未完整统计 cuDNN 融合 LSTM 的运算量，合并报告省略其 GFLOPs 数据。

每张卡同时运行一份 TR3 和一份 LSTM，与已有任务共享显卡。两个方法各自保留了先启动的种子 7，因此在 3 号和 5 号卡上采用不同的种子。配对以种子编号为准。启动前检查本卡可用显存，TR3 至少需要 26,000 MiB 余量，LSTM 至少需要 4,096 MiB 余量，余量不足时该卡单独等待。只有完成正式测试的种子会写入对比指标。010 目录下的 `A_comparison/` 提供合并报告及更新版 `010_results.xlsx`，原 010 根目录的 Excel 保留为模板。每次任务结束后自动更新本地 `results/` 中的同名目录和去重明细。

```bash
# 查看正在运行的队列
.venv/bin/python run_batch010_extras.py status r3
.venv/bin/python run_batch010_extras.py status lstm

# 在同一环境重新生成汇总，Excel 渲染解释器需安装 openpyxl
PARENT="$PWD/save/010_DataV2_NoES100_EqualRel_AC_4seeds"
export TR_EXCEL_PYTHON="$(command -v python3)"
.venv/bin/python refresh_batch010.py "$PARENT"

# 在尚未创建对应补充目录的 010 上首次准备、启动一组实验
KIND=r3  # 或 lstm
.venv/bin/python run_batch010_extras.py prepare "$KIND" --parent "$PARENT"
.venv/bin/python run_batch010_extras.py run "$KIND" --parent "$PARENT"
```

`run` 使用冻结的补充训练脚本。调度器中断后可在启动命令后增加 `--resume`，接管仍在运行的进程，并重新排入失败的种子。训练进程退出后，该种子从头重跑。

### 010 补充实验 · Shared-Private TR4 消融

`A_TR_shared_only/` 中的 `A__ffn_cross_grouped_uv` 沿用 010 A 的冻结训练代码、T5 权重、四个种子的划分和 100 轮训练协议。以 `A__shared_private_grouped_uv` 为基准，仅将 `--layer-routing` 从 `shared_private` 改为 `none`。保留 `matrix_tr`、`ffn_cross`、`grouped_uv` 和秩 4，关闭 `task_layer_cores`。移除任务私有增量和门控后，可训练参数从 452,928 降至 443,136。比较时按相同种子计算纯共享 TR4 减去 Shared-Private TR4 的测试指标差值。

GPU 3、4、5、6 分别绑定种子 7、2025、3407、42。调度器优先按 GPU 6、4、3、5 的顺序启动，每次间隔至少 25 秒，每张卡连续两次检测到可用显存至少 26,000 MiB 才能派发。每个新增训练进程的 PyTorch 显存分配上限为该卡可见显存的 23.5%。多任务共享显卡时，耗时会受其他进程影响。

```bash
# 已创建队列时只需查看状态
.venv/bin/python -B run_batch010_extras.py status shared_only

# 仅在未创建 A_TR_shared_only 的 010 归档上首次准备并启动
PARENT="$PWD/save/010_DataV2_NoES100_EqualRel_AC_4seeds"
.venv/bin/python -B run_batch010_extras.py prepare shared_only --parent "$PARENT"
.venv/bin/python -Bu "$PARENT/A_TR_shared_only/runtime/run_batch010_extras.py" run shared_only --parent "$PARENT"
```

## 011 组 · 三个 v2 数据集，固定 A 输出比较适配器

011 的 12 个训练任务已中止，原稀疏路由队列已取消。下文保留历史实验方案。稀疏路由的正式对比见 010 补充实验。

011 沿用 010 的 A 模式和四个种子，只替换 PSM 数据。使用冻结 T5 原生输出头，C-MAPSS 沿用 26 个数字 token 的概率期望，CWRU 与 PSM 仍按生成分类。每个种子运行 TR rank 4（`shared_private_grouped_uv`）、LoRA1、LoRA16。每次训练 100 轮，无早停，保留 20 个检查点，按三个验证任务的 `equal_relative` 得分选模。三任务仍按 `softmax_size` 采样，每轮步数随训练样本量调整。

PSM-v2 仅用原始 `test.csv` 及 `test_label.csv`，按时间先切分再滑窗。三个区间均采用左闭右开行号，窗口长度 100，步长 10，起点为区间首行，目标为窗口末分钟的标签。仅用前 52,704 行拟合 25 通道标准化参数，右补三个零通道。训练文件先存训练窗口再存验证窗口，清单按固定边界取样，四个种子共用同一划分。测试指标为每 10 分钟采样的正类 F1，不做异常段回填。这是自定义监督协议，历史实验已使用过该带标签序列。

| 集合 | 原始行号 | 窗口数 | 正例 |
|---|---|---:|---:|
| 训练 | [0, 52704) | 5261 | 1220 |
| 验证 | [52704, 70272) | 1747 | 686 |
| 测试 | [70272, 87841) | 1747 | 532 |

GPU 3、4、5、6 依次绑定种子 42、3407、7、2025。GPU 6 等 010 两个补充任务都结束才派发。每卡最多并行 3 个训练，启动间隔至少 25 秒，每次派发检查空闲显存至少 26,000 MiB。运行目录中保存训练代码、命令、数据划分和与 010 实际配置的校验结果。

```bash
# 首次创建时执行，已有的 010 数据和结果均保留
.venv/bin/python scripts/data-v2/prepare_psm_v2.py
.venv/bin/python run_batch011_v2_adapters.py prepare
BATCH="$PWD/save/011_AllV2_NoES100_EqualRel_A_4seeds"
.venv/bin/python "$BATCH/runtime/run_batch011_v2_adapters.py" run --batch "$BATCH" --resume

# 查询已有实验
.venv/bin/python run_batch011_v2_adapters.py status
.venv/bin/python run_batch011_v2_adapters.py summarize
```

### 011 追加对照 · Sparse Routing TR

四个种子各追加一次 `A__sparse_routing_grouped_uv`。使用共享 TR rank 4，每个任务分别在编码器和解码器的 12 层中选择 8 层。同一个块内的投影使用同一选择，所有原始 T5 层照常执行。训练和评估均跳过未选位置的适配器，只为选中位置构造 U。每次完整前向启用 128 个投影位置（共 192 个），并保留 `ffn_cross` 的跨栈共享。

路由由每个任务的两行分数决定，共 72 个可训练参数，总可训练参数为 443,208。此版本不使用 Shared-Private 的任务私有层核。用独立随机数生成器初始化微小分数，训练时通过直通估计器为选中层传递梯度，替代梯度取自每个栈所有 12 个分数的 `8 × softmax`。前向的选中层系数始终为 1。最优检查点的层选择和原始分数写入各次训练的 `routing_weights.json`，层号从 1 开始。

原 12 个任务和快照保留。追加队列复用各自种子的原划分、GPU 和训练设置，每卡合计最多 3 个训练任务。原任务和重试优先，有空位后单卡独立启动。合并报告在 `A_TR_sparse/comparison.md`，包含四种方法的 16 次训练和相对 LoRA1、Shared-Private TR 的同种子配对差值。项目目录下原 011 的 `status` 和 `summarize` 命令会自动包含已建立的追加队列。

```bash
# 首次追加时执行，已有队列只需查询状态
.venv/bin/python run_batch011_sparse.py prepare
EXTRA="$PWD/save/011_AllV2_NoES100_EqualRel_A_4seeds/A_TR_sparse"
.venv/bin/python -B "$EXTRA/runtime/run_batch011_sparse.py" run --batch "$EXTRA" --resume

# 检查追加任务
.venv/bin/python run_batch011_sparse.py verify
.venv/bin/python run_batch011_sparse.py status
```

## 012 组 · 010 的 A 输出与 TEP 监督故障检测

[Rieth 等人的 Harvard Dataverse 数据](https://doi.org/10.7910/DVN/6C3JR1)包含官方 Training 和 Testing 的正常与故障轨迹。四份 RData 和官方元数据保存在 `data/raw/tep_raw/`。下载脚本按文件核对发布方的大小与 MD5，并记录 SHA-256。处理脚本只读取这四份经校验的 RDX2 文件，逐列提取窗口。

- 任务顺序沿用 010。保留 `cwru-v2` 和 `cmapss-v2`，第三项改成 `tep`。CWRU 和 TEP 通过冻结的 T5 语言头生成类别，TEP 输出 0 代表正常，1 代表故障。C-MAPSS 仍在 26 个数值 token 上做期望解码。
- 用固定种子 42 将官方 Training 的 500 个 simulationRun 编号划成 400 个训练组和 100 个验证组。同号的正常与所有故障仿真只进同一组。官方 Testing 独立生成，编号会复用。四个训练种子共用同一套 TEP 窗口。
- 每 3 分钟采样一次。训练和验证只取第 21～500 点，每个编号有 16 个互不重叠的 30 步时段。测试对每个编号从第 161～560、561～960 点各随机取一个 30 步时段。每个时段各取一个正常窗与一个相同编号、相同时段的故障窗。每 20 个编号轮换分配故障，保持 20 种故障等量。正常与故障独立送入模型，编号、时间、故障类型均不作为特征。
- 用训练窗口内的 52 个过程变量拟合逐列标准化及 PCA，保留 28 维，不做白化。训练、验证、测试分别有 12,800、3,200、2,000 个窗口。三者正负各半，每个故障分别有 320、80、50 个窗口。这个均衡子集评估已知故障注入后的窗口级检出能力，无法反映现场异常发生率、未知故障或检测延迟。
- `data/data_processed_v2/tep/` 中训练文件先放训练窗再放验证窗。测试文件独立。`windows.csv` 中 index 为对应 NPY 文件的零基下标，start 和 end 为从 1 开始且含两端的原始采样点。`transform.npz` 保存 PCA 和归一化参数。`summary.json` 保存分组、计数、文件校验值及重叠检查。
- CPU 预检只读训练与验证数组。正式训练每个种子的三个方法使用相同划分、T5-base、学习率、批量大小、采样规则、100 轮无早停和 equal_relative 选模。TEP 使用正类 F1。测试后额外汇总 20 种故障的召回率和正常窗口误报率。

首次构建时可运行以下命令，已有的数据或实验目录会受到覆盖保护。

```bash
.venv/bin/python -B scripts/data-v2/download_tep.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B scripts/data-v2/prepare_tep.py
.venv/bin/python -B scripts/data-v2/check_tep_cpu.py
.venv/bin/python -B run_batch012_tep.py prepare
```

012 的队列按 GPU 3、4、5、6 依次绑定种子 42、3407、7、2025。每张卡在本卡 010 的 K=4、6、8 全部结束后独立接续，在显存允许时并行 Shared-Private TR rank 4、LoRA1、LoRA16。每次增加任务检查至少 26,000 MiB 可用显存，间隔至少 25 秒。出现显存不足时，调度器降低该卡并发并重试一次。日志、划分清单和自动生成的对比表均在 `save/012_TEP_NoES100_EqualRel_A_4seeds/`。

```bash
.venv/bin/python -B run_batch012_tep.py verify
.venv/bin/python -B run_batch012_tep.py status
.venv/bin/python -B run_batch012_tep.py summarize
```

### 012 延长组

原 012 的三个方法、四个种子共 12 个任务分别接续。每个任务完成 100 轮训练和最终测试后，调度器在同一块 GPU 上启动对应的 50 轮续训。切换时不停止同卡的其他训练，也不等整组结束。每秒检查一次本地完成标记，派发前复查 GPU 编号、UUID 和显存，沿用每卡最多三个 012 任务、26,000 MiB 可用显存和 25 秒启动间隔。

原实验只保留验证集最好的 20 个检查点。续训加载原最终测试所用的验证集最佳权重，校验原始配置、划分、T5 指纹及权重文件摘要。重新建立 AdamW，学习率从 `3e-5` 按步线性降到 0，无预热、无早停。延长组的训练和验证轮次单独记为 1 至 50，采样器使用第 101 至 150 轮的顺序。只在新增的 50 轮中按原验证标准选模，记录独立的测试结果。

所有续训文件写入 `save/012_TEP_Extend50_EqualRel_A_4seeds/`。每次训练的 `initialization.json` 记录原始目录、检查点和 SHA-256。`per_seed.csv` 和 `comparison.md` 汇总续训结果，`source_deltas.csv` 逐种子记录续训减原始的测试差值。

```bash
# 首次准备和启动。运行中的队列只需查询状态。
.venv/bin/python -B run_batch012_extend.py prepare
.venv/bin/python -B run_batch012_extend.py verify
batch="$PWD/save/012_TEP_Extend50_EqualRel_A_4seeds"
.venv/bin/python -Bu "$batch/runtime/run_batch012_extend.py" run --batch "$batch"
.venv/bin/python -B run_batch012_extend.py status
```

## 013 组 · CWRU-v2、C-MAPSS-full 与 TEP

使用 006 的 `cmapss-full`（FD001 至 FD004、30 周期窗口、步长 1、上限 125），保留 012 的 `cwru-v2`、`tep`。准备脚本在 `data/013_full_tep/` 创建三个原始目录的软链接，逐种子校验 006 的发动机分组、训练归一化与数据文件，以及 012 的另外两项划分和 C-MAPSS 测试集哈希。

四个种子均比较 Shared-Private TR4（ffn_cross、grouped_uv）、LoRA1 和 LoRA16。沿用 012 的 A 输出，寿命训练标签包含 0 至 125 的整数，交叉熵目标取最近的 26 个候选值之一（0、5、…、125），期望解码，验证和测试保留原始标签。沿用 softmax_size，按训练集大小重新计算采样概率和每轮步数，各任务抽样训练。

原计划连续训练 150 轮，无早停，学习率 3e-4，按 150 轮总步数的 10% 预热后线性衰减到 0。第 100 轮先把前 100 轮验证最佳检查点复制到单次运行的 `at_100/` 并测试。实际归档以四个种子的百轮测试为主，只有种子 42 完成第 150 轮的额外对照。两次都只按 equal_relative 验证分数选择，分数相同取更早一轮。第 100 轮的学习率仍大于 0。

```bash
# 仅首次准备时执行 prepare
.venv/bin/python -B run_batch013_full.py prepare
.venv/bin/python -B run_batch013_full.py verify
batch="$PWD/save/013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds"
.venv/bin/python -Bu "$batch/runtime/run_batch013_full.py" run --batch "$batch"
# 在其他终端查询
.venv/bin/python -B run_batch013_full.py status
```

调度器发现一张空闲卡就绑定一个种子，最多四卡。初次派发要求无计算进程、显存占用至多 1,024 MiB、可用至少 90,000 MiB、利用率至多 5%。每卡三个方法并行，启动间隔至少 25 秒，追加时检查同卡进程和至少 26,000 MiB 空闲显存。OOM 后降低并发重试一次。批次下的 `at_100/`、`at_150/` 独立汇总两次测试，`comparison.md` 和 `paired_deltas.csv` 按方法及种子比较前后指标。
