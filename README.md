# TR：多任务工业时序自适应实验框架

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

框架固定采用单设备 eager FP32 模式，刻意不暴露混合精度、分布式训练、梯度检查点与 `torch.compile`，以保证各方法对比口径完全一致。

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
- **输入表示**：数值窗口 `[B, T, 28]` 经可训练 `Linear(28, 768)` 映射后拼接在任务提示词嵌入**之前**；文本提示词按旧口径补齐至长度 128。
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
