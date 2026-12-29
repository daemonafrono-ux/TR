# 016 组实验

016 的前五种方法与 015 按种子一一配对。016 增补 DPCC-SP-TR4、编码 SP-TR4、SP-TR1 和纯共享 TR3，合计九种方法、四个种子、36 次独立训练。各次训练从同一份 T5-base 开始，沿用 015 的 CWRU-v4、C-MAPSS-full、TEP-v4 数据文件。四份训练和验证划分清单从 015 逐字节复制并校验 SHA-256。各方法的三项任务在同一个模型中联合训练。

| 实验设置 | 015 | 016 |
| --- | --- | --- |
| 训练前向与损失 | FP32 | BF16 自动混合精度 |
| Prompt 补齐长度 | 128 | 24 |
| 参数、AdamW 状态、验证和测试 | FP32 | FP32 |

训练在 autocast 作用域外执行反向传播与参数更新。RUL 数值分布的 softmax 和期望使用 FP32，TF32 保持关闭。三条 Prompt 的实际长度依次为 11、17、17 个 token，包含结束符。016 保留完整提示词，超长时直接报错。时序窗口长度、目标长度和标签均未变化。

训练使用 batch 64、验证和测试使用 batch 128，学习率为 0.0003，预热比例 0.1。每个种子沿用对应的 softmax_size 采样概率及步数。训练满 100 轮，保留验证表现最好的 20 份权重。以 equal_relative 综合验证相对误差最低的检查点进行最终测试，同分取较早者。汇总指标与配对比较沿用 015。

## DPCC-SP-TR4

从同种子的 SP-TR4 命令生成训练配置，只改实验名称并启用 `--dpcc`。沿用 192 个适配位置和 452,928 个可训练参数。验证、测试和推理沿用 SP-TR4 的前向过程。每次运行独立初始化，无需读取其他方法的检查点。

- 在第一个训练步前及此后每 64 步，从当前种子的训练折独立抽取 5 个参考批次，各 20 个样本。CWRU 按 0、1、2 HP 各抽一批，每类 2 个样本。C-MAPSS 和 TEP 各均匀抽一批。参考梯度计算关闭 dropout，保留主训练随机数状态。CWRU 的 3 HP 测试数据不参与。
- 对每批的共享参数、对应任务私有层核及门控梯度做联合 L2 归一化，以 0.9 的指数移动平均保留方向。预热期间只更新参考梯度。预热结束后，用实际 AdamW 参数增量与参考梯度的内积估计损失变化。CWRU 同时约束三个源工况，自身训练步还计入私有核及门控变化。其他两个任务只在非自身训练步接受补偿。
- 对每项任务，用私有层核增量抵消预计的损失上升。目标为增量平方范数的一半加上归一化后的正向损失增量平方和，惩罚系数为 1。每项补偿的范数上限为共享更新范数的 10%。补偿只写入已有的私有层核，保留 AdamW 的梯度与动量状态。
- 每 64 个主批次额外处理 100 个参考样本，约为主训练样本处理量的 2.44%。不增加优化器步数。计时包含额外计算，单步 FLOPs 估计仅覆盖主批次。运行目录下的 `dpcc.json` 记录参考刷新、首次补偿、各任务触发及限幅次数。汇总对照组为相同种子的 SP-TR4。

## 每张卡的队列

| GPU | 种子 | 016 训练次数 |
| --- | --- | --- |
| 3 | 7 | 9 |
| 4 | 2025 | 9 |
| 5 | 3407 | 9 |
| 6 | 42 | 9 |

原队列优先启动 SP-TR4、LoRA1、LoRA16、无 SP 的 TR4、SP-TR3，随后补入 DPCC-SP-TR4。015 完成后，再为每个种子并行追加编码 SP-TR4 和 SP-TR1。每个种子固定到原 GPU UUID。新调度器只读 015 和 016 的原队列，等待该卡原方法全部派发，给重试保留位置。

015 未全部完成时，每张卡的 015 和 016 训练进程合计最多 5 个。只有 015 的全组汇总通过 20 次训练并且四个种子队列都已清空，才允许每张卡最多同时运行 6 个 016 任务。已完成的任务正常退出。

沿用 015 的显存保护。每 10 秒检查一次，连续两次确认空闲显存至少 20 GiB、在跑进程已完成初始化，且距离启动至少 25 秒后才补位。GPU 6 有 czt 任务时暂缓第 5 和第 6 个进程。每个进程的 PyTorch 分配上限为显存的 16%。如出现 OOM，降低该种子的并行上限并重试一次，其他失败单独记录。

## 检查和运行

从项目根目录查看当前状态和核对配置。下列命令不会启动训练。

```bash
BATCH="$PWD/save/016_CWRUv4_FullCMAPSS_TEPv4_BF16_P24_NoES100_EqualRel_A_4seeds"
.venv/bin/python -B run_batch016.py status --batch "$BATCH"
.venv/bin/python -B "$BATCH/runtime/run_batch016.py" verify --batch "$BATCH"
```

首次创建时执行以下步骤。准备命令对 20 条命令逐一运行 dry-run，核对 015 五种方法的解析配置，冻结运行代码与划分清单，已有目录会被保留。CPU 检查验证四个种子的划分，并在 seed 42 上用五个模型分别检查三项任务的前向、梯度和验证路径。

```bash
.venv/bin/python -B run_batch016.py prepare --batch "$BATCH"
.venv/bin/python -Bu "$BATCH/runtime/scripts/smoke_016.py" "$BATCH"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -Bu "$BATCH/runtime/run_batch016.py" run --batch "$BATCH"
```

调度器以独占文件锁防止重复启动。调度器退出后，在最后一条命令上增加 `--resume` 可以接管仍存活的进程、核验已结束的任务，并把失败方法重新排队。每次训练结束后自动更新 `comparison.md`、`summary.json` 和配对统计。

015 和 016 同时改变了两个因素。跨组差值可用于评估组合改动，单独归因需要额外的单因素对照。比较耗时还应记录各时段的同卡并行任务数。

## 追加和检查 DPCC

原 016 调度器保持运行。以下命令中的 `BATCH` 沿用上文的绝对路径。`prepare` 仅首次执行，核对四条新增命令和原 SP-TR4 的参数，单独冻结扩展代码与队列。

```bash
.venv/bin/python -B run_batch016_dpcc.py prepare --batch "$BATCH"
.venv/bin/python -B "$BATCH/runtime_dpcc/run_batch016_dpcc.py" verify --batch "$BATCH"
.venv/bin/python -Bu "$BATCH/runtime_dpcc/scripts/smoke_dpcc.py" "$BATCH"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -Bu "$BATCH/runtime_dpcc/run_batch016_dpcc.py" run --batch "$BATCH"
```

通过 `.venv/bin/python -B run_batch016_dpcc.py status --batch "$BATCH"` 查看两组队列。扩展调度器退出后可在其启动命令末尾追加 `--resume` 恢复。训练结果保存在原 `seed*/` 目录，扩展队列状态在 `dpcc/seed*/queue_status.json`。原五方法报告留在 016 根目录。六方法的 `summary.json`、`comparison.md` 和 `per_seed.csv` 保存在 `dpcc/`，其中按相同种子计算 DPCC-SP-TR4 减 SP-TR4 的差值。

## 编码 SP-TR4

编码版从同种子的原 SP-TR4 命令独立初始化，增加 `--ffn-closure-code stack_sign`。跨编码器和解码器共享的 FFN 输入、输出投影使用固定闭环符号。编码器为 (+1,+1,+1,+1)，解码器为 (+1,+1,−1,−1)。注意力分组和 452,928 个可训练参数不变。编码和 DPCC 分别在 SP-TR4 上单独启用。

追加时每卡 016 总并行上限为 5。新调度器仅查询 GPU 3、4、5、6，训练进程只记录分配给它的 GPU。原五、六方法报告保留，七方法总表写入 `stack_sign/comparison.md`，分别给出两种扩展相对原 SP-TR4 的同种子差值。所有训练权重仍在原 `seed*/` 下。

```bash
.venv/bin/python -B run_batch016_coded.py prepare --batch "$BATCH"
.venv/bin/python -B "$BATCH/runtime_stack_sign/run_batch016_coded.py" verify --batch "$BATCH"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -Bu "$BATCH/runtime_stack_sign/run_batch016_coded.py" run --batch "$BATCH"
```

## SP-TR1

仅为 016 增加四个种子，保持 017 的七方法队列。沿用原版 SP-TR4 的训练配置，秩从 4 改为 1，无 DPCC 或固定符号编码。训练、推理和设备日志代码逐字节复用 016 的 GPU 限定版本。可训练参数共 49,728 个，包含 22,272 个时序投影参数。每张卡最多同时运行 6 个 016 训练进程。

八方法报告见 `sp_tr1/comparison.md`，其中包含 SP-TR1 相对于同种子 SP-TR4 的差值。原有报告和任务保持独立。运行目录仍为对应的 `seed*/`。

```bash
.venv/bin/python -B run_batch016_sp_tr1.py prepare --batch "$BATCH"
.venv/bin/python -B "$BATCH/runtime_sp_tr1/run_batch016_sp_tr1.py" verify --batch "$BATCH"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -Bu "$BATCH/runtime_sp_tr1/run_batch016_sp_tr1.py" run --batch "$BATCH"
```

## 纯共享 TR3

在 016 的四个种子上补充秩为 3 的纯共享 TR。每个种子沿用原 SP-TR3 的参数、数据划分和选模规则，关闭任务私有层核与门控（`--layer-routing none`）。准备时同时用纯共享 TR4 的配置把秩改成 3，核对两条路径生成的配置完全相同。可训练参数从 264,768 减至 259,008。

每张卡新增一个独立进程，与同卡仍在运行的 017 任务并行。调度器检查 017 的活动进程、固定 GPU 和显存余量。沿用 016 的启动间隔、显存检查和失败重试策略。不同并行负载会影响训练耗时。

```bash
.venv/bin/python -B run_batch016_tr3.py prepare --batch "$BATCH"
.venv/bin/python -B "$BATCH/runtime_tr3/run_batch016_tr3.py" verify --batch "$BATCH"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -Bu "$BATCH/runtime_tr3/run_batch016_tr3.py" run --batch "$BATCH"
```

首次准备后保留冻结版本。调度器退出时，可给最后一条命令追加 `--resume`。训练输出在原 `seed*/` 目录，补充队列和九方法报告在 `tr3/`。在 `tr3/comparison.md` 和 `tr3/paired_deltas.csv` 中按同种子计算 SP-TR3 减纯共享 TR3 的差值。综合误差差值为负代表 SP-TR3 更好。

## 三任务联合训练的小模型对照

新增 8 种方法，每种训练 4 个种子，共 32 次。每个模型的三项任务共用一个 26 维输出层。CWRU 仅取前 10 维，TEP 仅取前 21 维，两者在训练、验证和推理时都先截取再计算交叉熵或最大值。C-MAPSS 的 26 维对应 0 到 125、间隔 5 的寿命档位，训练时按最近档计算交叉熵，预测使用分布期望，误差按原始连续寿命计算。任务身份来自数据集，训练和推理均已知，不依赖样本标签。共享输出坐标在不同任务上可能对应不同的物理含义。

神经网络从零训练，直接输入 30 × 28 时间序列。每个任务学习一个 28 维向量，在特征提取前加到每个时间步，初始化标准差为 0.02，共 84 个参数。无文本、分词器或额外时间步。下表的参数量包括任务向量与共享输出层。

| 方法 | 主干结构 | 联合训练参数 |
|---|---|---:|
| 1D-CNN | 三层 64 通道卷积，核 5/3/3，BN、GELU、全局平均池化 | 35,694 |
| CNN | 两层无补齐卷积，核 3/3，通道 32/64，展平后接 128 维全连接 | 225,486 |
| LSTM | 单向三层，隐藏维度 64，末层最后隐藏状态 | 92,398 |
| Transformer | 3 层，128 维、8 头、FFN 256，学习位置向量，时间平均池化 | 408,430 |
| IPO-ViT | 卷积嵌入 10 个 patch，4 层，128 维、8 头、FFN 256，CLS 读出 | 601,710 |
| MLP | 840 → 128 → 64 → 32，ReLU | 118,926 |
| Stat-MLP | 168 → 128 → 64，BN、GELU、Dropout | 32,046 |

IPO-ViT 按给定的网络规格实现。两层卷积的通道为 64 和 128，首层保长，第二层卷积核和步长均为 3。CLS 经层归一化与 256 维读出层后进入共享头。Stat-MLP 在各窗口内按通道计算均值、总体标准差、最小值、最大值、均方根和相邻差的绝对值均值。带 BN 的模型在检查点中保留运行统计量。

XGBoost 使用同样的 168 维统计量，拼接 3 维任务独热编码。采用 `xgboost-cpu==3.2.0` 的 `multi_output_tree` 向量叶树，一个模型共享分裂结构。按任务在有效维度上计算 softmax 交叉熵的梯度与对角曲率上界，屏蔽其余维度。每轮用同种子、同轮次的 016 采样器计算样本出现次数，按次数给梯度和曲率加权，生成一棵树。最大深度 6，学习率 0.03，共 100 轮提升。树模型用 CPU，直方图在完整训练折建立，优化步骤与神经网络不同。

七个神经网络沿用 016 的采样器、AdamW、学习率、预热、BF16 训练和 FP32 评估。所有新增方法复用相应种子的划分及寿命标准差，跑满 100 轮，以三任务综合验证误差选出同一轮的模型，再测试一次。T5 有预训练和自然语言提示，分类使用文本生成。小模型使用已知类别范围约束输出。比较结果适合说明整个系统在固定协议下的表现，单看这组结果无法分离预训练、主干或输出机制各自的作用。T5 的可训练参数量不包括冻结的基座，报告中应区分总参数、可训练参数和部署成本。

### 调度与结果

独立目录 `small_models/` 保留冻结代码、配置、每个种子每个方法的权重和日志。原九方法表保留在 `tr3/`。调度器每次任务结束后刷新 `small_models/comparison.md`、`per_seed.csv`、`paired_deltas.csv` 和 `summary.json`。未通过校验的运行单独列出。GPU 3、4、5 最多各 5 个新增神经网络进程，GPU 6 最多 4 个。每次新增前连续两次确认至少 20 GiB 空闲，并检查前一进程已完成初始化和至少 25 秒的启动间隔。首次 OOM 保留记录并降低并行度重试。四个 XGBoost 进程单独在 CPU 上运行。

在 TR 项目根目录可用以下命令查看状态或校验快照。

```bash
.venv/bin/python -B run_batch016_small.py status
.venv/bin/python -B run_batch016_small.py verify
```

首次创建队列使用 `.venv/bin/python -Bu run_batch016_small.py prepare`，已有目录会保留。用 `.venv/bin/python -Bu run_batch016_small.py run` 启动或接管队列，运行中的调度器持有独占锁。重新评估保留的检查点可使用 `evaluate.py --run "$BATCH/small_models/seed7/small_1dcnn" --device cpu`。
