# 015 组实验

每个种子复用 014 的 CWRU-v4 十分类和 TEP-v4 均衡 21 分类，C-MAPSS 换为 013 的全量 FD001–004，使用四个官方测试子集共 707 台发动机。验证按子集分层留出整台发动机，输入归一化和 RUL 标准差仅用训练引擎。各任务沿用来源组对应种子的窗口、顺序、划分及变换。训练每轮步数按三个训练集大小之和除以 64 向上取整，沿用 softmax_size 采样。

本组使用五种方法和四个种子，共 20 次训练，沿用 014 的冻结训练代码。编码 SP-TR4 已暂缓，015 和 016 的队列与汇总均只包含下表五种方法。各次运行从 T5-base 独立初始化，训练 100 轮，禁用早停。使用 numeric_expectation、equal_relative 和最低综合验证误差选模，同分取较早者。每次训练结束只对该检查点评测一次测试集。测试误差用两个宏 F1 的补数和 RMSE 除以训练 RUL 标准差共三项取平均。

| 适配方法 | 可训练参数 | 设置 |
|---|---:|---|
| SP-TR4 | 452,928 | 014 的共享私有层核，ffn_cross，grouped_uv |
| LoRA1 | 427,776 | 014 的秩 1，alpha 2 |
| LoRA16 | 6,510,336 | 014 的秩 16，alpha 32 |
| 纯共享 TR4 | 443,136 | 仅将 SP-TR4 的 layer_routing 改为 none |
| SP-TR3 | 264,768 | 仅将 SP-TR4 的 tr_rank 改为 3 |

GPU 3、4、5、6 分别对应种子 7、2025、3407、42，按 014 的 UUID 锁定。3、4、5 号卡采用滚动交接，每卡 014 和 015 合计最多并行五个任务。三条 014 仍在训练时先错峰启动 015 的 SP-TR4 与 LoRA1。每条 014 完成测试、进程退出且结果校验通过后，再依次补入 LoRA16、纯共享 TR4、SP-TR3。6 号卡仍在本卡三个 014 训练完成第 100 轮验证时启动首个 015 训练，与最终测试交叠。其余任务在该卡 014 测试通过校验后依次启动。实际共存记录见各 seed 目录内 queue_status.json 的 overlap 字段。调度器不修改 014，不额外启动空载任务。

3、4、5 号卡最多并行五个方法。6 号卡有 czt 的计算进程时，015 最多并行四个方法。调度器在本卡连续两次轮询确认 czt 进程已退出且显存满足要求后才尝试第五路。若进程归属暂时无法核实，等待下一轮复查。若已有任务先结束，剩余方法可以补齐四路。每次启动检查至少 20 GiB 可用显存。并发补位时等待已启动的任务完成全批量前后向分析，至少间隔 25 秒，连续两次轮询满足显存条件再启动。每进程 PyTorch 显存分配上限为整卡容量的 16%。单任务发生 OOM 后按 014 的策略调低本卡并行上限，重试该方法一次。并行程度和外部负载可能变化，耗时仅供记录。

## 运行

在项目根目录使用相同的 Python 环境。prepare 只用于首次建组。已运行的调度器可用 status 查看，异常退出后用 run --resume 接管已有进程，锁防止重复启动。

```bash
BATCH="$PWD/save/015_CWRUv4_FullCMAPSS_TEPv4_NoES100_EqualRel_A_4seeds"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -Bu run_batch015_full.py prepare
.venv/bin/python -B "$BATCH/runtime/scripts/verify_batch015.py" --batch "$BATCH"
.venv/bin/python -Bu "$BATCH/runtime/scripts/smoke_015.py" "$BATCH"
.venv/bin/python -Bu "$BATCH/runtime/run_batch015_full.py" run --batch "$BATCH"
.venv/bin/python -B run_batch015_full.py status
```

调度器依次更新 comparison.md、per_seed.csv、paired_deltas.csv 和 summary.json。四种对照均按同一种子计算 SP-TR4 减去对照方法的差值。

## 与 016 的交接

每张卡的首个 015 任务通过最终测试并退出后，016 的普通 SP-TR4 即可补位。两组合计每卡最多 5 个训练进程。详见 [016 组实验](BATCH016.md)。

## 暂缓的编码方法

编码 SP-TR4 保留在代码中，暂不安排训练。编码 SP-TR4 使用 `--ffn-closure-code stack_sign`。对跨编码器和解码器共享的 `ffn__wi` 和 `ffn__wo`，在输入核与输出核相连的秩维度 c 上乘固定符号。编码器取 (+1, +1, +1, +1)，解码器取 (+1, +1, −1, −1)。Grouped UV 在展平 (a,c) 前对 U 乘符号，V 仍共享。注意力、任务私有核和门控保持不变，符号不参与训练。
