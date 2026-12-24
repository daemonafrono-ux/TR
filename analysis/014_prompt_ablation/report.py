"""Render an auditable Chinese summary from the seed-paired metrics."""

import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PRIMARY = [
    ("cwru-v4", "f1", "CWRU 宏 F1", 100, -1),
    ("cmapss-v4", "rmse", "C-MAPSS RMSE", 1, 1),
    ("tep-v4", "f1", "TEP 宏 F1", 100, -1),
    ("joint", "relative_error", "综合相对误差", 1, 1),
]
OTHER = [
    ("cwru-v4", "acc", "CWRU 准确率", 1, -1),
    ("tep-v4", "acc", "TEP 准确率", 1, -1),
    ("cmapss-v4", "mae", "C-MAPSS MAE", 1, 1),
    ("cwru-v4", "invalid_pct", "CWRU 无效输出率", 1, 1),
    ("tep-v4", "invalid_pct", "TEP 无效输出率", 1, 1),
]


def render(data):
    lines = [
        "# Batch 014　测试时去掉全部文本提示词",
        "",
        "每个模型均使用原训练中按验证集选出的同一检查点。只在测试时移除固定提示词、EOS 和全部填充位，编码器由 158 个位置缩至 30 个有效时序位置。任务标识、Shared-Private 的任务路由、数据标准化、解码方式与评估口径保持不变。",
        "",
        "## 主要发现",
        "",
        "- CWRU 上 TR4 在四个种子中的降幅都小于 LoRA1。LoRA16 的下降集中在种子 3407 和 42，两者分别损失 29.90 和 24.08 个百分点。",
        "- C-MAPSS 上 LoRA16 的 RMSE 平均增加 0.50 个周期，四个种子的退化量均小于 TR4。TR4 与 LoRA1 的平均变化接近。",
        "- TEP 上三个方法的 Macro-F1 均大幅下降。TR4 的平均降幅比 LoRA1 小 1.02 个百分点，但只有种子 3407 显示这一方向。该优势对种子敏感。TR4 在种子 2025 的无效输出率达 29.33%，在种子 3407 仅 0.12%。",
        "- 去掉文本后，综合相对误差均值以 LoRA16 最低，TR4 与它仅相差 0.0034。四个种子中 LoRA16 有三次误差低于 TR4，均值名次不足以证明稳定领先。",
        "",
        "**读取表格时，退化量为正表示性能变差，负值表示改善。** 分类指标用百分数表示，退化量单位为百分点。回归误差单位为周期。表中为四个种子的均值 ± 样本标准差，退化量先在同一种子内配对计算。",
        "",
    ]
    for title, group in [("主要结果", PRIMARY), ("补充指标", OTHER)]:
        lines += [
            f"## {title}",
            "",
            "| 指标 | 方法 | 原提示词 | 去掉提示词 | 退化量 | 变差种子数 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for task, metric, label, scale, direction in group:
            for x in data["summary"]:
                if (x["task"], x["metric"]) != (task, metric):
                    continue
                k = 4 if task == "joint" else 2

                def show(key):
                    return f'{x[key]*scale:.{k}f} ± {x[key+"_sd"]*scale:.{k}f}'

                delta = f'{x["delta"]*scale*direction:+.{k}f} ± {x["delta_sd"]*scale:.{k}f}'
                lines.append(
                    f'| {label} | {x["method"]} | {show("before")} | {show("after")} | {delta} | {x["worse_seeds"]}/4 |'
                )
        lines.append("")
    lines += [
        "## TR4 与 LoRA 的配对比较",
        "",
        "下表计算同一种子内的 LoRA 退化量减去 TR4 退化量。正数表示 TR4 下降更少。四个种子不足以据此推断所有训练设置中的排名。",
        "",
        "| 指标 | 对照 | 退化量之差 | TR4 下降更少的种子数 |",
        "|---|---|---:|---:|",
    ]
    for task, metric, label, scale, _ in PRIMARY:
        for x in data["contrasts"]:
            if (x["task"], x["metric"]) != (task, metric):
                continue
            k = 4 if task == "joint" else 2
            lines.append(
                f'| {label} | {x["other"]} | {x["other_drop_minus_tr4_drop"]*scale:+.{k}f} ± {x["paired_sd"]*scale:.{k}f} | {x["smaller_TR4_drop_count"]}/4 |'
            )
    lines += [
        "",
        "## 每个检查点的退化量",
        "",
        "| 方法 | 种子 | 最佳轮次 | CWRU F1 | C-MAPSS RMSE | TEP F1 | 综合误差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("TR4", "LoRA1", "LoRA16"):
        for seed in (7, 2025, 3407, 42):
            block = {
                (x["task"], x["metric"]): x
                for x in data["paired"]
                if x["method"] == method and x["seed"] == seed
            }
            epoch = block["joint", "relative_error"]["best_epoch"]
            row = [
                f"{block[t,k]['delta']*scale*d:+.{4 if t=='joint' else 2}f}" for t, k, _, scale, d in PRIMARY
            ]
            lines.append(f"| {method} | {seed} | {epoch} | " + " | ".join(row) + " |")
    lines += [
        "",
        "## 输出变化",
        "",
        "计数以每个种子的测试样本为单位，表中为四个种子的平均条数。无效输出包含空白及合法类别以外的文本，与由对转错可能重叠。",
        "",
        "| 任务 | 方法 | 改变预测 | 由对转错 | 由错转对 | 无效输出（原） | 无效输出（移除后） |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for task in ("cwru-v4", "tep-v4"):
        for method in ("TR4", "LoRA1", "LoRA16"):
            ds = [x for x in data["diagnostics"] if x["task"] == task and x["method"] == method]
            vals = [mean(x[k] for x in ds) for k in ("changed", "correct_to_wrong", "wrong_to_correct")]
            vals.extend(mean(x[k]["invalid"] for x in ds) for k in ("with_prompt", "without_prompt"))
            lines.append(f"| {task} | {method} | " + " | ".join(f"{v:,.2f}" for v in vals) + " |")
    v = data["verification"]
    lines += [
        "",
        "## 复核与解释边界",
        "",
        "- 014 测试集含 3,611 个 CWRU 十分类样本、248 台 C-MAPSS FD004 发动机和 42,000 个 TEP 二十一分类样本。分类沿用原始贪心生成，保留非法预测。RUL 沿用 26 个候选数字词元的期望。全程 FP32，关闭 TF32，评估批量 128。",
        "- 分类任务只执行原生成路径，省略仅计算标签损失的额外前向。综合相对误差为三项的平均值，分类为 1 减宏 F1（0～1），回归为 RMSE 除以该种子训练集 RUL 的总体标准差。",
        f"- 12 份权重均已核对验证最佳索引。原提示词基线取自 014 的逐样本归档，共 {v['rows']:,} 条配对预测，核对索引和标签并复算指标。另使用原提示词复跑每个分类任务首批 128 条及所有 RUL 样本，共 {v['replays']:,} 条。控制检查最大偏差为 {v['max_diff']:.7g}。",
        "- 该结果描述带文本训练的模型突然移除文本时的表现。所有任务仍由程序指定，TR4 仍按任务选择私有参数。由此无法分离语言内容、任务标识及训练与测试输入变化的各自影响，也无法预测从头无提示训练的性能。",
        "- 缩短到 24 个文本位置仍保留有效词元。本实验删除了所有文本位置，两种改动不能等同。",
        "",
        "![三种方法逐种子退化量](014_prompt_drops.png)",
        "",
        "[Excel 明细](014_prompt_ablation.xlsx) · [配对指标 CSV](paired_by_seed.csv) · [逐项复核](verification.csv) · [复现说明](README.md)",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    (HERE / "report.md").write_text(render(json.loads((HERE / "summary.json").read_text())), encoding="utf-8")
