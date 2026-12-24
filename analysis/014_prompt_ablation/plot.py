"""Draw a static, per-seed comparison from verified metrics."""

from pathlib import Path
import json
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK = "#17314A"
MUTED = "#4B6378"
COLORS = {"TR4": "#00796E", "LoRA1": "#3F60A3", "LoRA16": "#8A477E"}
LINES = [
    ("cwru-v4", "f1", "CWRU", "宏 F1 降低（百分点）", -100),
    ("cmapss-v4", "rmse", "C-MAPSS", "RMSE 增加（周期）", 1),
    ("tep-v4", "f1", "TEP", "宏 F1 降低（百分点）", -100),
]


def font(size, bold=False):
    name = "Bold" if bold else "Regular"
    return FontProperties(fname=f"/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc", size=size)


def main():
    rows = json.loads((HERE / "summary.json").read_text())["paired"]
    fig = plt.figure(figsize=(13.5, 6.15), facecolor="white", dpi=160)
    fig.text(0.043, 0.887, "测试时去掉提示词，各模型表现下降多少？", fontproperties=font(20, True), color=INK)
    fig.text(
        0.045,
        0.815,
        "Batch 014     /     配对比较同一检查点的两次预测。正值表示变差，负值表示改善。各图横轴刻度不同。",
        fontproperties=font(11),
        color=MUTED,
    )
    for j, (task, metric, title, caption, factor) in enumerate(LINES):
        left = 0.115 + j * 0.315
        ax = fig.add_axes([left, 0.235, 0.198, 0.418])
        fig.text(left - 0.069, 0.706, title, fontproperties=font(14, True), color=INK)
        fig.text(left - 0.069 + 0.093, 0.707, caption, fontproperties=font(10), color=MUTED)
        allvals = [r["delta"] * factor for r in rows if r["task"] == task and r["metric"] == metric]
        lo, hi = min(0, *allvals), max(0, *allvals)
        extent = hi - lo or 1
        ax.set_xlim(lo - 0.07 * extent, hi + 0.07 * extent)
        ax.set_ylim(-0.5, 2.5)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="x", length=0, labelsize=9, pad=5, colors=MUTED)
        ax.grid(axis="x", color="#E3EBF0", lw=0.8, zorder=-3)
        ax.axvline(0, color="#97AABA", lw=1.15, zorder=0)
        for i, (method, color) in enumerate(COLORS.items()):
            y = 2 - i
            vals = [
                r["delta"] * factor
                for r in rows
                if (r["task"], r["metric"], r["method"]) == (task, metric, method)
            ]
            assert len(vals) == 4
            avg = mean(vals)
            ax.text(
                -0.04,
                y,
                method,
                ha="right",
                va="center",
                color=color,
                fontproperties=font(11, True),
                transform=ax.get_yaxis_transform(),
            )
            ax.text(
                1.037,
                y,
                f"{avg:+.2f}",
                ha="left",
                va="center",
                color=color,
                fontproperties=font(10, True),
                transform=ax.get_yaxis_transform(),
            )
            ax.plot([min(vals), max(vals)], [y, y], color=color, lw=2, alpha=0.55, zorder=2)
            ax.scatter(vals, [y] * 4, s=34, facecolor="white", edgecolor=color, lw=1.35, zorder=3)
            ax.scatter([avg], [y], marker="D", s=62, facecolor=color, edgecolor="white", lw=1.1, zorder=4)
    fig.add_artist(
        plt.Line2D([0.045, 0.956], [0.143, 0.143], transform=fig.transFigure, color="#CBDAE5", lw=1)
    )
    fig.text(
        0.046,
        0.07,
        "空心圆为四个种子的结果，菱形与右侧数值为均值。TR4 仍保留任务路由。",
        fontproperties=font(10.5),
        color=MUTED,
    )
    fig.text(
        0.956, 0.07, "种子   7  /  2025  /  3407  /  42", ha="right", fontproperties=font(10.5), color=MUTED
    )
    fig.savefig(HERE / "014_prompt_drops.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
