"""Build a seed-paired comparison workbook using the verified summary output."""

from pathlib import Path
import json
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import CellIsRule

HERE = Path(__file__).resolve().parent
TASK = {"cwru-v4": "CWRU", "cmapss-v4": "C-MAPSS", "tep-v4": "TEP", "joint": "三任务"}
ORDER = [
    ("cwru-v4", "f1"),
    ("cmapss-v4", "rmse"),
    ("tep-v4", "f1"),
    ("joint", "relative_error"),
    ("cwru-v4", "acc"),
    ("tep-v4", "acc"),
    ("cmapss-v4", "mae"),
    ("cwru-v4", "invalid_pct"),
    ("tep-v4", "invalid_pct"),
]
MET = {
    "f1": "Macro-F1 ↑",
    "rmse": "RMSE ↓",
    "mae": "MAE ↓",
    "acc": "准确率 ↑",
    "invalid_pct": "无效输出率 ↓",
    "relative_error": "综合相对误差 ↓",
}
M = ["TR4", "LoRA1", "LoRA16"]
NAVY = "183049"
TEAL = "086861"
CLOUD = "EBF1F7"
TEXT = "18374A"
WHITE = "FFFFFF"
DARK = "0E243A"
DIM = "415E75"
COLORS = ["006F68", "475D93", "764B80"]


def fill(c):
    return PatternFill("solid", fgColor=c)


def style(cell, color=TEXT, bold=False, size=11, bg=None, horizontal="left", fmt=None):
    cell.font = Font(name="Microsoft YaHei", size=size, bold=bold, color=color)
    cell.alignment = Alignment(
        vertical="center", horizontal=horizontal, indent=1 if horizontal != "center" else 0
    )
    if bg:
        cell.fill = fill(bg)
    if fmt:
        cell.number_format = fmt


def sheet(book, name, title, note, header, widths):
    s = book.create_sheet(name)
    s.sheet_view.showGridLines = False
    s.sheet_view.zoomScale = 85
    s.sheet_properties.pageSetUpPr.fitToPage = True
    s.page_setup.orientation = "landscape"
    s.page_setup.fitToWidth = 1
    s.page_setup.fitToHeight = 0
    s.print_title_rows = "1:4"
    s.sheet_properties.tabColor = TEAL if len(book.worksheets) == 1 else "527696"
    for c, width in enumerate(widths, 1):
        s.column_dimensions[get_column_letter(c)].width = width
    for i, title_ in enumerate([title, note], 1):
        s.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(header))
        style(
            s.cell(i, 1, title_),
            WHITE if i == 1 else DIM,
            i == 1,
            15 if i == 1 else 10,
            NAVY if i == 1 else CLOUD,
        )
        s.row_dimensions[i].height = 36 if i == 1 else 27
    s.row_dimensions[3].height = 6
    for j, h in enumerate(header, 1):
        style(s.cell(4, j, h), WHITE, True, 10, TEAL, "center")
    s.row_dimensions[4].height = 26
    s.freeze_panes = "D5"
    return s


def add(s, row, group, formats=None):
    i = s.max_row + 1
    for j, value in enumerate(row, 1):
        cell = s.cell(i, j, value)
        numeric = isinstance(value, (float, int))
        method = value if isinstance(value, str) and value in M else None
        style(
            cell,
            COLORS[M.index(method)] if method else TEXT,
            bool(method),
            10,
            "EFF6F9" if group % 2 else WHITE,
            "right" if numeric else "left",
            (formats or {}).get(j),
        )
        if j == 1:
            cell.border = Border(left=Side(style="medium", color="B1C9D9"))
    s.row_dimensions[i].height = 22


def sign_color(s, col):
    letters = get_column_letter(col)
    for test, color, fc in [("greaterThan", "FCECE6", "9E4125"), ("lessThan", "DBF3EB", "006450")]:
        s.conditional_formatting.add(
            f"{letters}5:{letters}{s.max_row}",
            CellIsRule(operator=test, formula=["0"], fill=fill(color), font=Font(color=fc, bold=True)),
        )


def main():
    data = json.loads((HERE / "summary.json").read_text())
    book = Workbook()
    book.remove(book.active)
    book.properties.title = "014 · 仅在测试时去掉文本提示词"
    summary = sheet(
        book,
        "四种子汇总",
        "014    |    仅在测试时去掉提示词，指标变化多少？",
        "四个种子配对平均。退化量为正表示变差，负值表示改善。分类指标以百分数记录，差值单位为百分点。RMSE 和 MAE 的单位为周期。",
        [
            "数据集",
            "指标",
            "方法",
            "原提示词",
            "移除后",
            "退化量",
            "配对差标准差",
            "变差种子数 / 4",
            "原始标准差",
            "移除后标准差",
        ],
        [15, 21, 14, 16, 16, 16, 19, 20, 16, 18],
    )
    pairs = sheet(
        book,
        "逐种子对照",
        "同一检查点    |    四种子配对对照",
        "同一种子、同一最佳轮次、相同样本顺序和任务路由。分类指标单位为 %，退化量单位为百分点。回归误差单位为周期。",
        ["数据集", "指标", "方法", "种子", "最佳轮次", "原提示词", "移除后", "退化量"],
        [16, 23, 15, 15, 16, 19, 19, 17],
    )
    compare = sheet(
        book,
        "退化量之差",
        "TR4 与 LoRA    |    哪一种方法下降得更少？",
        "正值表示 TR4 下降得更少，负值表示对照方法下降得更少。按种子先相减再汇总，四个种子仅作描述性比较。",
        ["数据集", "指标", "对照方法", "对照退化量 − TR4 退化量", "配对差标准差", "TR4 下降更少的种子数 / 4"],
        [18, 23, 17, 31, 23, 34],
    )
    fm = "0.0000"
    signed = '"+0.0000";"-0.0000";"0.0000"'
    for group, (task, metric) in enumerate(ORDER):

        def match(row):
            return row["task"] == task and row["metric"] == metric

        scale = 100 if metric == "f1" else 1
        direction = -1 if metric in ("acc", "f1") else 1
        for r in filter(match, data["summary"]):
            add(
                summary,
                [
                    TASK[task],
                    MET[metric],
                    r["method"],
                    r["before"] * scale,
                    r["after"] * scale,
                    r["delta"] * scale * direction,
                    r["delta_sd"] * scale,
                    r["worse_seeds"],
                    r["before_sd"] * scale,
                    r["after_sd"] * scale,
                ],
                group,
                {4: fm, 5: fm, 6: signed, 7: fm, 9: fm, 10: fm},
            )
        for r in filter(match, data["paired"]):
            add(
                pairs,
                [
                    TASK[task],
                    MET[metric],
                    r["method"],
                    r["seed"],
                    r["best_epoch"],
                    r["before"] * scale,
                    r["after"] * scale,
                    r["delta"] * scale * direction,
                ],
                group * 3 + M.index(r["method"]),
                {6: fm, 7: fm, 8: signed},
            )
        for r in filter(match, data["contrasts"]):
            add(
                compare,
                [
                    TASK[task],
                    MET[metric],
                    r["other"],
                    scale * r["other_drop_minus_tr4_drop"],
                    scale * r["paired_sd"],
                    r["smaller_TR4_drop_count"],
                ],
                group,
                {4: signed, 5: fm},
            )
    sign_color(summary, 6)
    sign_color(pairs, 8)
    diag = sheet(
        book,
        "分类输出",
        "分类    |    错误来自哪些样本？",
        "计数单位为条。非合法输出按原规则计错。无效输出可能和由对转错重叠，不能直接相加。",
        [
            "数据集",
            "方法",
            "种子",
            "样本量",
            "预测改变",
            "由对转错",
            "由错转对",
            "原无效输出",
            "移除后无效输出",
        ],
        [15, 15, 13, 14, 16, 16, 16, 17, 21],
    )
    reg = sheet(
        book,
        "RUL输出",
        "C-MAPSS FD004    |    预测均值与有符号误差",
        "每个模型评估 248 台发动机。偏差为预测值减真实值的均值，正值代表整体偏高。单位均为周期。",
        [
            "方法",
            "种子",
            "最佳轮次",
            "原预测均值",
            "移除后均值",
            "原预测标准差",
            "移除后标准差",
            "原偏差",
            "移除后偏差",
        ],
        [15, 14, 14, 16, 17, 19, 19, 16, 18],
    )
    for r in data["diagnostics"]:
        a, b = r["with_prompt"], r["without_prompt"]
        group = M.index(r["method"])
        if r["task"] == "cmapss-v4":
            add(
                reg,
                [
                    r["method"],
                    r["seed"],
                    r["best_epoch"],
                    a["mean_prediction"],
                    b["mean_prediction"],
                    a["sd_prediction"],
                    b["sd_prediction"],
                    a["bias"],
                    b["bias"],
                ],
                group,
                {k: fm for k in range(4, 10)},
            )
        else:
            add(
                diag,
                [
                    TASK[r["task"]],
                    r["method"],
                    r["seed"],
                    3611 if r["task"] == "cwru-v4" else 42000,
                    r["changed"],
                    r["correct_to_wrong"],
                    r["wrong_to_correct"],
                    a["invalid"],
                    b["invalid"],
                ],
                group,
            )
    for ws in book.worksheets:
        ws.auto_filter.ref = f"A4:{get_column_letter(ws.max_column)}{ws.max_row}"
    dest = HERE / "014_prompt_ablation.xlsx"
    book.save(dest)
    wb = load_workbook(dest, read_only=True)
    assert [ws.max_row - 4 for ws in wb.worksheets] == [27, 108, 18, 24, 12]
    assert abs(wb.worksheets[0]["D5"].value - 90.83) < 0.01
    wb.close()
    print("Verified", dest)


if __name__ == "__main__":
    main()
