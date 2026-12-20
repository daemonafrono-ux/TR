"""Refresh the extended 010 workbook from completed runs, keeping the original as a template."""

import argparse
import csv
import json
import tempfile
from collections import defaultdict
from io import BytesIO
from itertools import combinations
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
from xml.etree import ElementTree
from zipfile import ZipFile

from openpyxl import load_workbook


SEEDS = (7, 42, 3407, 2025)
SHARED_ONLY = "ffn_cross_grouped_uv"
NAMES = {
    "lora16": "LoRA16", "lora1": "LoRA1",
    "shared_private_grouped_uv": "Shared-Private r4",
    SHARED_ONLY: "纯共享 TR4",
    **{f"shared_private_grouped_uv_r{r}": f"Shared-Private r{r}" for r in (3, 2, 1)},
    **{f"sparse_routing_grouped_uv_k{k}": f"Sparse K{k}" for k in (4, 6, 8)},
    "lstm": "LSTM",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def subsets(outputs, sections):
    rul = read_rows(outputs / "cmapss-v2_predictions.csv")
    cwru = read_rows(outputs / "cwru-v2_predictions.csv")
    for records, expected in ((rul, 707), (cwru, 3899)):
        if [int(r["sample_index"]) for r in records] != list(range(expected)):
            raise ValueError(f"Unexpected test order or sample count in {outputs}")
    errors = [(float(r["label"]) - float(r["prediction"]))**2 for r in rul]
    ends = (0, 100, 359, 459, 707)
    values = {f"FD{i+1}": sqrt(mean(errors[a:b])) for i, (a, b) in enumerate(zip(ends, ends[1:]))}
    hits = defaultdict(list)
    for i, row in enumerate(cwru):
        label = str(int(float(row["label"])))
        correct = row["prediction"].strip() == label
        hits[sections[i]].append(correct)
        hits[label].append(correct)
    values.update({k: 100 * mean(v) for k, v in hits.items()})
    return values


def read_results(parent):
    raw = Path(read_json(parent / "group_config.json")["data_root"])
    sections = [None] * 3899
    for entry in read_json(raw / "cwru-v2/summary.json")["files"]:
        if entry["split"] == "test":
            start, end = entry["output_range"]
            sections[start:end] = [entry["section"]] * (end - start)
    methods = read_json(parent / "A_comparison/summary.json")["methods"]
    results = {name: {} for name in NAMES if f"A__{name}" in methods}
    for row in read_rows(parent / "A_comparison/per_seed.csv"):
        name, seed = row["method"].removeprefix("A__"), int(row["seed"])
        if row["method"] != "A__" + name or name not in results or seed not in SEEDS or seed in results[name]:
            raise ValueError(f"Unexpected or repeated run {row['method']} seed {seed}")
        path = Path(row["run_dir"])
        summary = read_json(path / "experiment_summary.json")
        if summary["status"] != "completed" or summary["epochs_completed"] != 100 or summary["early_stopped"]:
            raise ValueError(f"Incomplete test run {path}")
        val = summary["best_validation_metrics"]
        scale = summary["selection_policy"]["rul_references"]["cmapss-v2"]
        x = {k: float(v) for k, v in row.items() if k not in ("run_dir", "early_stopped", "method") and v}
        if name == "lstm":
            # PyTorch reports only the small output layers for this fused encoder.
            x.pop("supported_fwd_bwd_gflops_per_step", None)
        x.update(directory=path.name, ckpt=len(read_json(path / "checkpoints/index.json")["retained"]),
                 r0=scale, val_c=val["cwru-v2"]["f1"], val_r=val["cmapss-v2"]["rmse"], val_p=val["psm-old"]["f1"])
        x["eq"] = ((1-x["cwru-v2_f1"]) + x["cmapss-v2_rmse"] / scale + (1-x["psm-old_f1"])) / 3
        x.update(subsets(path / "test_outputs", sections))
        results[name][seed] = x
    for rows in results.values():
        for seed, x in rows.items():
            x["dm"] = relative(x, results["lora1"][seed])
    return results


def relative(x, base):
    return mean(direction * (x[key] / base[key] - 1) for key, direction in (
        ("cwru-v2_f1", 1), ("cmapss-v2_rmse", -1), ("psm-old_f1", 1)))


def formatted(values, fmt=".4f"):
    if not values:
        return "—"
    center = format(mean(values), fmt)
    return center if len(values) == 1 else center + " ± " + format(stdev(values), fmt.lstrip("+"))


class Layout:
    """Keep the template's typography, print layout and number formats as the table grows."""
    def __init__(self, sheet):
        self.sheet = sheet
        self.styles = {r: [c._style for c in sheet[r]] for r in range(1, sheet.max_row+1)}
        self.heights = {r: d.height for r, d in sheet.row_dimensions.items()}
        self.width = sheet.max_column
        for region in list(sheet.merged_cells.ranges):
            if region.min_row > 2:
                sheet.unmerge_cells(str(region))
        sheet.delete_rows(3, sheet.max_row-2)
        sheet.row_dimensions.clear()
        for r in (1, 2):
            sheet.row_dimensions[r].height = self.heights[r]
        self.cache = {}

    def row(self, index, source, values):
        self.sheet.row_dimensions[index].height = self.heights.get(source)
        for col, value in enumerate(values, 1):
            cell = self.sheet.cell(index, col)
            cell._style = self.styles[source][col-1]
            if isinstance(value, tuple):
                value, self.cache[cell.coordinate] = value
            cell.value = value

    def band(self, index, source, text):
        self.row(index, source, [text])
        self.sheet.merge_cells(start_row=index, end_row=index, start_column=1, end_column=self.width)

    def highlight(self, start, stats, keys, minimum, style):
        for col, key in enumerate(keys, start):
            values = {r: row[key] for r, row in stats.items()}
            if values:
                best = (min if key in minimum else max)(values.values())
                for r, v in values.items():
                    if isclose(v, best, abs_tol=1e-12):
                        self.sheet.cell(r, col)._style = style


def formula_values(detail, first, rows):
    """Return formulas and their numeric caches, leaving undefined sample SD blank."""
    cells = []
    last = first + len(SEEDS) - 1
    for col, key, sd in (
        ("E", "trainable_parameters", False), ("K", "cwru-v2_f1", True), ("L", "cwru-v2_acc", True),
        ("O", "cmapss-v2_rmse", True), ("P", "cmapss-v2_mae", True), ("R", "psm-old_f1", True),
        ("W", "eq", True), ("F", "epochs", False), ("G", "best_epoch", False),
        ("AA", "peak_allocated_gib", False), ("AB", "supported_fwd_bwd_gflops_per_step", False),
    ):
        addr = f"'{detail}'!{col}{first}:{col}{last}"
        data = [v[key] for v in rows.values() if key in v]
        cells.append((f"=AVERAGE({addr})", mean(data)) if data else None)
        if sd:
            cells.append((f"=STDEV({addr})", stdev(data)) if len(data) > 1 else None)
    return cells


def paired(a, b, runs):
    seeds = [s for s in SEEDS if s in runs[a] and s in runs[b]]
    row = [f"{NAMES[a]} − {NAMES[b]}", ",".join(map(str, seeds)) or "待测试"]
    if not seeds:
        return row + [None] * 10
    observations = [(runs[a][s], runs[b][s]) for s in seeds]
    for k, direction in [("cwru-v2_f1", 1), ("cmapss-v2_rmse", -1), ("cmapss-v2_mae", -1), ("psm-old_f1", 1)]:
        differences = [x[k]-y[k] for x, y in observations]
        row.extend([formatted(differences, "+.4f"), f"{sum(d*direction > 0 for d in differences)}/{len(seeds)}"])
    dm = [relative(x, y) for x, y in observations]
    row.append(f"{mean(dm):+.2%} ({sum(v > 0 for v in dm)}/{len(seeds)})")
    row.append(", ".join(f"{x['cmapss-v2_rmse']-y['cmapss-v2_rmse']:+.2f}" for x, y in observations))
    return row


def write_pairs(layout, runs):
    layout.sheet["A1"] = "Batch 010    同种子配对差值（与 LoRA 基线比较）"
    layout.sheet["L2"] = "逐种子 ΔRMSE（按 B 列顺序）"
    others = [name for name in runs if name not in ("lora1", "lora16")]
    pairs = [(a, b) for b in ("lora1", "lora16") for a in others] + [("lora16", "lora1")]
    for r, (a, b) in enumerate(pairs, 3):
        layout.row(r, 4-r%2, paired(a, b, runs))
    section = 5 + len(pairs)
    layout.band(section, 18, "Batch 010    TR 各方法及 LSTM 基线之间的配对差值")
    layout.row(section + 1, 19, [c.value for c in layout.sheet[2]])
    other_pairs = list(combinations(others, 2))
    for r, (b, a) in enumerate(other_pairs, section + 2):
        layout.row(r, 4-r%2, paired(a, b, runs))
    note = section + 3 + len(other_pairs)
    layout.band(note, 36, "差值为左侧方法减右侧方法，只纳入两侧均已完成的种子。F1 和 Δm% 越高越好，RMSE 与 MAE 越低越好。持平不计胜。")
    layout.band(note + 1, 37, "Δm% 以右侧方法为基线，括号中为胜出种子数。Sparse 的 K 表示编码器和解码器各自启用 TR 的层数。")


def populate(book, runs):
    summary, numeric, detail, sub, pairs = book.worksheets
    cwru_headers, cwru_title, detail_note = [c.value for c in sub[14]], sub["A13"].value, detail["A36"].value
    old_notes = [summary[f"A{i}"].value for i in (14, 16)]
    main, nums, records, groups, diffs = [Layout(s) for s in book]
    count = sum(map(len, runs.values()))
    method_count = len(runs)
    expected = method_count * len(SEEDS)
    book.properties.title = "Batch 010 · TR 和 LoRA 的 A 方式实验与 LSTM 基线"
    book.properties.subject = f"数字期望回归 · {method_count} 种方法 · 4 个随机种子"
    summary["A1"] = f"Batch 010    数字期望回归    已完成 {count}/{expected} 次测试（均值 ± 样本标准差）"
    numeric["A1"] = f"Batch 010    {method_count} 种方法数值汇总（根据逐种子明细计算，仅统计完成项）"
    detail.title = f"逐种子明细_{expected}项"
    detail["A1"] = f"Batch 010    已完成 {count}/{expected} 次测试（100 轮，关闭早停，按三任务等权验证误差选模）"
    summary["O2"] = detail["AB2"] = "已统计GFLOPs/步"
    sub["A1"] = sub["A1"].value.replace("四种子", "已完成种子")
    cwru_offset = method_count + 4
    groups.band(cwru_offset + 1, 13, cwru_title.replace("四种子", "已完成种子"))
    groups.row(cwru_offset + 2, 14, cwru_headers)
    # Strip old winners from the CWRU row templates before comparing all completed methods.
    for row in (16, 18):
        groups.styles[row][3:] = [groups.styles[row][5]] * len(groups.styles[row][3:])
    top = {}
    order = ["cwru-v2_f1", "cwru-v2_acc", "cmapss-v2_rmse", "cmapss-v2_mae", "psm-old_f1", "psm-old_acc", "eq", "dm"]
    rul = ["FD1", "FD2", "FD3", "FD4", "cmapss-v2_rmse"]
    classes = ["normal_baseline", "12k_drive_end", "12k_fan_end", "0", "1", "2", "3", "cwru-v2_acc"]
    for i, (name, rows) in enumerate(runs.items()):
        family = "LoRA 基线" if name.startswith("lora") else "小模型" if name == "lstm" else "TR 系"
        label = family if len(rows) == 4 else f"{family} {len(rows)}/4"
        first = 3 + i*4
        for j, seed in enumerate(SEEDS):
            n = first+j
            x = rows.get(seed)
            values = [family, name, seed]
            if x:
                values += [x["gpu"], x["trainable_parameters"], x["epochs"], x["best_epoch"], x["best_step"], x["steps"], "否"]
                values += [x[f"{task}_{k}"] for task, metrics in (
                    ("cwru-v2", ("f1", "acc", "mcc", "loss")), ("cmapss-v2", ("rmse", "mae", "loss")),
                    ("psm-old", ("f1", "acc", "mcc", "loss"))) for k in metrics]
                values += [x["r0"], (f"=((1-K{n})+(O{n}/V{n})+(1-R{n}))/3", x["eq"]),
                           x["val_c"], x["val_r"], x["val_p"], x["peak_allocated_gib"],
                           x.get("supported_fwd_bwd_gflops_per_step"), x["training_seconds"], x["total_experiment_seconds"], x["directory"]]
            else:
                values += ["待测试"] + [None] * 27
            records.row(n, 3+j%2, values)
        r = i+3
        nums.row(r, 3+i%2, [label, name, *formula_values(detail.title, first, rows)])
        keys = set.intersection(*(set(v) for v in rows.values())) if rows else set()
        avg = {k: mean(v[k] for v in rows.values()) for k in keys - {"directory"}}
        if len(rows) == 4:
            top[r] = avg
        def show(key, spec):
            return formatted([v[key] for v in rows.values()], spec)
        params = avg.get("trainable_parameters")
        prefix = [label, name, params]
        ratio = params / runs["lora16"][7]["trainable_parameters"] if params else None
        cells = [show(key, fmt) for key, fmt in zip(order, (".4f", ".2f", ".4f", ".2f", ".4f", ".2f", ".4f", "+.2%"))]
        if name == "lora1":
            cells[-1] = "0.00%"
        main.row(r, 4 if i < 2 or name == "lstm" else 5 if i == 2 else 6,
                 prefix + [ratio, *cells, show("best_epoch", ".2f"), avg.get("peak_allocated_gib"),
                           avg.get("supported_fwd_bwd_gflops_per_step"), avg.get("ckpt")])
        template = 4 if i < 2 or name == "lstm" else 6
        groups.row(r, template, prefix + [show(k, ".2f") for k in rul])
        groups.row(r + cwru_offset, template+12, prefix + [avg.get(k) for k in classes])
    main.highlight(5, top, order, {"cmapss-v2_rmse", "cmapss-v2_mae", "eq"}, main.styles[3][4])
    groups.highlight(4, top, rul, set(rul), groups.styles[3][3])
    groups.highlight(4, {r + cwru_offset: v for r, v in top.items()}, classes, set(), groups.styles[15][3])
    note = method_count + 4
    main.band(note, 12, "说明")
    notes = ["每项计划运行 7、42、3407、2025 四个种子。未完成的方法标注完成数，统计已完成种子，单一种子只显示实测值。绿色仅比较已完成四个种子的方法。",
             old_notes[0][3:], "Δm% 为相对同种子 LoRA1 的两项 F1 增幅与 RMSE 降幅的等权平均。参数量统计全部可训练权重。",
             old_notes[1][3:], "LSTM 为从头训练的两层共享模型。寿命预测沿用 26 个数值的概率期望，分类采用类别交叉熵。T5 方法沿用冻结的原生输出头。",
             "性能分析器未统计 cuDNN 的融合 LSTM 算子，无法直接比较计算量，因此 LSTM 的 GFLOPs 栏留空。"]
    if SHARED_ONLY in runs:
        notes.append("ffn_cross_grouped_uv 为纯共享 TR4，移除 Shared-Private TR4 的任务私有层核和门控。配对差值页按同一种子计算纯共享组减去 Shared-Private 组。")
    for i, text in enumerate(notes, 1):
        main.band(note + i, 13, f"{i}. {text}")
    records.band(expected + 4, 36, detail_note + "cuDNN 的融合 LSTM 算子未被计入，相关计算量留空。")
    groups.band(cwru_offset * 2, 24, "DE 和 FE 表示记录来源，均读取驱动端通道。绿色标出已完成四个种子的方法中各列最优均值，并列时全部标出。")
    write_pairs(diffs, runs)
    for sheet in book:
        sheet.print_area = sheet.dimensions
    return {2: nums.cache, 3: records.cache}


def save_with_cache(book, caches, target):
    """Preserve both Excel formulas and their current values for read-only viewers."""
    memory = BytesIO()
    book.save(memory)
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    sources = {f"xl/worksheets/sheet{k}.xml": v for k, v in caches.items()}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        with ZipFile(memory) as src, ZipFile(path, "w") as dest:
            for info in src.infolist():
                data = src.read(info)
                if info.filename in sources:
                    tree = ElementTree.fromstring(data)
                    values = sources[info.filename]
                    for cell in tree.iter(ns + "c"):
                        if cell.get("r") in values:
                            cell.find(ns + "v").text = str(values[cell.get("r")])
                    data = ElementTree.tostring(tree, encoding="utf-8")
                dest.writestr(info, data)
        path.replace(target)


def export(parent):
    output = parent / "A_comparison/010_results.xlsx"
    book = load_workbook(parent / "010_results.xlsx")
    caches = populate(book, read_results(parent))
    save_with_cache(book, caches, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    print(export(parser.parse_args().parent))
