"""Batch 012 test results with paired adapter comparisons against LoRA1."""

import csv
import fcntl
from pathlib import Path
from statistics import mean

from run_data_v2_comparison import SUMMARY_LOCK, aggregate, read, result_row, write, write_csv
from trcore.data import digest


BASELINE = "A__lora1"
LABELS = {"A__shared_private_grouped_uv": "TR rank 4", BASELINE: "LoRA1", "A__lora16": "LoRA16"}
METRICS = {
    "cmapss-v2_rmse": "C-MAPSS RMSE ↓",
    "cmapss-v2_mae": "C-MAPSS MAE ↓",
    "cwru-v2_f1": "CWRU 宏 F1 ↑",
    "tep_f1": "TEP 正类 F1 ↑",
    "tep_macro_recall": "TEP 故障平均召回率 ↑",
    "tep_fpr": "TEP 误报率 ↓",
}
FAULTS = range(1, 21)


def _test_faults(plan):
    folder = Path(plan["data_root"]) / "tep"
    metadata = folder / "summary.json"
    windows = folder / "windows.csv"
    if (("tep_summary_sha256" in plan and digest(metadata) != plan["tep_summary_sha256"])
            or digest(windows) != read(metadata)["windows_sha256"]):
        raise ValueError("TEP test window metadata changed")
    faults = {}
    with windows.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                idx = int(row["index"])
                if idx in faults:
                    raise ValueError(f"Repeated TEP test window {idx}")
                faults[idx] = int(row["faultNumber"])
    if set(faults) != set(range(len(faults))) or set(faults.values()) != {0, *FAULTS}:
        raise ValueError("TEP test index must cover normal and all 20 faults")
    return faults


def _diagnostics(row, faults):
    """Join by test index. Only a literal '1' raises an alarm. Retain invalid counts separately."""
    pending = faults.copy()
    counts = {f: dict(seed=row["seed"], method=row["method"], faultNumber=f,
                      windows=0, alarms=0, invalid=0) for f in (0, *FAULTS)}
    path = Path(row["run_dir"]) / "test_outputs/tep_predictions.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        for item in csv.DictReader(stream):
            idx = int(item["sample_index"])
            fault = pending.pop(idx, None)
            if fault is None or float(item["label"]) != int(fault > 0):
                raise ValueError(f"Unmatched TEP prediction or label at {idx} in {path}")
            prediction = item["prediction"].strip()
            counts[fault]["windows"] += 1
            counts[fault]["alarms"] += prediction == "1"
            counts[fault]["invalid"] += prediction not in ("0", "1")
    if pending:
        raise ValueError(f"Missing {len(pending)} TEP predictions in {path}")
    for f, c in counts.items():
        c["alarm_rate"] = c["alarms"] / c["windows"]
        row[f"tep_recall_{f:02d}" if f else "tep_fpr"] = c["alarm_rate"]
    row["tep_macro_recall"] = mean(counts[f]["alarm_rate"] for f in FAULTS)
    return list(counts.values())


def _cell(stats, key):
    if key not in stats:
        return "—"
    sd = stats[key]["sample_sd"]
    return f"{stats[key]['mean']:.4f}" + (f" ± {sd:.4f}" if sd is not None else "")


def _table(methods, stats):
    yield "| 适配器 | 种子 | " + " | ".join(METRICS.values()) + " |"
    yield "|---|---|" + "---:|" * len(METRICS)
    for method in methods:
        values = stats.get(method, {})
        cells = [LABELS[method], ", ".join(map(str, values.get("seeds", []))) or "—"]
        cells.extend(_cell(values, key) for key in METRICS)
        yield "| " + " | ".join(cells) + " |"


def _breakdown(s):
    yield "| TEP 故障编号 | " + " | ".join(LABELS[m] for m in s["methods"]) + " |"
    yield "|---|" + "---:|" * len(s["methods"])
    for f in FAULTS:
        rates = [_cell(s["aggregate"].get(m, {}), f"tep_recall_{f:02d}") for m in s["methods"]]
        yield f"| {f} | " + " | ".join(rates) + " |"


def _markdown(s):
    header = ["# 012 组 · A 输出下的适配器对比", ""]
    changes = []
    if "extension" in s:
        ext = s["extension"]
        header = [
            f"# 012 延长组 · 追加 {ext['epochs']} 轮后的适配器对比", "",
            f"从每个方法和种子在原 {ext['source_epochs']} 轮内的验证集最佳检查点加载权重，重新初始化 AdamW。"
            f"学习率从 {ext['learning_rate']:g} 线性衰减至 0。"
            f"仅在新增的 {ext['epochs']} 轮中按验证分数选模。逐种子表中 source_best_epoch 为原始最佳轮次，"
            "best_epoch 从本次续训第 1 轮起算。", "",
        ]
        changes = [
            "## 相对原始 012 的配对差值", "",
            "同一方法、同一种子的续训测试值减去原始测试值，再按方法汇总。"
            "误差和误报率下降、F1 和召回率上升表示改善。[逐种子差值](source_deltas.csv)", "",
            *_table(s["methods"], s["source_paired_aggregate"]), "",
        ]
    return "\n".join([
        *header,
        f"已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，失败 {s['failed_runs']} 次。"
        "下表仅统计已完成种子的均值 ± 样本标准差。单个种子只显示实测值，F1 范围为 0 至 1。", "",
        *_table(s["methods"], s["aggregate"]), "",
        *changes,
        "## 相对 LoRA1 的配对差值", "",
        "仅使用两种方法都完成的种子。先逐种子计算该方法减去 LoRA1 的差值，再跨种子汇总。"
        "误差和误报率的差值为负、F1 和召回率的差值为正，分别表示该指标更优。", "",
        *_table([m for m in s["methods"] if m != BASELINE], s["paired_aggregate"]), "",
        "## TEP 测试集中各类故障的检出率", "",
        "模型只输出正常或故障。按真实故障编号统计输出 1 的窗口比例，20 类召回率等权平均。"
        "正常窗口中输出 1 的比例为误报率。非法输出单独计数，分母保留全部窗口。"
        "召回率和误报率仅供测试分析，不参与选模。", "",
        *_breakdown(s), "",
        "[逐种子结果](per_seed.csv) · [逐故障计数](tep_faults.csv) · [汇总数据](summary.json)", "",
    ])


def _source_delta(row, ext, faults):
    """Compare with the exact source run used for this seed and adapter."""
    seed, method = row["seed"], row["method"]
    init = read(Path(row["run_dir"]) / "initialization.json")
    source = Path(init["source_run"])
    cfg = read(source / "config.json")
    summary = read(source / "experiment_summary.json")
    best = summary["best_checkpoint"]
    if (source.parent.resolve() != (Path(ext["source_batch"]) / f"seed{seed}").resolve()
            or (cfg["seed"], cfg["name"]) != (seed, method)
            or summary["epochs_completed"] != ext["source_epochs"] or row["epochs"] != ext["epochs"]
            or best != init["source_checkpoint"]):
        raise ValueError(f"Extension source mismatch for seed {seed}, {method}: {source}")
    original = result_row(source, seed, method, row["gpu"])
    _diagnostics(original, faults)
    row.update(source_run=str(source), source_epochs=original["epochs"], source_best_epoch=best["epoch"],
               source_best_step=best["step"], source_checkpoint_sha256=init["sha256"])
    return {"seed": seed, "method": method, **{k: row[k] - original[k] for k in METRICS}}


def _collect(batch):
    plan = read(batch / "group_config.json")
    expected = sum(len(lane["order"]) for lane in plan["seeds"].values())
    rows, failed = [], []
    for seed, lane in plan["seeds"].items():
        state = read(batch / f"seed{seed}/queue_status.json")
        done = {j["method"]: j for j in state["completed"]}
        errors = {j["method"]: j for j in state["failed"]}
        for method in lane["order"]:
            if method in done:
                job = done[method]
                rows.append(result_row(Path(job["run_dir"]), seed, method, job.get("gpu", state.get("gpu")),
                                       gpu_query_errors=job.get("gpu_query_errors", 0)))
            elif method in errors:
                failed.append({"seed": int(seed), "gpu": state.get("gpu"), **errors[method]})

    faults = _test_faults(plan) if rows else {}
    breakdown = [entry for row in rows for entry in _diagnostics(row, faults)]
    extra = {}
    if "extension" in plan:
        deltas = [_source_delta(row, plan["extension"], faults) for row in rows]
        changes = {}
        for method in plan["methods"]:
            pairs = [d for d in deltas if d["method"] == method]
            if pairs:
                changes[method] = dict(aggregate(pairs), seeds=[d["seed"] for d in pairs])
        extra = dict(extension=plan["extension"], source_deltas=deltas, source_paired_aggregate=changes)
    baseline = {r["seed"]: r for r in rows if r["method"] == BASELINE}
    stats, paired = {}, {}
    for method in plan["methods"]:
        runs = [r for r in rows if r["method"] == method]
        if runs:
            stats[method] = dict(aggregate(runs), seeds=[r["seed"] for r in runs])
        if method != BASELINE:
            matched = [r for r in runs if r["seed"] in baseline]
            if matched:
                diffs = [{k: r[k] - baseline[r["seed"]][k] for k in METRICS} for r in matched]
                paired[method] = dict(aggregate(diffs), seeds=[r["seed"] for r in matched])
    return {
        "complete": len(rows) == expected, "finished": len(rows) + len(failed) == expected,
        "expected_runs": expected, "completed_runs": len(rows), "failed_runs": len(failed),
        "methods": plan["methods"], "runs": rows, "failed": failed, "aggregate": stats,
        "tep_faults": breakdown,
        "paired_baseline": BASELINE, "paired_aggregate": paired,
        **extra,
    }


def summarize(batch):
    batch = Path(batch).absolute()
    with SUMMARY_LOCK, (batch / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = _collect(batch)
        write_csv(batch / "per_seed.csv", summary["runs"])
        write_csv(batch / "tep_faults.csv", summary["tep_faults"])
        if "extension" in summary:
            write_csv(batch / "source_deltas.csv", summary["source_deltas"])
        tmp = batch / ".comparison.md.tmp"
        tmp.write_text(_markdown(summary), encoding="utf-8")
        tmp.replace(batch / "comparison.md")
        write(batch / "summary.json", summary)
        return summary
