"""Batch 011 test results with paired adapter comparisons against LoRA1."""

import fcntl
from pathlib import Path

from run_data_v2_comparison import SUMMARY_LOCK, aggregate, read, result_row, write, write_csv


BASELINE = "A__lora1"
LABELS = {"A__shared_private_grouped_uv": "TR rank 4", BASELINE: "LoRA1", "A__lora16": "LoRA16"}
METRICS = {
    "cmapss-v2_rmse": "C-MAPSS RMSE ↓",
    "cmapss-v2_mae": "C-MAPSS MAE ↓",
    "cwru-v2_f1": "CWRU 宏 F1 ↑",
    "psm-v2_f1": "PSM-v2 正类 F1 ↑",
}


def _table(methods, stats):
    yield "| 适配器 | 种子 | " + " | ".join(METRICS.values()) + " |"
    yield "|---|---|" + "---:|" * len(METRICS)
    for method in methods:
        values = stats.get(method, {})
        cells = [LABELS[method], ", ".join(map(str, values.get("seeds", []))) or "—"]
        for key in METRICS:
            if key not in values:
                cells.append("—")
                continue
            sd = values[key]["sample_sd"]
            cells.append(f"{values[key]['mean']:.4f}" + (f" ± {sd:.4f}" if sd is not None else ""))
        yield "| " + " | ".join(cells) + " |"


def _markdown(s):
    return "\n".join([
        "# 011 组 · A 输出下的适配器对比", "",
        f"已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，失败 {s['failed_runs']} 次。"
        "下表仅统计已完成种子的均值 ± 样本标准差。单个种子只显示实测值，F1 范围为 0 至 1。", "",
        *_table(s["methods"], s["aggregate"]), "",
        "## 相对 LoRA1 的配对差值", "",
        "仅使用两种方法都完成的种子。先逐种子计算该方法减去 LoRA1 的差值，再跨种子汇总。"
        "误差的差值为负或 F1 的差值为正表示该方法在相应指标上更优。", "",
        *_table([m for m in s["methods"] if m != BASELINE], s["paired_aggregate"]), "",
        "[逐种子结果](per_seed.csv) · [汇总数据](summary.json)", "",
    ])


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
        "paired_baseline": BASELINE, "paired_aggregate": paired,
    }


def summarize(batch):
    batch = Path(batch).absolute()
    with SUMMARY_LOCK, (batch / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = _collect(batch)
        write_csv(batch / "per_seed.csv", summary["runs"])
        tmp = batch / ".comparison.md.tmp"
        tmp.write_text(_markdown(summary), encoding="utf-8")
        tmp.replace(batch / "comparison.md")
        write(batch / "summary.json", summary)
        return summary
