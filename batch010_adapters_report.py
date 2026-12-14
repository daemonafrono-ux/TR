"""Batch 010 adapters with output A, including same-seed differences to LoRA1."""

import fcntl
from pathlib import Path

from batch010_report import METRICS
from run_data_v2_comparison import SUMMARY_LOCK, aggregate, read, result_row, write, write_csv


BASELINE = "A__lora1"
LABELS = {
    "A__shared_private_grouped_uv": "TR rank 4",
    "A__shared_private_grouped_uv_r2": "TR rank 2",
    "A__shared_private_grouped_uv_r1": "TR rank 1",
    BASELINE: "LoRA1",
    "A__lora16": "LoRA16",
}


def _table(stats, methods, column):
    lines = ["| 适配器 | " + column + " | " + " | ".join(METRICS.values()) + " |",
             "|---|---|" + "---:|" * len(METRICS)]
    for method in methods:
        values = stats.get(method, {})
        cells = [LABELS[method], ", ".join(map(str, values.get("seeds", []))) or "—"]
        for key in METRICS:
            if key not in values:
                cells.append("—")
                continue
            metric = values[key]
            sd = metric["sample_sd"]
            cells.append(f"{metric['mean']:.4f}" + (f" ± {sd:.4f}" if sd is not None else ""))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _markdown(s):
    lines = [
        "# 010 组 · A 输出下的适配器对比", "",
        f"已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，失败 {s['failed_runs']} 次。"
        f"其中新增的 TR rank 2 和 rank 1 已完成 {s['supplement_completed_runs']}/{s['supplement_expected_runs']} 次。", "",
        "所有 TR 均使用 `shared_private_grouped_uv`。各项显示已完成种子的均值 ± 样本标准差，"
        "仅一个种子时显示实测值。F1 和无效率取值范围为 0 至 1。", "",
        *_table(s["aggregate"], s["methods"], "已完成种子"), "",
        "## 相对 LoRA1 的配对差值", "",
        "每个适配器只使用与 LoRA1 都已完成的种子。先按种子计算该适配器减去 LoRA1 的差值，再求均值。"
        "误差和无效率的负值、F1 的正值表示该适配器更优。", "",
        *_table(s["paired_aggregate"], [m for m in s["methods"] if m != BASELINE], "配对种子"), "",
        "[逐种子结果](per_seed.csv) · [汇总数据](summary.json)",
    ]
    return "\n".join(lines) + "\n"


def _summarize(batch):
    rows, failed = [], []
    expected = supplement_done = supplement_expected = 0
    for root in (batch.parent, batch):
        plan = read(root / "group_config.json")
        for seed, lane in plan["seeds"].items():
            state = read(root / f"seed{seed}/queue_status.json")
            done = {j["method"]: j for j in state["completed"]}
            errors = {j["method"]: j for j in state["failed"]}
            for method in lane["order"]:
                if method not in LABELS:
                    continue
                expected += 1
                if root == batch:
                    supplement_expected += 1
                    supplement_done += int(method in done)
                if method in done:
                    job = done[method]
                    rows.append(result_row(Path(job["run_dir"]), seed, method, job.get("gpu", state.get("gpu")),
                                           gpu_query_errors=job.get("gpu_query_errors", 0)))
                elif method in errors:
                    failed.append({"seed": int(seed), "gpu": state.get("gpu"), **errors[method]})

    stats, paired = {}, {}
    baseline = {r["seed"]: r for r in rows if r["method"] == BASELINE}
    for method in LABELS:
        runs = [r for r in rows if r["method"] == method]
        if runs:
            stats[method] = dict(aggregate(runs), seeds=[r["seed"] for r in runs])
        if method == BASELINE:
            continue
        matched = [r for r in runs if r["seed"] in baseline]
        if matched:
            deltas = [{k: r[k] - baseline[r["seed"]][k] for k in METRICS} for r in matched]
            paired[method] = dict(aggregate(deltas), seeds=[r["seed"] for r in matched])
    return {
        "complete": len(rows) == expected, "finished": len(rows) + len(failed) == expected,
        "expected_runs": expected, "completed_runs": len(rows), "failed_runs": len(failed),
        "supplement_expected_runs": supplement_expected, "supplement_completed_runs": supplement_done,
        "supplement_complete": supplement_done == supplement_expected,
        "methods": list(LABELS), "runs": rows, "failed": failed, "aggregate": stats,
        "paired_aggregate": paired, "paired_baseline": BASELINE,
    }


def summarize(batch):
    """Read both queues without writing to the original 010 experiment."""
    batch = Path(batch).absolute()
    with SUMMARY_LOCK, (batch / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = _summarize(batch)
        write_csv(batch / "per_seed.csv", summary["runs"])
        tmp = batch / ".comparison.md.tmp"
        tmp.write_text(_markdown(summary), encoding="utf-8")
        tmp.replace(batch / "comparison.md")
        write(batch / "summary.json", summary)
        return summary
