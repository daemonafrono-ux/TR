"""Batch 010 test results, paired on adapter and seed."""

import csv
import fcntl
from pathlib import Path

from run_data_v2_comparison import SUMMARY_LOCK, aggregate, read, result_row, write, write_csv


METRICS = {
    "cmapss-v2_rmse": "C-MAPSS RMSE ↓",
    "cmapss-v2_mae": "C-MAPSS MAE ↓",
    "cmapss-v2_invalid_rate": "RUL 无效率 ↓",
    "cwru-v2_f1": "CWRU 宏 F1 ↑",
    "psm-old_f1": "PSM 正类 F1 ↑",
}
OUTPUTS = ("A", "C", "A_minus_C")
PAIR_COLUMNS = ["method", "seed", *(f"{o}_{m}" for m in METRICS for o in OUTPUTS)]
STATS_COLUMNS = ["method", "metric", "n_pairs",
                 *(f"{o}_{s}" for o in OUTPUTS for s in ("mean", "sample_sd"))]


def _paired(rows, methods, seeds):
    lookup = {(r["method"], r["seed"]): r for r in rows}
    pairs, by_method = [], {}
    for method in dict.fromkeys(m.split("__", 1)[1] for m in methods):
        matched = []
        for seed in seeds:
            a = lookup.get((f"A__{method}", int(seed)))
            c = lookup.get((f"C__{method}", int(seed)))
            if not a or not c:
                continue
            pair = {"method": method, "seed": int(seed)}
            for key in METRICS:
                pair[f"A_{key}"] = a[key]
                pair[f"C_{key}"] = c[key]
                pair[f"A_minus_C_{key}"] = a[key] - c[key]
            matched.append(pair)
        if matched:
            pairs.extend(matched)
            by_method[method] = aggregate(matched)
    return pairs, by_method


def _stats_rows(by_method):
    for method, stats in by_method.items():
        for metric in METRICS:
            row = {"method": method, "metric": metric, "n_pairs": stats["n_seeds"]}
            for output in OUTPUTS:
                row.update({f"{output}_{k}": v for k, v in stats[f"{output}_{metric}"].items()})
            yield row


def _csv(path, columns, rows):
    # Keep the same column names even before the first complete pair.
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _markdown(summary):
    lines = [
        "# 010 组 · A 与 C 的测试集对比",
        "",
        f"已完成 {summary['completed_runs']}/{summary['expected_runs']} 次训练，"
        f"失败 {summary['failed_runs']} 次，可比较 {summary['completed_pairs']}/{summary['expected_pairs']} 对。",
        "",
        "A 用 26 个数字 Token 的概率期望预测剩余寿命，C 以整数文本为目标进行贪心生成。"
        "两者都使用 T5 原生输出头。无法解析为有限数字的 RUL 预测按 0 计分，并计入无效率。",
        "",
        "同一适配方法和随机种子的 A、C 均完成后才纳入下表。差值先按种子计算 A − C，再跨种子统计。"
        "误差和无效率的差值为负时 A 更优，F1 的差值为正时 A 更优。"
        "表中给出均值 ± 样本标准差，只有一对时仅显示实测值。F1 和无效率以 0 至 1 表示。",
        "",
    ]
    if not summary["completed_pairs"]:
        lines.append("尚无完整配对。")
    else:
        lines.extend(["| 适配方法 | 配对数 | 输出 | " + " | ".join(METRICS.values()) + " |",
                      "|---|---:|---|" + "---:|" * len(METRICS)])
        for method, stats in summary["paired_aggregate"].items():
            for output, label in zip(OUTPUTS, ("A", "C", "A − C")):
                cells = [method, str(stats["n_seeds"]), label]
                for key in METRICS:
                    values = stats[f"{output}_{key}"]
                    value = f"{values['mean']:.4f}"
                    if values["sample_sd"] is not None:
                        value += f" ± {values['sample_sd']:.4f}"
                    cells.append(value)
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "[逐对结果](paired.csv) · [配对统计](comparison.csv) · [所有已完成实验](per_seed.csv)"])
    return "\n".join(lines) + "\n"


def summarize(batch):
    """Refresh the 009-compatible summary and the paired test comparisons."""
    batch = Path(batch).absolute()
    with SUMMARY_LOCK, (batch / ".report.lock").open("a") as lock:
        # Scheduler threads and a concurrent manual summary share the same files.
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(batch / "group_config.json")
        rows, failed = [], []
        for seed, lane in plan["seeds"].items():
            state = read(batch / f"seed{seed}/queue_status.json")
            done = {j["method"]: j for j in state.get("completed", [])}
            errors = {j["method"]: j for j in state.get("failed", [])}
            for method in lane["order"]:
                if method in done:
                    job = done[method]
                    rows.append(result_row(Path(job["run_dir"]), seed, method, job.get("gpu", state.get("gpu")),
                                           gpu_query_errors=job.get("gpu_query_errors", 0)))
                elif method in errors:
                    failed.append({"seed": int(seed), "gpu": state.get("gpu"), **errors[method]})

        methods = plan["methods"]
        expected = sum(len(lane["order"]) for lane in plan["seeds"].values())
        pairs, by_method = _paired(rows, methods, plan["seeds"])
        summary = {
            "complete": len(rows) == expected,
            "finished": len(rows) + len(failed) == expected,
            "expected_runs": expected, "completed_runs": len(rows), "failed_runs": len(failed),
            "methods": methods, "runs": rows, "failed": failed,
            "aggregate": {
                method: aggregate(values) for method in methods
                if (values := [row for row in rows if row["method"] == method])
            },
            "expected_pairs": expected // 2, "completed_pairs": len(pairs), "paired_aggregate": by_method,
        }
        write_csv(batch / "per_seed.csv", rows)
        _csv(batch / "paired.csv", PAIR_COLUMNS, pairs)
        _csv(batch / "comparison.csv", STATS_COLUMNS, _stats_rows(by_method))
        md = batch / "comparison.md"
        tmp = batch / ".comparison.md.tmp"
        tmp.write_text(_markdown(summary), encoding="utf-8")
        tmp.replace(md)
        write(batch / "summary.json", summary)
        return summary
