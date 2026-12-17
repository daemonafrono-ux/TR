"""Compare the 010 sparse-routing supplement with the original output-A runs."""

import fcntl
from pathlib import Path

from batch010_report import METRICS
from run_data_v2_comparison import SUMMARY_LOCK, aggregate, read, result_row, write, write_csv


REFERENCES = {"A__shared_private_grouped_uv": "Shared-Private TR（秩 4）",
              "A__lora1": "LoRA1", "A__lora16": "LoRA16"}
SPARSE = {f"A__sparse_routing_grouped_uv_k{k}": f"Sparse TR（K={k}）" for k in (4, 6, 8)}
LABELS = {**REFERENCES, **SPARSE}


def _stats(rows, baseline=None):
    reference = {r["seed"]: r for r in rows if r["method"] == baseline}
    stats = {}
    for method in (SPARSE if baseline else LABELS):
        runs = [r for r in rows if r["method"] == method and (not baseline or r["seed"] in reference)]
        if runs:
            values = [{k: r[k] - reference[r["seed"]][k] for k in METRICS} for r in runs] if baseline else runs
            stats[method] = dict(aggregate(values), seeds=[r["seed"] for r in runs])
    return stats


def _table(stats, methods):
    yield "| 适配器 | 种子 | " + " | ".join(METRICS.values()) + " |"
    yield "|---|---|" + "---:|" * len(METRICS)
    for method, label in methods.items():
        values = stats.get(method, {})
        cells = [label, ", ".join(map(str, values.get("seeds", []))) or "—"]
        for key in METRICS:
            if key not in values:
                cells.append("—")
                continue
            sd = values[key]["sample_sd"]
            cells.append(f"{values[key]['mean']:.4f}" + (f" ± {sd:.4f}" if sd is not None else ""))
        yield "| " + " | ".join(cells) + " |"


def _markdown(s):
    lines = [
        "# 010 组 · A 输出下的稀疏路由对比", "",
        f"稀疏路由已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，失败 {s['failed_runs']} 次。"
        "K 表示编码器和解码器各自启用 TR 的层数。所有方法均使用 psm-old。", "",
        "表中显示已完成种子的均值 ± 样本标准差，单个种子显示实测值。", "",
        *_table(s["aggregate"], LABELS), "",
        "配对差值按同一种子的稀疏路由结果减去对应基线后汇总。误差差值为负或 F1 差值为正时稀疏路由更优。", "",
    ]
    for baseline, label in REFERENCES.items():
        lines.extend([f"## 相对 {label} 的配对差值", "", *_table(s["paired"][baseline], SPARSE), ""])
    return "\n".join([*lines, "[逐种子结果](per_seed.csv) · [汇总数据](summary.json)", ""])


def summarize(batch):
    """Count only supplement jobs for the scheduler. Keep baseline rows separate."""
    batch = Path(batch).absolute()
    with SUMMARY_LOCK, (batch / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(batch / "group_config.json")
        refs = [r for r in read(batch.parent / "summary.json")["runs"] if r["method"] in REFERENCES]
        runs, failed = [], []
        for seed, lane in plan["seeds"].items():
            if set(lane["order"]) != set(SPARSE):
                raise ValueError(f"Unexpected 010 sparse jobs for seed {seed}")
            state = read(batch / f"seed{seed}/queue_status.json")
            for job in state["completed"]:
                runs.append(result_row(Path(job["run_dir"]), seed, job["method"], job.get("gpu", state.get("gpu")),
                                       gpu_query_errors=job.get("gpu_query_errors", 0)))
            failed.extend(dict(job, seed=int(seed)) for job in state["failed"])
        expected = len(SPARSE) * len(plan["seeds"])
        rows = refs + runs
        summary = {
            "complete": len(runs) == expected, "finished": len(runs) + len(failed) == expected,
            "expected_runs": expected, "completed_runs": len(runs), "failed_runs": len(failed),
            "methods": list(SPARSE), "runs": runs, "failed": failed, "reference_runs": refs,
            "aggregate": _stats(rows), "paired": {base: _stats(rows, base) for base in REFERENCES},
        }
        write_csv(batch / "per_seed.csv", rows)
        tmp = batch / ".comparison.md.tmp"
        tmp.write_text(_markdown(summary), encoding="utf-8")
        tmp.replace(batch / "comparison.md")
        write(batch / "summary.json", summary)
        return summary
