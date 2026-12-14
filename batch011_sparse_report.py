"""Batch 011 paired results for the original adapters and sparse TR."""

import fcntl
from pathlib import Path

from batch011_report import BASELINE, METRICS, _collect
from run_data_v2_comparison import SUMMARY_LOCK, aggregate, write, write_csv


SHARED = "A__shared_private_grouped_uv"
SPARSE = "A__sparse_routing_grouped_uv"
LABELS = {
    SHARED: "Shared-Private TR（秩 4）",
    BASELINE: "LoRA1",
    "A__lora16": "LoRA16",
    SPARSE: "Sparse Routing TR（秩 4，编码器和解码器各选 8 层）",
}


def _paired(rows, baseline):
    reference = {r["seed"]: r for r in rows if r["method"] == baseline}
    paired = {}
    for method in LABELS:
        if method == baseline:
            continue
        matched = [r for r in rows if r["method"] == method and r["seed"] in reference]
        if matched:
            deltas = [{k: r[k] - reference[r["seed"]][k] for k in METRICS} for r in matched]
            paired[method] = dict(aggregate(deltas), seeds=[r["seed"] for r in matched])
    return paired


def _table(stats, baseline=None):
    yield "| 适配器 | 种子 | " + " | ".join(METRICS.values()) + " |"
    yield "|---|---|" + "---:|" * len(METRICS)
    for method, label in LABELS.items():
        if method == baseline:
            continue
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
    return "\n".join([
        "# 011 组 · A 输出下的四种适配器对比", "",
        f"已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，失败 {s['failed_runs']} 次。"
        f"其中稀疏路由已完成 {s['supplement_completed_runs']}/{s['supplement_expected_runs']} 次。", "",
        "各项显示已完成种子的均值 ± 样本标准差，单个种子仅显示实测值。F1 范围为 0 至 1。", "",
        *_table(s["aggregate"]), "",
        "## 相对 LoRA1 的配对差值", "",
        "两个配对表均只使用双方已完成的种子。先按种子计算该方法减去对应基线的差值，再跨种子汇总。"
        "误差的差值为负或 F1 的差值为正表示该方法在相应指标上更优。", "",
        *_table(s["paired_aggregate"], BASELINE), "",
        "## 相对 Shared-Private TR 的配对差值", "",
        *_table(s["paired_vs_shared_private"], SHARED), "",
        "[逐种子结果](per_seed.csv) · [汇总数据](summary.json)", "",
    ])


def summarize(batch):
    """Read both queues and publish the combined report only in the supplement."""
    batch = Path(batch).absolute()
    with SUMMARY_LOCK, (batch / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original, extra = _collect(batch.parent), _collect(batch)
        if set(original["methods"]) != set(LABELS) - {SPARSE} or extra["methods"] != [SPARSE]:
            raise ValueError("Unexpected 011 adapter methods")
        rows = original["runs"] + extra["runs"]
        summary = {
            "complete": original["complete"] and extra["complete"],
            "finished": original["finished"] and extra["finished"],
            **{key: original[key] + extra[key] for key in ("expected_runs", "completed_runs", "failed_runs")},
            **{f"supplement_{key}": extra[key] for key in (
                "complete", "finished", "expected_runs", "completed_runs", "failed_runs")},
            "methods": list(LABELS), "runs": rows, "failed": original["failed"] + extra["failed"],
            "aggregate": {**original["aggregate"], **extra["aggregate"]},
            "paired_baseline": BASELINE, "paired_aggregate": _paired(rows, BASELINE),
            "paired_vs_shared_private": _paired(rows, SHARED),
        }
        write_csv(batch / "per_seed.csv", rows)
        tmp = batch / ".comparison.md.tmp"
        tmp.write_text(_markdown(summary), encoding="utf-8")
        tmp.replace(batch / "comparison.md")
        write(batch / "summary.json", summary)
        return summary
