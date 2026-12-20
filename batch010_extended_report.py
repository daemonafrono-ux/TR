"""Combine 010 A and the standalone LSTM baseline without changing the source reports."""

import argparse
import fcntl
from pathlib import Path

from batch010_report import METRICS
from run_data_v2_comparison import SUMMARY_LOCK, TASKS, aggregate, read, result_row, write, write_csv
from trcore.data import digest


TR4 = "A__shared_private_grouped_uv"
SHARED_ONLY = "A__ffn_cross_grouped_uv"
TR3, TR2, TR1 = (f"{TR4}_r{rank}" for rank in (3, 2, 1))
BASELINE, LORA16, LSTM = "A__lora1", "A__lora16", "A__lstm"
SPARSE = {f"A__sparse_routing_grouped_uv_k{k}": f"Sparse TR（K={k}）" for k in (4, 6, 8)}
LABELS = {
    TR4: "Shared-Private TR4", SHARED_ONLY: "纯共享 TR4",
    TR3: "TR rank 3", TR2: "TR rank 2", TR1: "TR rank 1",
    **SPARSE, BASELINE: "LoRA1", LORA16: "LoRA16", LSTM: "LSTM（两层）",
}
# Each method has a single owning queue. Earlier combined summaries repeat reference runs.
SOURCES = {
    ".": (TR4, BASELINE, LORA16), "A_TR_ranks": (TR2, TR1),
    "A_TR_sparse": tuple(SPARSE), "A_TR_r3": (TR3,), "A_LSTM": (LSTM,),
    "A_TR_shared_only": (SHARED_ONLY,),
}


def _completed(job, state, seed, split):
    run = Path(job["run_dir"])
    cfg = read(run / "config.json")
    expected = dict(name=job["method"], seed=int(seed), split_seed=int(seed), tasks=list(TASKS),
                    output_mode="numeric_expectation", selection_mode="equal_relative",
                    epochs=100, early_stopping=False)
    if job["method"] == SHARED_ONLY:
        expected.update(method="matrix_tr", sharing="ffn_cross", compute="grouped_uv",
                        tr_rank=4, layer_routing="none", task_layer_cores=False)
    if any(cfg.get(k) != v for k, v in expected.items()) or digest(run / "validation_manifest.json") != split:
        raise ValueError(f"Run differs from the 010 A protocol or split: {run}")
    summary = read(run / "experiment_summary.json")
    if (job.get("returncode", 0) != 0 or summary["status"] != "completed"
            or summary["epochs_completed"] != 100 or summary["early_stopped"]):
        raise ValueError(f"Expected a completed 100-epoch run: {run}")
    row = result_row(run, seed, job["method"], job.get("gpu", state.get("gpu")),
                     gpu_query_errors=job.get("gpu_query_errors", 0))
    if job["method"] == LSTM:
        # The profiler sees the linear heads but misses fused cuDNN recurrent kernels.
        row.pop("supported_fwd_bwd_gflops_per_step", None)
    if not METRICS.keys() <= row.keys():
        raise ValueError(f"Incomplete test metrics: {run}")
    return row


def _paired(runs, baseline):
    deltas = [dict(seed=r["seed"], **{k: r[k] - baseline[r["seed"]][k] for k in METRICS})
              for r in runs if r["seed"] in baseline]
    return deltas, dict(aggregate(deltas), seeds=[r["seed"] for r in deltas])


def _collect(parent):
    seeds = read(parent / "group_config.json")["seeds"]
    rows, failed, pending = [], [], []
    included = list(LABELS)
    for folder, methods in SOURCES.items():
        source = parent / folder
        path = source / "group_config.json"
        # A historical 40-run report stays complete until the ablation is prepared.
        if SHARED_ONLY in methods and not path.is_file():
            included.remove(SHARED_ONLY)
            continue
        lanes = read(path)["seeds"] if path.exists() else {}
        for seed, reference in seeds.items():
            lane = lanes.get(seed, {})
            status = source / f"seed{seed}/queue_status.json"
            state = read(status) if lane and status.exists() else {}
            done = {j["method"]: j for j in state.get("completed", [])}
            errors = {j["method"]: j for j in state.get("failed", [])}
            for method in methods:
                key = dict(seed=int(seed), method=method)
                if method not in lane.get("order", []) or not state:
                    pending.append(dict(key, status="unprepared"))
                elif method in done:
                    rows.append(_completed(done[method], state, seed, reference["split_sha256"]))
                elif method in state.get("active_jobs", {}):
                    pending.append(dict(key, status="running"))
                elif method in errors:
                    failed.append({**errors[method], **key})
                else:
                    pending.append(dict(key, status="queued"))
    expected = len(seeds) * len(included)
    stats, paired = {}, {}
    baseline = {r["seed"]: r for r in rows if r["method"] == BASELINE}
    for method in included:
        runs = [r for r in rows if r["method"] == method]
        if not runs:
            continue
        stats[method] = dict(aggregate(runs), seeds=[r["seed"] for r in runs])
        if method != BASELINE:
            deltas, values = _paired(runs, baseline)
            if deltas:
                paired[method] = values
    summary = dict(complete=len(rows) == expected, finished=not pending, expected_runs=expected,
                   completed_runs=len(rows), failed_runs=len(failed), pending_runs=len(pending),
                   methods=included, runs=rows, failed=failed, pending=pending,
                   aggregate=stats, paired_baseline=BASELINE, paired_aggregate=paired)
    if SHARED_ONLY in included:
        reference = {r["seed"]: r for r in rows if r["method"] == TR4}
        deltas, values = _paired([r for r in rows if r["method"] == SHARED_ONLY], reference)
        summary["shared_only_ablation"] = dict(method=SHARED_ONLY, baseline=TR4,
                                               paired_deltas=deltas, paired_aggregate=values)
    return summary


def _table(stats, methods):
    yield "| 方法 | 种子 | " + " | ".join(METRICS.values()) + " |"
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
    ablation = []
    if SHARED_ONLY in s["methods"]:
        values = s["shared_only_ablation"]["paired_aggregate"]
        ablation = [
            "## 消融对比 · 纯共享 TR4 − Shared-Private TR4", "",
            "两组均采用 ffn_cross 和 Grouped UV。纯共享组移除任务私有层核和门控。"
            "只对双方均已完成的种子逐一相减，再汇总差值。误差和无效率为负、F1 为正表示纯共享组更优。", "",
            *_table({SHARED_ONLY: values}, [SHARED_ONLY]), "",
        ]
    return "\n".join([
        "# 010 组 · A 输出与 LSTM 基线", "",
        f"已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，"
        f"待完成 {s['pending_runs']} 次，失败 {s['failed_runs']} 次。"
        "表中仅纳入完成 100 轮训练及测试的种子，显示均值 ± 样本标准差。"
        "单个种子显示实测值，缺失结果以 — 表示。F1 和无效率范围为 0 至 1。", "",
        "各方法使用相同的 CWRU-v2、C-MAPSS-v2、PSM-old 划分、选模规则和测试指标。"
        "TR 和 LoRA 使用 T5。小模型基线从头训练共享的两层 LSTM，无需 T5。"
        "所有方法均用 26 个候选寿命值的交叉熵训练，并按概率期望预测寿命。"
        "LSTM 对 CWRU 和 PSM 分别采用四分类和二分类交叉熵，按最高概率选类。", "",
        *_table(s["aggregate"], s["methods"]), "",
        *ablation,
        "## 相对 LoRA1 的配对差值", "",
        "只纳入双方都已完成的种子。每个种子先计算该方法减去 LoRA1 的差值，再对差值汇总。"
        "误差和无效率的差值为负、F1 差值为正时，该方法的对应指标更优。", "",
        *_table(s["paired_aggregate"], [m for m in s["methods"] if m != BASELINE]), "",
        "[逐种子结果](per_seed.csv) · [汇总数据与待完成任务](summary.json)", "",
    ])


def summarize(parent):
    """Refresh only A_comparison, including when one of the new queues is still being set up."""
    parent = Path(parent).absolute()
    output = parent / "A_comparison"
    output.mkdir(exist_ok=True)
    with SUMMARY_LOCK, (output / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = _collect(parent)
        write_csv(output / "per_seed.csv", summary["runs"])
        tmp = output / ".comparison.md.tmp"
        tmp.write_text(_markdown(summary), encoding="utf-8")
        tmp.replace(output / "comparison.md")
        write(output / "summary.json", summary)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="Top-level Batch 010 directory")
    args = parser.parse_args()
    summarize(args.parent)
    print((args.parent / "A_comparison/comparison.md").read_text(encoding="utf-8"))
