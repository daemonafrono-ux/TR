"""Batch 013. Two validation horizons in the same uninterrupted training run."""

import fcntl
from pathlib import Path

from batch012_report import BASELINE, LABELS, METRICS as TEP_METRICS, _breakdown, _cell, _diagnostics, _test_faults
from run_data_v2_comparison import SUMMARY_LOCK, aggregate, read, result_row, write, write_csv


METRICS = {k.replace("cmapss-v2", "cmapss-full"): v for k, v in TEP_METRICS.items()}
PROTOCOL = (
    "每个方法、每个种子连续训练 150 轮。分别在第 1 至 100 轮和第 1 至 150 轮中按综合验证分数选模，"
    "分数相同取更早的检查点。第 100 轮的测试结果不参与选模或后续训练。"
    "两次测试可能使用同一检查点。"
)
UNITS = "表中仅统计已完成的种子，给出均值 ± 样本标准差。单个种子只显示实测值。F1、召回率和误报率取值范围为 0 至 1。"
DIRECTION = "误差和误报率下降、F1 和召回率上升表示改善。"


def _find_attempt(folder, seed, method, job):
    """Match the specific process. A previous OOM attempt may also have reached epoch 100."""
    if job.get("run_dir"):
        return Path(job["run_dir"])
    if "pid" in job:
        for run in sorted(folder.glob(f"[0-9]*_{method}_seed{seed}_*"), reverse=True):
            device = run / "device.json"
            if device.is_file() and read(device)["pid"] == job["pid"]:
                return run
    return None


def _row(path, seed, method, gpu, job, horizon):
    details = read(path / "experiment_summary.json")
    test = read(path / "test_metrics.json")
    best = details["best_checkpoint"]
    if (details["status"] != "completed" or details["epochs_completed"] != horizon
            or not 1 <= best["epoch"] <= horizon or details["early_stopped"]
            or test["checkpoint"] != best or test["tasks"] != details["test_metrics"]):
        raise ValueError(f"Inconsistent test at epoch {horizon} in {path}")
    if "epoch_records" in details:
        records = details["epoch_records"]
        if [r["epoch"] for r in records] != list(range(1, horizon + 1)):
            raise ValueError(f"Missing validation records in {path}")
        winner = min(records, key=lambda r: (r["selection_score"], r["step"]))
        if (best["epoch"], best["step"], best["score"]) != (
                winner["epoch"], winner["step"], winner["selection_score"]):
            raise ValueError(f"Selected checkpoint differs from the validation winner in {path}")
    return result_row(path, seed, method, gpu, gpu_query_errors=job.get("gpu_query_errors", 0))


def _collect(batch, plan):
    """Read the queue once to avoid pairing different attempts across the two reports."""
    rows, failed = {100: [], 150: []}, {100: [], 150: []}
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        state = read(folder / "queue_status.json")
        done = {j["method"]: j for j in state["completed"]}
        active = state["active_jobs"]
        errors = {j["method"]: j for j in state["failed"]}
        for method in lane["order"]:
            job = done.get(method) or active.get(method) or errors.get(method)
            if not job:
                continue
            gpu = job.get("gpu", state.get("gpu"))
            run = _find_attempt(folder, seed, method, job)
            marker = run / "at_100/progress.json" if run else None
            ready = marker and marker.is_file() and read(marker)["status"] == "completed"
            if ready:
                rows[100].append(_row(run / "at_100", seed, method, gpu, job, 100))
            if method in done:
                if not ready:
                    raise ValueError(f"Missing completed epoch 100 test in {run}")
                rows[150].append(_row(run, seed, method, gpu, job, 150))
            elif method not in active:
                failure = dict(job, seed=int(seed), gpu=gpu)
                failed[150].append(failure)
                if not ready:
                    failed[100].append(failure)
    return rows, failed


def _stats(methods, rows):
    stats = {}
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        if subset:
            stats[method] = dict(aggregate(subset), seeds=[r["seed"] for r in subset])
    return stats


def _delta(row, ref):
    return dict(seed=row["seed"], method=row["method"], **{k: row[k] - ref[k] for k in METRICS})


def _report(plan, rows, failed, faults, horizon):
    expected = sum(len(lane["order"]) for lane in plan["seeds"].values())
    methods = plan["methods"]
    counts = [entry for row in rows for entry in _diagnostics(row, faults)]
    baseline = {r["seed"]: r for r in rows if r["method"] == BASELINE}
    pairs = [_delta(r, baseline[r["seed"]]) for r in rows
             if r["method"] != BASELINE and r["seed"] in baseline]
    return dict(horizon=horizon, expected_runs=expected, completed_runs=len(rows), failed_runs=len(failed),
                complete=len(rows) == expected, finished=len(rows) + len(failed) == expected,
                methods=methods, runs=rows, failed=failed, tep_faults=counts, aggregate=_stats(methods, rows),
                paired_baseline=BASELINE, paired_aggregate=_stats(methods, pairs))


def _table(methods, stats):
    yield "| 适配器 | 种子 | " + " | ".join(METRICS.values()) + " |"
    yield "|---|---|" + "---:|" * len(METRICS)
    for method in methods:
        values = stats.get(method, {})
        cells = [LABELS[method], ", ".join(map(str, values.get("seeds", []))) or "—"]
        cells.extend(_cell(values, k) for k in METRICS)
        yield "| " + " | ".join(cells) + " |"


def _progress(s):
    return f"已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，失败 {s['failed_runs']} 次。"


def _markdown(path, lines):
    tmp = path / ".comparison.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path / "comparison.md")


def _publish(batch, s):
    folder = batch / f"at_{s['horizon']}"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "per_seed.csv", s["runs"])
    write_csv(folder / "tep_faults.csv", s["tep_faults"])
    _markdown(folder, [
        f"# 013 组 · 前 {s['horizon']} 轮验证最佳模型的测试结果", "",
        PROTOCOL, "", _progress(s) + UNITS, "",
        *_table(s["methods"], s["aggregate"]), "",
        "## 相对 LoRA1 的配对差值", "",
        "先在同一种子内用该方法的测试值减去 LoRA1 的测试值，再对完成两种测试的种子求平均。" + DIRECTION, "",
        *_table([m for m in s["methods"] if m != BASELINE], s["paired_aggregate"]), "",
        "## TEP 测试集中各类故障的检出率", "",
        "按真实故障编号统计预测为 1 的窗口比例。20 类故障的召回率等权平均，正常窗口中的报警比例为误报率。"
        "非法输出单独计数，分母保留全部窗口。", "",
        *_breakdown(s), "",
        "[逐种子结果](per_seed.csv) · [故障计数](tep_faults.csv) · [汇总](summary.json) · [两次测试对比](../comparison.md)",
    ])
    write(folder / "summary.json", s)


def summarize(batch):
    """Return the 150-epoch queue status with both reports and within-run paired differences."""
    batch = Path(batch).absolute()
    with SUMMARY_LOCK, (batch / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(batch / "group_config.json")
        rows, failed = _collect(batch, plan)
        faults = _test_faults(plan) if rows[100] else {}
        early, final = [_report(plan, rows[n], failed[n], faults, n) for n in (100, 150)]
        first = {(r["seed"], r["method"]): r for r in early["runs"]}
        changes = []
        for row in final["runs"]:
            before = first[row["seed"], row["method"]]
            changes.append(dict(_delta(row, before), best_epoch_100=before["best_epoch"],
                                best_epoch_150=row["best_epoch"]))
        methods = plan["methods"]
        summary = dict(final, at_100=early, paired_deltas=changes, horizon_aggregate=_stats(methods, changes))
        _publish(batch, early)
        _publish(batch, final)
        write_csv(batch / "paired_deltas.csv", changes)
        _markdown(batch, [
            "# 013 组 · CWRU-v2、C-MAPSS-full 与 TEP", "",
            PROTOCOL, "", UNITS, "",
            "## [前 100 轮验证最佳模型](at_100/comparison.md)", "", _progress(early), "",
            *_table(methods, early["aggregate"]), "",
            "## [前 150 轮验证最佳模型](at_150/comparison.md)", "", _progress(final), "",
            *_table(methods, final["aggregate"]), "",
            "## 同一次训练的两次测试差值", "",
            "只统计同一方法、同一种子已完成两次测试的结果，按前 150 轮减前 100 轮计算。" + DIRECTION, "",
            *_table(methods, summary["horizon_aggregate"]), "",
            "[逐种子差值与最佳轮次](paired_deltas.csv) · [汇总](summary.json)",
        ])
        write(batch / "summary.json", summary)
        return summary
