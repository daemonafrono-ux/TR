"""Report batch 014 from completed queue entries, with same-seed SP minus LoRA deltas."""

import argparse
import fcntl
import math
from pathlib import Path

from run_data_v2_comparison import SUMMARY_LOCK, aggregate, read, result_row, write, write_csv
from trcore.config import V4_TASKS
from trcore.data import digest
from trcore.metrics import selection_score


SP = "A__shared_private_grouped_uv"
BASELINES = ("A__lora1", "A__lora16")
LABELS = {SP: "Shared-Private TR4", BASELINES[0]: "LoRA1", BASELINES[1]: "LoRA16"}
METRICS = {
    "test_relative_error": "综合测试相对误差 ↓",
    "cwru-v4_f1": "CWRU 宏 F1 ↑", "cwru-v4_acc": "CWRU 准确率 (%) ↑",
    "cmapss-v4_rmse": "C-MAPSS RMSE ↓", "cmapss-v4_mae": "C-MAPSS MAE ↓",
    "tep-v4_f1": "TEP 宏 F1 ↑", "tep-v4_acc": "TEP 准确率 (%) ↑",
}


def _row(run, seed, method, gpu, job, plan):
    details = read(run / "experiment_summary.json")
    test = read(run / "test_metrics.json")
    best = details["best_checkpoint"]
    progress = read(run / "progress.json")
    policy = details["selection_policy"]
    metrics = test["tasks"]
    lane = plan["seeds"][seed]
    if (job.get("returncode", 0) != 0 or details["status"] != "completed" or details["early_stopped"]
            or details["epochs_completed"] != 100 or progress["status"] != "completed"
            or progress["epochs_completed"] != 100 or progress["optimizer_steps"] != details["optimizer_steps"]
            or progress["best"] != best or test["checkpoint"] != best or metrics != details["test_metrics"]
            or set(metrics) != set(V4_TASKS) or policy["mode"] != "equal_relative"
            or any(metrics[t]["samples"] != n for t, n in plan.get("test_sizes", {}).items())):
        raise ValueError(f"Inconsistent test or training status in {run}")
    checkpoints = run / "checkpoints"
    if (read(checkpoints / "index.json")["best"] != best
            or not (checkpoints / best["file"]).is_file()):
        raise ValueError(f"Missing or inconsistent validation checkpoint in {run}")
    cfg = read(run / "config.json")
    if (cfg["seed"] != int(seed) or cfg["name"] != method or cfg["tasks"] != list(V4_TASKS)
            or ("split_sha256" in lane and digest(run / "validation_manifest.json") != lane["split_sha256"])):
        raise ValueError(f"Wrong seed, method, tasks or split in {run}")
    records = details["epoch_records"]
    if ([r["epoch"] for r in records] != list(range(1, 101))
            or any(not math.isfinite(r["selection_score"]) for r in records)
            or records[-1]["step"] != details["optimizer_steps"]):
        raise ValueError(f"Incomplete validation history in {run}")
    winner = min(records, key=lambda r: (r["selection_score"], r["step"]))
    if (best["epoch"], best["step"], best["score"]) != (
            winner["epoch"], winner["step"], winner["selection_score"]):
        raise ValueError(f"Checkpoint differs from the validation winner in {run}")
    refs = policy["rul_references"]
    r0 = refs["cmapss-v4"]
    error, _ = selection_score(metrics, mode="equal_relative", rul_references=refs)
    row = result_row(run, seed, method, gpu, gpu_query_errors=job.get("gpu_query_errors", 0),
                     rul_reference=r0, best_validation_error=best["score"], test_relative_error=error)
    if not all(math.isfinite(row[key]) for key in METRICS):
        raise ValueError(f"Nonfinite test result in {run}")
    return row


def _stats(rows, key):
    result = {}
    for name in dict.fromkeys(r[key] for r in rows):
        subset = [r for r in rows if r[key] == name]
        result[name] = dict(aggregate(subset), seeds=[r["seed"] for r in subset])
    return result


def _collect(batch, plan):
    methods = plan["methods"]
    expected = len(methods) * len(plan["seeds"])
    if (plan["epochs"] != 100 or plan["tasks"] != list(V4_TASKS) or methods != list(LABELS)
            or expected != plan["expected_runs"] or expected != 12
            or any(sorted(lane["order"]) != sorted(methods) for lane in plan["seeds"].values())):
        raise ValueError("Expected the 014 plan with four seeds and three V4 methods")
    rows, failed, pairs = [], [], []
    for seed in plan["seeds"]:
        state = read(batch / f"seed{seed}/queue_status.json")
        done = {j["method"]: j for j in state["completed"]}
        errors = {j["method"]: j for j in state["failed"]}
        by_method = {}
        for method in methods:
            if method not in done:
                if method in errors and method not in state["active_jobs"]:
                    failed.append(dict(errors[method], seed=int(seed)))
                continue
            job = done[method]
            gpu = job.get("gpu", state.get("gpu"))
            try:
                row = _row(Path(job["run_dir"]), seed, method, gpu, job, plan)
                if by_method and row["rul_reference"] != next(iter(by_method.values()))["rul_reference"]:
                    raise ValueError(f"Different RUL references for seed {seed}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # Do not interrupt the scheduler or include an unverifiable result in comparisons.
                failed.append(dict(job, seed=int(seed), status="invalid_result", error=str(exc)))
                continue
            rows.append(row)
            by_method[method] = row
        for baseline in BASELINES:
            if SP in by_method and baseline in by_method:
                pairs.append(dict(seed=int(seed), method=SP, baseline=baseline,
                                  **{k: by_method[SP][k] - by_method[baseline][k] for k in METRICS}))
    return dict(complete=len(rows) == expected, finished=len(rows) + len(failed) == expected,
                expected_runs=expected, completed_runs=len(rows), failed_runs=len(failed),
                methods=methods, tasks=plan["tasks"], epochs=100, runs=rows, failed=failed,
                aggregate=_stats(rows, "method"), paired_deltas=pairs, paired_aggregate=_stats(pairs, "baseline"))


def _table(stats, methods, paired=False):
    yield "| 方法 | 种子 | " + " | ".join(METRICS.values()) + " |"
    yield "|---|---|" + "---:|" * len(METRICS)
    for method in methods:
        values = stats.get(method, {})
        label = ("SP − " if paired else "") + LABELS[method]
        cells = [label, ", ".join(map(str, values.get("seeds", []))) or "—"]
        for key in METRICS:
            if key not in values:
                cells.append("—")
                continue
            sd = values[key]["sample_sd"]
            cells.append(f"{values[key]['mean']:.4f}" + (f" ± {sd:.4f}" if sd is not None else ""))
        yield "| " + " | ".join(cells) + " |"


def summarize(batch: Path) -> dict:
    """Publish a serialized snapshot for the scheduler or a standalone refresh."""
    batch = Path(batch).absolute()
    with SUMMARY_LOCK, (batch / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        s = _collect(batch, read(batch / "group_config.json"))
        lines = [
            "# 014 组 · CWRU-v4、C-MAPSS-v4 与 TEP-v4", "",
            f"已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，失败或校验未通过 {s['failed_runs']} 次。"
            "仅汇总训练满 100 轮且测试通过校验的结果。表中显示均值 ± 样本标准差，单个种子显示实测值。", "",
            "每次训练仅按验证集综合相对误差最低的检查点选模，同分时取较早的检查点。"
            "选模后按相同的 equal_relative 规则计算综合测试相对误差。", "",
            "`[(1 − CWRU 宏 F1) + C-MAPSS RMSE / R₀ + (1 − TEP 宏 F1)] / 3`", "",
            "R₀ 为该种子训练集的剩余寿命标准差。CWRU 和 TEP 分别对 10 类和 21 类计算宏 F1，"
            "取值为 0 至 1。准确率按百分数表示。", "",
            *_table(s["aggregate"], s["methods"]), "",
            "## 同种子差值 · Shared-Private TR4（SP）减去 LoRA", "",
            "每组仅对双方已完成的共同种子逐一相减，再汇总差值。误差为负、宏 F1 或准确率为正时，"
            "SP 在对应指标上更好。准确率差值的单位为百分点。", "",
            *_table(s["paired_aggregate"], BASELINES, paired=True), "",
            "[逐种子测试结果](per_seed.csv) · [逐种子差值](paired_deltas.csv) · [汇总与失败详情](summary.json)", "",
        ]
        write_csv(batch / "per_seed.csv", s["runs"])
        write_csv(batch / "paired_deltas.csv", s["paired_deltas"])
        tmp = batch / ".comparison.md.tmp"
        tmp.write_text("\n".join(lines), encoding="utf-8")
        tmp.replace(batch / "comparison.md")
        write(batch / "summary.json", s)
        return s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    summary = summarize(parser.parse_args().batch)
    print(f"Completed {summary['completed_runs']}/{summary['expected_runs']}, failed {summary['failed_runs']}")
