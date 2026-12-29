"""Report verified 015 tests, including the paired coded SP-TR4 vs. SP-TR4 experiment."""

import argparse
import fcntl
import math
from pathlib import Path
from typing import NamedTuple

from run_data_v2_comparison import SUMMARY_LOCK, aggregate, read, result_row, write, write_csv
from trcore.data import digest
from trcore.metrics import selection_score


TASKS = ("cwru-v4", "cmapss-full", "tep-v4")
TEST_SIZES = {"cwru-v4": 3611, "cmapss-full": 707, "tep-v4": 42000}
SP, L1, L16, SHARED, R3, CODED = METHODS = (
    "A__shared_private_grouped_uv", "A__lora1", "A__lora16",
    "A__ffn_cross_grouped_uv", "A__shared_private_grouped_uv_r3",
    "A__shared_private_grouped_uv_coded",
)
LEGACY_METHODS = METHODS[:-1]
R1 = "A__shared_private_grouped_uv_r1"
SHARED_R3 = "A__ffn_cross_grouped_uv_r3"
BASELINES = LEGACY_METHODS[1:]
# Keep the four original comparisons and add the contrasts declared by each supplement.
BASE_PAIRS = tuple((SP, baseline) for baseline in BASELINES)
LABELS = {SP: "Shared-Private TR4", L1: "LoRA1", L16: "LoRA16",
          SHARED: "纯共享 TR4", R3: "Shared-Private TR3", CODED: "编码 SP-TR4"}
# T5-base with the common time-series projection and frozen numeric output head.
TRAINABLE_PARAMS = {SP: 452928, L1: 427776, L16: 6510336, SHARED: 443136, R3: 264768, CODED: 452928,
                    R1: 49728, SHARED_R3: 259008}
METRICS = {
    "test_relative_error": "综合测试相对误差 ↓",
    "cwru-v4_f1": "CWRU 宏 F1 ↑", "cwru-v4_acc": "CWRU 准确率 (%) ↑",
    "cmapss-full_rmse": "C-MAPSS RMSE ↓", "cmapss-full_mae": "C-MAPSS MAE ↓",
    "tep-v4_f1": "TEP 宏 F1 ↑", "tep-v4_acc": "TEP 准确率 (%) ↑",
}


class SPVariant(NamedTuple):
    method: str
    label: str
    description: str
    adapter: str = SP
    ablation_of: str | None = None

    @property
    def pair(self):
        if self.ablation_of:
            return self.ablation_of, self.method
        return self.method, SP


CODING = SPVariant(CODED, LABELS[CODED], "编码版只在跨编码器和解码器共享的 FFN 中使用固定的闭合符号编码。", CODED)


def _check_method(cfg, method, count):
    if method in (L1, L16):
        rank = 1 if method == L1 else 16
        expected = dict(method=f"lora{rank}", lora_rank=rank, lora_alpha=2 * rank)
    else:
        expected = dict(method="matrix_tr", sharing="ffn_cross", compute="grouped_uv",
                        tr_rank={R1: 1, R3: 3, SHARED_R3: 3}.get(method, 4), task_layer_cores=False,
                        layer_routing="none" if method in (SHARED, SHARED_R3) else "shared_private")
    if (cfg.get("ffn_closure_code", "none") != ("stack_sign" if method == CODED else "none")
            or count != TRAINABLE_PARAMS[method] or any(cfg[k] != v for k, v in expected.items())):
        raise ValueError(f"Unexpected adapter or trainable parameter count for {method}")


def _row(run, seed, method, gpu, job, plan, check_run=None, adapter=None):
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
            or set(metrics) != set(TASKS) or policy["mode"] != "equal_relative"
            or any(metrics[t]["samples"] != n for t, n in TEST_SIZES.items())):
        raise ValueError(f"Inconsistent test or training status in {run}")
    checkpoints = run / "checkpoints"
    if (read(checkpoints / "index.json")["best"] != best
            or not (checkpoints / best["file"]).is_file()):
        raise ValueError(f"Missing or inconsistent validation checkpoint in {run}")
    cfg = read(run / "config.json")
    if check_run is not None:
        check_run(run, cfg)
    _check_method(cfg, adapter or method, details["trainable_parameters"])
    if (cfg["seed"] != int(seed) or cfg["split_seed"] != int(seed) or cfg["name"] != method
            or cfg["tasks"] != list(TASKS) or cfg["output_mode"] != "numeric_expectation"
            or digest(run / "validation_manifest.json") != lane["split_sha256"]):
        raise ValueError(f"Wrong seed, method, tasks or split in {run}")
    records = details["epoch_records"]
    if ([r["epoch"] for r in records] != list(range(1, 101))
            or any(not math.isfinite(r["selection_score"]) for r in records)
            or any(r["step"] != r["epoch"] * lane["steps_per_epoch"] for r in records)
            or records[-1]["step"] != details["optimizer_steps"]):
        raise ValueError(f"Incomplete validation history in {run}")
    winner = min(records, key=lambda r: (r["selection_score"], r["step"]))
    if (best["epoch"], best["step"], best["score"]) != (
            winner["epoch"], winner["step"], winner["selection_score"]):
        raise ValueError(f"Checkpoint differs from the validation winner in {run}")
    refs = policy["rul_references"]
    r0 = refs["cmapss-full"]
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


def _queue_state(batch, seed, supplements):
    rel = f"seed{seed}/queue_status.json"
    state = read(batch / rel)
    # Keep the running five-method scheduler's state and report untouched.
    # Each supplemental queue owns only its variant jobs, including retries.
    for variant, folder in supplements.items():
        if folder == batch:
            continue
        extra = read(folder / rel) if (folder / rel).is_file() else {}
        name = variant.method
        for key in ("completed", "failed"):
            state[key] = ([j for j in state[key] if j["method"] != name]
                          + [j for j in extra.get(key, []) if j["method"] == name])
        state["active_jobs"].pop(name, None)
        if name in extra.get("active_jobs", {}):
            state["active_jobs"][name] = extra["active_jobs"][name]
    return state


def _variant_key(variant, variants):
    # Preserve the single-variant JSON layout. With two variants both would
    # otherwise use the same SP key and pool deltas from different methods.
    return variant.pair[1] if len(variants) == 1 else variant.method


def _collect(batch, plan, supplements=None, *, check_run=None):
    supplements = supplements or {}
    variants = tuple(supplements) or (CODING,)
    adapters = {v.method: v.adapter for v in variants}
    comparisons = (*BASE_PAIRS, *(v.pair for v in variants))
    methods = plan["methods"]
    expected = len(methods) * len(plan["seeds"])
    if (plan["epochs"] != 100 or plan["tasks"] != list(TASKS)
            or tuple(methods) not in (LEGACY_METHODS, (*LEGACY_METHODS, *adapters))
            or (supplements and not set(adapters).issubset(methods))
            or plan["test_sizes"] != TEST_SIZES or set(plan["seeds"]) != {"7", "42", "3407", "2025"}
            or expected != plan["expected_runs"]
            or any(lane["order"] != methods for lane in plan["seeds"].values())):
        raise ValueError("Expected four seeds with matching method queues and full C-MAPSS")
    rows, failed, pairs = [], [], []
    for seed in plan["seeds"]:
        state = _queue_state(batch, seed, supplements)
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
                row = _row(Path(job["run_dir"]), seed, method, gpu, job, plan, check_run,
                           adapters.get(method, method))
                if by_method and row["rul_reference"] != next(iter(by_method.values()))["rul_reference"]:
                    raise ValueError(f"Different RUL references for seed {seed}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # Do not interrupt the scheduler or include an unverifiable result in comparisons.
                failed.append(dict(job, seed=int(seed), status="invalid_result", error=str(exc)))
                continue
            rows.append(row)
            by_method[method] = row
        for method, baseline in comparisons:
            if method in by_method and baseline in by_method:
                pairs.append(dict(seed=int(seed), method=method, baseline=baseline,
                                  **{k: by_method[method][k] - by_method[baseline][k] for k in METRICS}))
    paired = _stats([p for p in pairs if p["method"] == SP], "baseline")
    for variant in variants:
        method, baseline = variant.pair
        subset = [p for p in pairs if p["method"] == method and p["baseline"] == baseline]
        if subset:
            paired[_variant_key(variant, variants)] = _stats(subset, "method")[method]
    return dict(complete=len(rows) == expected, finished=len(rows) + len(failed) == expected,
                expected_runs=expected, completed_runs=len(rows), failed_runs=len(failed),
                methods=methods, tasks=plan["tasks"], epochs=100, runs=rows, failed=failed,
                aggregate=_stats(rows, "method"), paired_deltas=pairs, paired_aggregate=paired)


def _table(stats, methods, prefix="", *, labels=LABELS):
    yield "| 方法 | 种子 | " + " | ".join(METRICS.values()) + " |"
    yield "|---|---|" + "---:|" * len(METRICS)
    for method in methods:
        values = stats.get(method, {})
        label = prefix + labels[method]
        cells = [label, ", ".join(map(str, values.get("seeds", []))) or "—"]
        for key in METRICS:
            if key not in values:
                cells.append("—")
                continue
            sd = values[key]["sample_sd"]
            cells.append(f"{values[key]['mean']:.4f}" + (f" ± {sd:.4f}" if sd is not None else ""))
        yield "| " + " | ".join(cells) + " |"


def summarize(batch: Path) -> dict:
    batch = Path(batch).absolute()
    coded = batch / "coded" if (batch / "coded/group_config.json").is_file() else None

    def collect(plan):
        if plan.get("train_precision", "fp32") != "fp32":
            raise ValueError("Expected FP32 training for batch 015")
        return _collect(batch, plan, {CODING: coded} if coded else None)

    return _publish(coded or batch, collect, group="015")


def _publish(output, collect, *, group, notes=(), variants=(CODING,)):
    """Publish a serialized snapshot for the scheduler or a standalone refresh."""
    with SUMMARY_LOCK, (output / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        s = collect(read(output / "group_config.json"))
        lines = [
            f"# {group} 组 · CWRU-v4、C-MAPSS-full 与 TEP-v4", "", *notes,
            f"已完成 {s['completed_runs']}/{s['expected_runs']} 次测试，失败或校验未通过 {s['failed_runs']} 次。"
            "仅汇总训练满 100 轮且测试通过校验的结果。表中显示均值 ± 样本标准差，单个种子显示实测值。", "",
            "每次训练仅按验证集综合相对误差最低的检查点选模，同分时取较早的检查点。"
            "选模后按相同的 equal_relative 规则计算综合测试相对误差。", "",
            "`[(1 − CWRU 宏 F1) + C-MAPSS RMSE / R₀ + (1 − TEP 宏 F1)] / 3`", "",
            "R₀ 为该种子训练集的剩余寿命标准差。C-MAPSS 使用 FD001–FD004 的 707 台官方测试发动机，"
            "每台取最后一个窗口。CWRU 和 TEP 分别对 10 类和 21 类计算宏 F1，"
            "取值为 0 至 1。准确率按百分数表示。", "",
            "各 TR 方法均采用 ffn_cross 分组与 Grouped UV。相对 Shared-Private TR4，"
            "纯共享 TR4 仅去掉任务私有层核和门控，Shared-Private TR3 仅将秩从 4 降至 3。", "",
            *_table(s["aggregate"], s["methods"], labels={**LABELS, **{v.method: v.label for v in variants}}), "",
        ]
        for variant in variants:
            if variant.method not in s["methods"]:
                continue
            key = _variant_key(variant, variants)
            reference = variant.ablation_of or SP
            name = "原 SP-TR4" if reference == SP else LABELS[reference]
            left, right = (name, variant.label) if variant.ablation_of else (variant.label, name)
            subject = "编码版" if variant == CODING else left
            count, base = TRAINABLE_PARAMS[variant.adapter], TRAINABLE_PARAMS[reference]
            params = (f"两者均有 {base:,} 个可训练参数。" if count == base else
                      f"{variant.label} 有 {count:,} 个可训练参数，{name} 有 {base:,} 个。")
            lines += [
                f"## 同种子差值 · {left} 减去{right}", "",
                f"{params}{variant.description}仅对双方均通过校验的种子计算差值。"
                f"误差为负或宏 F1、准确率为正时，{subject}在对应指标上更好。准确率差值的单位为百分点。", "",
                *_table(s["paired_aggregate"], (key,), prefix=f"{left} − ",
                        labels={key: variant.label if variant.ablation_of else LABELS[SP]}), "",
            ]
        lines += [
            "## 同种子差值 · Shared-Private TR4（SP）减去各对照方法", "",
            "每组仅对双方已完成的共同种子逐一相减，再汇总差值。误差为负、宏 F1 或准确率为正时，"
            "SP 在对应指标上更好。准确率差值的单位为百分点。", "",
            *_table(s["paired_aggregate"], BASELINES, prefix="SP − "), "",
            "[逐种子测试结果](per_seed.csv) · [逐种子差值](paired_deltas.csv) · [汇总与失败详情](summary.json)", "",
        ]
        write_csv(output / "per_seed.csv", s["runs"])
        write_csv(output / "paired_deltas.csv", s["paired_deltas"])
        tmp = output / ".comparison.md.tmp"
        tmp.write_text("\n".join(lines), encoding="utf-8")
        tmp.replace(output / "comparison.md")
        write(output / "summary.json", s)
        return s


refresh = summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    summary = summarize(parser.parse_args().batch)
    print(f"Completed {summary['completed_runs']}/{summary['expected_runs']}, failed {summary['failed_runs']}")
