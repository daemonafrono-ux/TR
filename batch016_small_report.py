"""Refresh the 016 joint small-model supplement without editing the T5 runs."""

import argparse
import csv
import fcntl
import math
from pathlib import Path

from batch015_report import LABELS, METRICS, SP, TASKS, TEST_SIZES, _stats, _table
from batch016_report import COMPENSATION, PURE_TR3, RANK_ONE, TR3_METHODS
from run_data_v2_comparison import SUMMARY_LOCK, read, write, write_csv
from trcore.data import digest
from trcore.metrics import selection_score


SMALL_LABELS = {
    "small_1dcnn": "1D-CNN", "small_cnn": "CNN", "small_lstm": "LSTM",
    "small_transformer": "Transformer", "small_ipo_vit": "IPO-ViT",
    "small_mlp": "MLP", "small_stat_mlp": "Stat-MLP", "small_xgboost": "XGBoost",
}
TRAINABLE_PARAMS = {
    "small_1dcnn": 35694, "small_cnn": 225486, "small_lstm": 92398, "small_transformer": 408430,
    "small_ipo_vit": 601710, "small_mlp": 118926, "small_stat_mlp": 32046, "small_xgboost": None,
}
TASK_WIDTHS = {"cwru-v4": 10, "cmapss-full": 26, "tep-v4": 21}
METHODS = tuple(SMALL_LABELS)
SEEDS = (7, 2025, 3407, 42)
REFERENCE_LABELS = {**LABELS, **{v.method: v.label for v in (COMPENSATION, RANK_ONE, PURE_TR3)}}


def _references(batch):
    """Use the verified nine-method table, preserving full-precision, per-seed R0."""
    rows = {}
    with (batch / "tr3/per_seed.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            for key in ("seed", "gpu", "epochs", "steps", "best_epoch", "best_step", "trainable_parameters"):
                row[key] = int(row[key])
            for key in (*METRICS, "rul_reference", "best_validation_error", "peak_allocated_gib"):
                row[key] = float(row[key])
                if not math.isfinite(row[key]):
                    raise ValueError(f"Nonfinite reference {key}")
            key = (row["seed"], row["method"])
            if key in rows or row["epochs"] != 100 or row["rul_reference"] <= 0:
                raise ValueError(f"Invalid or duplicate 016 reference {key}")
            rows[key] = row
    if set(rows) != {(seed, method) for seed in SEEDS for method in TR3_METHODS}:
        raise ValueError("Expected the complete 016 nine-method reference table")
    return rows


def _check_architecture(run, method, params):
    if params != TRAINABLE_PARAMS[method]:
        raise ValueError(f"Unexpected joint parameter count for {method}")
    meta = read(run / "adapter_groups.json")
    if method == "small_xgboost":
        tree = read(run / "parameters.json")["tree_params"]
        if (tree["max_depth"] != 6 or tree["eta"] != 0.03 or tree["num_target"] != 26
                or tree["multi_strategy"] != "multi_output_tree"):
            raise ValueError("Unexpected joint XGBoost parameters")
        expected = dict(input_width=171, task_indicator_order=list(TASKS), output_width=26,
                        shared_output=True, heads={k: [0, v] for k, v in TASK_WIDTHS.items()})
    else:
        expected = dict(shared_head_width=26, task_widths=TASK_WIDTHS, task_order=list(TASKS),
                        task_bias_shape=[3, 28])
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Unexpected {key} in {method} task or output configuration")


def _row(run, seed, method, lane, ref):
    cfg = read(run / "config.json")
    details = read(run / "experiment_summary.json")
    test = read(run / "test_metrics.json")
    is_tree = method == "small_xgboost"
    expected = dict(method=method, seed=seed, split_seed=seed, tasks=list(TASKS), epochs=100,
                    selection_mode="equal_relative", prompt_length=0, batch_size=64, eval_batch_size=128,
                    output_mode="numeric_expectation", sampling="softmax_size", early_stopping=False)
    if is_tree:
        expected.update(device="cpu", learning_rate=0.03)
    else:
        expected.update(train_precision="bf16", learning_rate=3e-4)
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"Unexpected {key} for {method}, seed {seed}")
    if digest(run / "validation_manifest.json") != lane["split_sha256"]:
        raise ValueError("Validation split differs from the original 016 seed")

    best = details["best_checkpoint"]
    policy = details["selection_policy"]
    r0 = ref["rul_reference"]
    steps = 1 if is_tree else lane["steps_per_epoch"]
    sampling = read(run / "sampling.json")
    if (sampling["policy"] != "softmax_size" or sampling["steps_per_epoch"] != steps
            or sampling["train_sizes"] != lane["train_sizes"]
            or sampling["task_probabilities"] != lane["task_probabilities"]
            or (is_tree and sampling["batches_per_round"] != lane["steps_per_epoch"])):
        raise ValueError("Training sizes, steps or sampling differ from the original 016 seed")
    metrics = test["tasks"]
    if (details["status"] != "completed" or details.get("early_stopped")
            or details["epochs_completed"] != 100 or details["optimizer_steps"] != 100 * steps
            or policy["mode"] != "equal_relative" or policy["rul_references"]["cmapss-full"] != r0
            or best != test["checkpoint"] or metrics != details["test_metrics"]
            or set(metrics) != set(TASKS)
            or any(metrics[t]["samples"] != n for t, n in TEST_SIZES.items())):
        raise ValueError("Inconsistent training, selection policy or test results")
    records = details["epoch_records"]
    if ([r["epoch"] for r in records] != list(range(1, 101))
            or any(r["step"] != steps * r["epoch"] or not math.isfinite(r["selection_score"]) for r in records)):
        raise ValueError("Incomplete validation history")
    winner = min(records, key=lambda r: (r["selection_score"], r["epoch"]))
    if (best["epoch"], best["step"], best["score"]) != (
            winner["epoch"], winner["step"], winner["selection_score"]):
        raise ValueError("Test did not use the earliest best validation checkpoint")
    params = details["trainable_parameters"]
    _check_architecture(run, method, params)
    error, _ = selection_score(metrics, mode="equal_relative", rul_references={"cmapss-full": r0})
    row = dict(seed=seed, method=method, run_dir=str(run), gpu=lane["gpu"] if cfg.get("device") != "cpu" else None,
               early_stopped=False, epochs=100, steps=details["optimizer_steps"], best_epoch=best["epoch"],
               best_step=best["step"], best_validation_error=best["score"], test_relative_error=error,
               rul_reference=r0, trainable_parameters=params)
    for key in ("peak_allocated_gib", "training_seconds", "mean_training_seconds_per_epoch",
                "mean_training_seconds_per_step", "training_loop_including_eval_save_seconds",
                "test_seconds", "total_experiment_seconds"):
        row[key] = details.get(key)
    for task, values in metrics.items():
        row.update({f"{task}_{key}": value for key, value in values.items()})
    if not all(math.isfinite(row[key]) for key in METRICS):
        raise ValueError("Nonfinite test result")
    return row


def _collect(batch, output):
    refs = _references(batch)
    lanes = read(batch / "group_config.json")["seeds"]
    runs, failed, pairs = [], [], []
    for seed in SEEDS:
        ref = refs[seed, SP]
        for method in METHODS:
            run = output / f"seed{seed}" / method
            try:
                if (run / "failure.json").is_file():
                    failure = read(run / "failure.json")
                    failed.append(dict(seed=seed, method=method, status="failed", error=failure))
                    continue
                if not (run / "experiment_summary.json").is_file():
                    continue
                row = _row(run, seed, method, lanes[str(seed)], ref)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                failed.append(dict(seed=seed, method=method, status="invalid_result", error=str(exc)))
                continue
            runs.append(row)
            pairs.append(dict(seed=seed, method=SP, baseline=method,
                              **{key: ref[key] - row[key] for key in METRICS}))
    expected = len(SEEDS) * len(METHODS)
    return dict(complete=len(runs) == expected, finished=len(runs) + len(failed) == expected,
                completed_runs=len(runs), failed_runs=len(failed), expected_runs=expected,
                methods=list(METHODS), reference_methods=list(TR3_METHODS), tasks=list(TASKS),
                runs=runs, failed=failed, reference_runs=list(refs.values()),
                aggregate=_stats(runs, "method"), reference_aggregate=_stats(list(refs.values()), "method"),
                paired_deltas=pairs, paired_aggregate=_stats(pairs, "baseline"))


def _report(s):
    labels = dict(SMALL_LABELS)
    for method, stats in s["aggregate"].items():
        if "trainable_parameters" in stats:
            labels[method] += f" ({stats['trainable_parameters']['mean']:,.0f})"
    return [
        "# 016 组三任务联合训练 · 小模型对照", "",
        f"新增实验已通过 {s['completed_runs']}/{s['expected_runs']} 次，"
        f"失败或校验未通过 {s['failed_runs']} 次。原 016 的 36 次实验单独列出。", "",
        "小模型在三个任务上联合训练，共享 26 维输出，不加自然语言提示词。"
        "CWRU 使用前 10 维，TEP 使用前 21 维，其余类别在训练和预测时均被屏蔽。"
        "C-MAPSS 使用全部 26 维计算剩余寿命的期望值。原 016 的 T5 模型保留 24 个提示词位置。", "",
        "七种神经网络各有一个 3 × 28 的可学习任务偏置矩阵，使用 BF16 混合精度训练 100 轮。"
        "模型名后的括号内为联合训练参数量。", "",
        "XGBoost 将 168 维窗口统计特征与 3 维任务独热编码拼接，三项任务共用树的分裂结构。"
        "在 CPU 上训练 100 轮提升，树深上限为 6，学习率为 0.03。"
        "每轮用同一种子的 016 采样次数加权。", "",
        "在相同种子的原始划分上，以综合验证相对误差最低的一轮选模，并列取较早轮。"
        "下表给出测试集均值 ± 样本标准差，单个种子仅显示实测值。", "",
        "综合误差 = [(1 − CWRU 宏 F1) + C-MAPSS RMSE / R₀ + (1 − TEP 宏 F1)] / 3。"
        "R₀ 为对应种子训练集的剩余寿命标准差。", "",
        "## 小模型", "", *_table(s["aggregate"], METHODS, labels=labels), "",
        "## 原 016 参考结果", "", *_table(s["reference_aggregate"], TR3_METHODS, labels=REFERENCE_LABELS), "",
        "## 同种子差值", "",
        "仅使用双方都完成的种子。SP-TR4 减去小模型后，负的误差差值或正的分类指标差值表示 SP-TR4 更优。"
        "准确率差值以百分点计。", "",
        *_table(s["paired_aggregate"], METHODS, prefix="SP-TR4 − ", labels=SMALL_LABELS), "",
        "[逐种子测试结果](per_seed.csv) · [逐种子差值](paired_deltas.csv) · [汇总与失败详情](summary.json)", "",
    ]


def summarize(batch: Path) -> dict:
    """Publish partial or final results inside small_models, leaving 016 intact."""
    batch = Path(batch).absolute()
    output = batch / "small_models"
    output.mkdir(exist_ok=True)
    with SUMMARY_LOCK, (output / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = _collect(batch, output)
        write_csv(output / "per_seed.csv", result["reference_runs"] + result["runs"])
        write_csv(output / "paired_deltas.csv", result["paired_deltas"])
        tmp = output / ".comparison.md.tmp"
        tmp.write_text("\n".join(_report(result)), encoding="utf-8")
        tmp.replace(output / "comparison.md")
        write(output / "summary.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    summary = summarize(parser.parse_args().batch)
    print(f"Completed {summary['completed_runs']}/{summary['expected_runs']}, failed {summary['failed_runs']}")
