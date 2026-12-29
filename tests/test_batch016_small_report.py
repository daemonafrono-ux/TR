"""Synthetic report fixtures. No training or live experiment files are needed."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from batch016_small_report import METHODS, SEEDS, SP, TASKS, TASK_WIDTHS, TEST_SIZES, TRAINABLE_PARAMS, TR3_METHODS, summarize
from run_data_v2_comparison import read, write, write_csv
from trcore.data import digest


class SmallReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "small_models"
        self.ref = self.root / "tr3/per_seed.csv"
        self.ref.parent.mkdir()
        references, lanes = [], {}
        for gpu, seed in enumerate(SEEDS, start=3):
            split = self.root / f"seed{seed}.json"
            write(split, {"seed": seed})
            lanes[str(seed)] = dict(gpu=gpu, steps_per_epoch=10, split_sha256=digest(split),
                                    train_sizes=dict.fromkeys(TASKS, 200), task_probabilities=dict.fromkeys(TASKS, 1/3))
            for method in TR3_METHODS:
                references.append(dict(
                    seed=seed, method=method, gpu=gpu, epochs=100, steps=1000, best_epoch=2, best_step=20,
                    trainable_parameters=452928, peak_allocated_gib=3.8, test_relative_error=0.21,
                    best_validation_error=0.19, rul_reference=40 + gpu, **{
                        "cwru-v4_f1": 0.92, "cwru-v4_acc": 93, "tep-v4_f1": 0.85, "tep-v4_acc": 86,
                        "cmapss-full_rmse": 16, "cmapss-full_mae": 11}))
        write_csv(self.ref, references)
        write(self.root / "group_config.json", dict(seeds=lanes))

    def finish(self, seed, method):
        tree = method == "small_xgboost"
        run = self.output / f"seed{seed}" / method
        run.mkdir(parents=True)
        write(run / "validation_manifest.json", {"seed": seed})
        cfg = dict(seed=seed, split_seed=seed, method=method, tasks=list(TASKS), epochs=100, prompt_length=0,
                   selection_mode="equal_relative", device="cpu" if tree else "cuda",
                   learning_rate=0.03 if tree else 3e-4, early_stopping=False, train_precision="bf16",
                   batch_size=64, eval_batch_size=128, output_mode="numeric_expectation", sampling="softmax_size")
        write(run / "config.json", cfg)
        step = 1 if tree else 10
        write(run / "sampling.json", dict(policy="softmax_size", steps_per_epoch=step, batches_per_round=10,
                                         train_sizes=dict.fromkeys(TASKS, 200), task_probabilities=dict.fromkeys(TASKS, 1/3)))
        if tree:
            write(run / "parameters.json", dict(tree_params=dict(max_depth=6, eta=0.03, num_target=26,
                                                               multi_strategy="multi_output_tree")))
            meta = dict(input_width=171, task_indicator_order=list(TASKS), output_width=26, shared_output=True,
                        heads={k: [0, v] for k, v in TASK_WIDTHS.items()})
        else:
            meta = dict(shared_head_width=26, task_widths=TASK_WIDTHS, task_order=list(TASKS), task_bias_shape=[3, 28])
        write(run / "adapter_groups.json", meta)
        best = dict(epoch=20, step=20 * step, score=0.2)
        records = [dict(epoch=i, step=i * step, selection_score=0.2 if i in (20, 21) else 0.3)
                   for i in range(1, 101)]
        test = {"cwru-v4": dict(acc=90, f1=0.9), "tep-v4": dict(acc=81, f1=0.8),
                "cmapss-full": dict(rmse=18, mae=11)}
        for t, size in TEST_SIZES.items():
            test[t]["samples"] = size
        policy = dict(mode="equal_relative", rul_references={"cmapss-full": 43 + SEEDS.index(seed)})
        write(run / "test_metrics.json", dict(checkpoint=best, tasks=test))
        write(run / "experiment_summary.json", dict(
            status="completed", epochs_completed=100, optimizer_steps=100 * step, best_checkpoint=best,
            test_metrics=test, selection_policy=policy, epoch_records=records,
            trainable_parameters=TRAINABLE_PARAMS[method], peak_allocated_gib=None if tree else 0.5))
        return run

    def test_partial_and_complete_reports_preserve_references(self):
        original = digest(self.ref)
        self.assertEqual(summarize(self.root)["completed_runs"], 0)
        self.finish(2025, "small_mlp")
        result = summarize(self.root)
        self.assertEqual((result["completed_runs"], result["expected_runs"], result["finished"]), (1, 32, False))
        self.assertEqual(result["paired_aggregate"]["small_mlp"]["seeds"], [2025])
        self.assertEqual(result["paired_deltas"][0]["method"], SP)
        self.assertEqual(result["paired_deltas"][0]["cmapss-full_rmse"], -2)
        self.assertAlmostEqual(result["paired_deltas"][0]["test_relative_error"], 0.21 - (0.3 + 18/44)/3)
        for seed in SEEDS:
            for method in METHODS:
                if (seed, method) != (2025, "small_mlp"):
                    self.finish(seed, method)
        result = summarize(self.root)
        self.assertTrue(result["complete"])
        self.assertEqual(result, read(self.output / "summary.json"))
        self.assertEqual(result["aggregate"]["small_xgboost"]["steps"]["mean"], 100)
        self.assertNotIn("trainable_parameters", result["aggregate"]["small_xgboost"])
        self.assertEqual(len(result["paired_deltas"]), 32)
        with (self.output / "per_seed.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 68)
        self.assertIn("SP-TR4 − IPO-ViT", (self.output / "comparison.md").read_text())
        self.assertEqual(digest(self.ref), original)

    def test_failed_inconsistent_or_nonwinning_runs_are_excluded(self):
        for method in METHODS:
            run = self.finish(7, method)
            details = run / "experiment_summary.json"
            summary = read(details)
            if method == "small_1dcnn":
                write(run / "failure.json", {"message": "interrupted"})
            elif method == "small_cnn":
                write(run / "validation_manifest.json", {"seed": 42})
            elif method == "small_lstm":
                write(run / "config.json", dict(read(run / "config.json"), prompt_length=24))
            elif method == "small_transformer":
                summary["epoch_records"][0]["selection_score"] = 0.2
            elif method == "small_ipo_vit":
                summary["selection_policy"]["rul_references"]["cmapss-full"] = 999
            elif method == "small_mlp":
                summary["test_metrics"]["cwru-v4"]["samples"] -= 1
                write(run / "test_metrics.json", dict(checkpoint=summary["best_checkpoint"], tasks=summary["test_metrics"]))
            elif method == "small_stat_mlp":
                summary["epochs_completed"] = 99
            elif method == "small_xgboost":
                summary["optimizer_steps"] = 500
            write(details, summary)
        result = summarize(self.root)
        self.assertEqual((result["failed_runs"], result["completed_runs"]), (8, 0))
        self.assertEqual(result["failed"][0]["status"], "failed")
        self.assertEqual(result["paired_deltas"], [])

    def test_joint_tree_settings_and_per_seed_sampling_verified(self):
        run = self.finish(7, "small_xgboost")
        path = run / "parameters.json"
        params = read(path)
        params["tree_params"]["max_depth"] = 8
        write(path, params)
        path = self.finish(42, "small_mlp") / "sampling.json"
        write(path, dict(read(path), task_probabilities={}))
        result = summarize(self.root)
        self.assertEqual((result["failed_runs"], result["completed_runs"]), (2, 0))

    def test_shared_output_and_parameter_counts(self):
        path = self.finish(7, "small_1dcnn") / "experiment_summary.json"
        write(path, dict(read(path), trainable_parameters=35693))
        path = self.finish(7, "small_xgboost") / "adapter_groups.json"
        write(path, dict(read(path), output_width=57))
        path = self.finish(7, "small_stat_mlp") / "adapter_groups.json"
        write(path, dict(read(path), task_bias_shape=[1, 28]))
        result = summarize(self.root)
        self.assertEqual((result["failed_runs"], result["completed_runs"]), (3, 0))

    def test_duplicate_reference_rejected(self):
        with self.ref.open() as f:
            rows = list(csv.DictReader(f))
        write_csv(self.ref, rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(self.root)
