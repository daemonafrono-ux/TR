"""Exercise 016 reports in temporary queues without training or touching live runs."""

import csv
import unittest

import test_batch015_report as legacy
from batch015_report import CODED, L1, L16, R3, SHARED, SP
from batch016_report import METHODS, summarize
from run_data_v2_comparison import read, write


class Batch016ReportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = legacy.Batch015ReportTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.batch = self.fixture.batch
        self.plan = self.batch / "group_config.json"
        write(self.plan, dict(read(self.plan), train_precision="bf16", eval_precision="fp32", prompt_length=24))

    def complete(self, seed, method, rmse=16):
        run = self.fixture.complete(seed, method, rmse)
        cfg = run / "config.json"
        write(cfg, dict(read(cfg), train_precision="bf16", prompt_length=24))
        write(run / "device.json", dict(precision="bf16_mixed", train_precision="bf16", eval_precision="fp32",
                                       parameter_dtype="float32", optimizer_dtype="float32", tf32=False))
        return run

    def test_prepared_and_complete(self):
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["expected_runs"], s["finished"]), (0, 20, False))
        self.assertEqual(s["methods"], list(METHODS))
        for seed in legacy.SEEDS:
            for method in legacy.METHODS:
                self.complete(seed, method, rmse=14 if method == SP else 18)
        s = summarize(self.batch)
        self.assertTrue(s["complete"])
        self.assertEqual((s["completed_runs"], s["failed_runs"], len(s["paired_deltas"])), (20, 0, 16))
        self.assertEqual((s["train_precision"], s["eval_precision"], s["prompt_length"]), ("bf16", "fp32", 24))
        self.assertEqual(list(s["aggregate"]), legacy.METHODS)
        self.assertEqual(list(s["paired_aggregate"]), [L1, L16, SHARED, R3])
        for stats in s["paired_aggregate"].values():
            self.assertEqual(stats["seeds"], list(map(int, legacy.SEEDS)))
        self.assertEqual(s["paired_aggregate"][L1]["cmapss-full_rmse"]["mean"], -4.)
        self.assertEqual(read(self.batch / "summary.json"), s)
        for name, count in (("per_seed.csv", 20), ("paired_deltas.csv", 16)):
            with (self.batch / name).open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        report = (self.batch / "comparison.md").read_text()
        for label in ("# 016 组", "BF16", "24 个 token", "FP32", "20/20", "SP − LoRA16"):
            self.assertIn(label, report)
        self.assertNotIn("编码 SP-TR4", report)

    def test_only_archived_six_method_plan_reports_coded_results(self):
        self.complete(7, SP, 14)
        self.complete(7, CODED, 12)
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["paired_deltas"]), (1, []))
        self.assertNotIn("编码 SP-TR4", (self.batch / "comparison.md").read_text())
        self.fixture.extend()
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["expected_runs"]), (2, 24))
        self.assertEqual(s["paired_aggregate"][SP]["cmapss-full_rmse"]["mean"], -2.)
        self.assertIn("编码 SP-TR4 − Shared-Private TR4", (self.batch / "comparison.md").read_text())

    def test_exclude_failed_precision_and_length_checks(self):
        for method, name, changes in (
            (L1, "config.json", dict(train_precision="fp32")),
            (L16, "config.json", dict(prompt_length=128)),
            (R3, "device.json", dict(eval_precision="bf16")),
            (SHARED, "device.json", dict(precision="float32")),
        ):
            path = self.complete(7, method) / name
            write(path, dict(read(path), **changes))
        (self.complete(42, SP) / "device.json").unlink()
        self.complete(7, SP)
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"], s["paired_deltas"]), (1, 5, []))
        self.assertEqual(list(s["aggregate"]), [SP])
        self.assertTrue(all(j["status"] == "invalid_result" for j in s["failed"]))

    def test_wrong_plan_does_not_overwrite_reports(self):
        original = summarize(self.batch)
        with self.assertRaises(ValueError):
            legacy.summarize(self.batch)
        plan = read(self.plan)
        for changes in (dict(prompt_length=128), dict(train_precision="fp32"), dict(eval_precision="bf16"),
                        dict(methods=legacy.METHODS[:-1] + [CODED]), dict(expected_runs=24)):
            write(self.plan, dict(plan, **changes))
            with self.assertRaises(ValueError):
                summarize(self.batch)
        self.assertEqual(read(self.batch / "summary.json"), original)
