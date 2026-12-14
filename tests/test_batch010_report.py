"""CPU-only checks for paired summaries during scheduling and after retries."""

import csv
from pathlib import Path
import tempfile
import unittest

from batch010_report import METRICS, read, summarize, write


class Batch010ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name)
        methods = ["A__lora1", "C__lora1", "C__ffn_cross_uv", "A__ffn_cross_uv"]
        lanes = {s: {"order": methods} for s in ("7", "42")}
        write(self.batch / "group_config.json", {"methods": methods, "seeds": lanes})
        for seed in lanes:
            folder = self.batch / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", {"gpu": 1, "completed": [], "failed": []})

    def record(self, seed, name, rmse):
        folder = self.batch / f"seed{seed}"
        state = read(folder / "queue_status.json")
        if rmse is None:
            state["failed"].append({"method": name, "error": "failure"})
        else:
            run = folder / name
            run.mkdir()
            write(run / "experiment_summary.json", {
                "early_stopped": False, "best_checkpoint": {"epoch": 8, "step": 16},
                "epochs_completed": 100, "optimizer_steps": 200, "trainable_parameters": 5000,
                "peak_allocated_gib": 2, "training_seconds": 20, "mean_training_seconds_per_epoch": 0.2,
                "mean_training_seconds_per_step": 0.1, "training_loop_including_eval_save_seconds": 24,
                "test_seconds": 1, "total_experiment_seconds": 25,
                "test_metrics": {"cmapss-v2": {"rmse": rmse, "mae": rmse / 2, "invalid_rate": 0.01},
                                 "cwru-v2": {"f1": 1 - rmse / 100}, "psm-old": {"f1": 0.9}},
            })
            state["completed"].append({"method": name, "run_dir": str(run)})
        write(folder / "queue_status.json", state)

    def csv(self, filename):
        with (self.batch / filename).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_empty_unpaired_and_single_pair(self):
        result = summarize(self.batch)
        self.assertEqual(result["expected_pairs"], 4)
        self.assertEqual(result["paired_aggregate"], {})
        self.assertEqual(self.csv("paired.csv"), [])
        self.record(7, "A__lora1", 10)
        self.record(42, "C__lora1", 21)
        self.record(7, "C__ffn_cross_uv", 23)
        self.assertEqual(summarize(self.batch)["completed_pairs"], 0)
        self.assertIn("尚无完整配对", (self.batch / "comparison.md").read_text())
        self.record(7, "C__lora1", 13)
        result = summarize(self.batch)
        self.assertEqual(result["completed_pairs"], 1)
        self.assertFalse(result["finished"])
        self.assertEqual(len(self.csv("per_seed.csv")), 4)
        self.assertEqual(len(self.csv("comparison.csv")), len(METRICS))
        self.assertEqual(self.csv("paired.csv")[0]["seed"], "7")
        pair = result["paired_aggregate"]["lora1"]
        self.assertEqual(pair["A_minus_C_cmapss-v2_rmse"], {"mean": -3, "sample_sd": None})
        self.assertAlmostEqual(pair["A_minus_C_cwru-v2_f1"]["mean"], 0.03)
        self.assertEqual(result["aggregate"]["C__lora1"]["n_seeds"], 2)

    def test_paired_statistics_failure_and_retry(self):
        for seed, a, c in [(7, 10, 13), (42, 20, 21)]:
            self.record(seed, "A__lora1", a)
            self.record(seed, "C__lora1", c)
            self.record(seed, "A__ffn_cross_uv", 17)
            self.record(seed, "C__ffn_cross_uv", None if seed == 42 else 16)
        result = summarize(self.batch)
        self.assertTrue(result["finished"])
        self.assertFalse(result["complete"])
        self.assertEqual(result["completed_pairs"], 3)
        self.assertEqual(result["failed_runs"], 1)
        diffs = result["paired_aggregate"]["lora1"]["A_minus_C_cmapss-v2_rmse"]
        self.assertEqual(diffs["mean"], -2)
        self.assertAlmostEqual(diffs["sample_sd"], 2**0.5)
        self.record(42, "C__ffn_cross_uv", 18)
        final = summarize(self.batch)
        self.assertTrue(final["complete"])
        self.assertEqual(final["completed_pairs"], 4)
        self.assertEqual(final["failed_runs"], 0)
        self.assertEqual(len(self.csv("paired.csv")), 4)
        self.assertEqual(len(self.csv("comparison.csv")), 2 * len(METRICS))
        self.assertIn("-2.0000 ± 1.4142", (self.batch / "comparison.md").read_text())
        self.assertEqual(read(self.batch / "summary.json"), summarize(self.batch))
