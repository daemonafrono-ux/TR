"""Check reporting on a temporary 011 batch with synthetic test outputs."""

import csv
from pathlib import Path
import tempfile
import unittest

from batch011_report import summarize
from run_data_v2_comparison import read, write


TR, L1, L16 = METHODS = ["A__shared_private_grouped_uv", "A__lora1", "A__lora16"]
SEEDS = ("7", "42", "3407", "2025")


class Batch011ReportTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.batch = Path(root.name)
        seeds = {seed: dict(order=METHODS) for seed in SEEDS}
        write(self.batch / "group_config.json", dict(methods=METHODS, seeds=seeds))
        for seed in SEEDS:
            folder = self.batch / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(gpu=4, completed=[], failed=[], active_jobs={TR: {}}))

    def record(self, seed, method, rmse=None):
        path = self.batch / f"seed{seed}/queue_status.json"
        state = read(path)
        state["active_jobs"].pop(method, None)
        if rmse is None:
            state["failed"].append(dict(method=method))
        else:
            run = path.parent / method
            run.mkdir()
            metrics = {"cmapss-v2": {"rmse": rmse, "mae": rmse - 1},
                       "psm-v2": {"f1": 1 - rmse / 100}, "cwru-v2": {"f1": .9}}
            write(run / "experiment_summary.json", dict(
                early_stopped=False, best_checkpoint=dict(epoch=85, step=85), epochs_completed=100,
                optimizer_steps=100, trainable_parameters=1, peak_allocated_gib=2, training_seconds=10,
                mean_training_seconds_per_epoch=.1, mean_training_seconds_per_step=.1,
                training_loop_including_eval_save_seconds=12, test_seconds=1, total_experiment_seconds=13,
                test_metrics=metrics))
            state["completed"].append(dict(method=method, run_dir=str(run)))
        write(path, state)

    def test_partial_and_pairing(self):
        empty = summarize(self.batch)
        self.assertEqual((empty["completed_runs"], empty["expected_runs"]), (0, 12))
        self.assertFalse(empty["finished"])
        self.record(7, TR, 10)
        self.record(42, L1, 9)
        self.assertFalse(summarize(self.batch)["paired_aggregate"])
        self.record(7, L1, 12)
        delta = summarize(self.batch)["paired_aggregate"][TR]
        self.assertEqual(delta["seeds"], [7])
        self.assertEqual(delta["cmapss-v2_rmse"], {"mean": -2, "sample_sd": None})
        self.assertAlmostEqual(delta["psm-v2_f1"]["mean"], .02)
        self.record(42, TR, 9)
        s = summarize(self.batch)
        self.assertAlmostEqual(s["paired_aggregate"][TR]["cmapss-v2_rmse"]["sample_sd"], 2 ** .5)
        self.assertIn("-1.0000 ± 1.4142", (self.batch / "comparison.md").read_text())

    def test_finished_and_retry(self):
        for seed in SEEDS:
            self.record(seed, TR, 12)
            self.record(seed, L1, 14)
            self.record(seed, L16, None if seed == "7" else 11)
        s = summarize(self.batch)
        self.assertTrue(s["finished"])
        self.assertFalse(s["complete"])
        self.assertEqual(s["failed_runs"], 1)
        self.record(7, L16, 11)
        s = summarize(self.batch)
        self.assertTrue(s["complete"])
        self.assertEqual(s["failed_runs"], 0)
        self.assertEqual(s["paired_aggregate"][L16]["n_seeds"], 4)
        self.assertEqual(s, read(self.batch / "summary.json"))
        with (self.batch / "per_seed.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        self.assertIn("psm-v2_f1", rows[0])
