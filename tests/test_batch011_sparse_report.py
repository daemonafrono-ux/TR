"""Synthetic parent and extension queues, with unchanged original 011 reports."""

import csv
from pathlib import Path
import tempfile
import unittest

from batch011_sparse_report import BASELINE, METRICS, SHARED, SPARSE, summarize
from run_data_v2_comparison import read, write


SEEDS = ("42", "3407", "7", "2025")


class SparseReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)
        self.extra = self.parent / "A_TR_sparse"
        self.extra.mkdir()
        for root, methods in ((self.parent, [SHARED, BASELINE, "A__lora16"]), (self.extra, [SPARSE])):
            write(root / "group_config.json", dict(methods=methods, seeds={s: dict(order=methods) for s in SEEDS}))
            for gpu, seed in enumerate(SEEDS, start=3):
                folder = root / f"seed{seed}"
                folder.mkdir()
                write(folder / "queue_status.json", dict(gpu=gpu, completed=[], failed=[], active_jobs={}))
        for filename in ("summary.json", "comparison.md", "per_seed.csv"):
            (self.parent / filename).write_text("original")

    def record(self, seed, method, rmse=None):
        folder = (self.extra if method == SPARSE else self.parent) / f"seed{seed}"
        state = read(folder / "queue_status.json")
        if rmse is None:
            state["failed"].append(dict(method=method))
        else:
            run = folder / method
            run.mkdir()
            write(run / "experiment_summary.json", dict(
                early_stopped=False, best_checkpoint=dict(epoch=85, step=85), epochs_completed=100,
                optimizer_steps=100, trainable_parameters=1, peak_allocated_gib=2, training_seconds=10,
                mean_training_seconds_per_epoch=.1, mean_training_seconds_per_step=.1,
                training_loop_including_eval_save_seconds=12, test_seconds=1, total_experiment_seconds=13,
                test_metrics={"cmapss-v2": {"rmse": rmse, "mae": rmse - 1},
                              "psm-v2": {"f1": 1 - rmse / 100}, "cwru-v2": {"f1": .9}}))
            state["completed"].append(dict(method=method, run_dir=str(run)))
        write(folder / "queue_status.json", state)

    def test_paired_only_on_matching_seeds(self):
        empty = summarize(self.extra)
        self.assertEqual((empty["expected_runs"], empty["supplement_expected_runs"]), (16, 4))
        self.assertEqual(empty["completed_runs"], 0)
        self.assertFalse(empty["finished"])
        self.record(42, SPARSE, 9)
        self.record(7, BASELINE, 12)
        self.record(3407, SHARED, 20)
        s = summarize(self.extra)
        self.assertEqual(s["paired_aggregate"], {})
        self.assertEqual(s["paired_vs_shared_private"], {})
        self.record(42, SHARED, 10)
        self.record(7, SPARSE, 10)
        s = summarize(self.extra)
        vs_shared = s["paired_vs_shared_private"][SPARSE]
        vs_lora = s["paired_aggregate"][SPARSE]
        self.assertEqual(vs_shared["seeds"], [42])
        self.assertEqual(vs_lora["seeds"], [7])
        self.assertEqual(vs_shared["cmapss-v2_rmse"], dict(mean=-1, sample_sd=None))
        self.assertAlmostEqual(vs_lora["psm-v2_f1"]["mean"], .02)
        self.record(42, BASELINE, 13)
        s = summarize(self.extra)
        self.assertAlmostEqual(s["paired_aggregate"][SPARSE]["cmapss-v2_rmse"]["sample_sd"], 2 ** .5)
        self.assertIn("-3.0000 ± 1.4142", (self.extra / "comparison.md").read_text())

    def test_supplement_done_before_parent_and_failure_retry(self):
        self.record(42, SPARSE)
        for seed in SEEDS:
            self.record(seed, SPARSE, 10)
        s = summarize(self.extra)
        self.assertTrue(s["supplement_complete"])
        self.assertEqual(s["supplement_completed_runs"], 4)
        self.assertFalse(s["finished"])
        for seed in SEEDS:
            self.record(seed, BASELINE, 11)
            self.record(seed, SHARED, 12)
            self.record(seed, "A__lora16", 9 if seed != "7" else None)
        s = summarize(self.extra)
        self.assertTrue(s["finished"])
        self.assertFalse(s["complete"])
        self.assertEqual(s["failed_runs"], 1)
        self.record(7, "A__lora16", 9)
        s = summarize(self.extra)
        self.assertTrue(s["complete"])
        self.assertEqual(s["failed_runs"], 0)
        self.assertEqual(s, read(self.extra / "summary.json"))
        self.assertEqual(s["paired_vs_shared_private"][SPARSE]["n_seeds"], 4)
        with (self.extra / "per_seed.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 16)
        self.assertTrue(set(METRICS) <= rows[0].keys())
        for filename in ("summary.json", "comparison.md", "per_seed.csv"):
            self.assertEqual((self.parent / filename).read_text(), "original")
