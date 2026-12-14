"""Report checks using two synthetic queues and no GPU or training."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from batch010_adapters_report import BASELINE, METRICS, read, summarize, write


TR = "A__shared_private_grouped_uv"
R2, R1 = TR + "_r2", TR + "_r1"
SEEDS = ("7", "42", "3407", "2025")


class AdapterReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.extra = self.root / "extra"
        self.extra.mkdir()
        for root, methods in ((self.root, [TR, "C__lora1", BASELINE, "A__lora16"]), (self.extra, [R2, R1])):
            seeds = {s: {"order": methods} for s in SEEDS}
            write(root / "group_config.json", dict(seeds=seeds, methods=methods))
            for seed in seeds:
                folder = root / f"seed{seed}"
                folder.mkdir()
                write(folder / "queue_status.json", dict(gpu=3, completed=[], failed=[], active_jobs={}))

        def row(path, seed, method, gpu, **kwargs):
            return dict(seed=int(seed), method=method, gpu=gpu, **{k: float(path.name) for k in METRICS})

        mock = patch("batch010_adapters_report.result_row", side_effect=row)
        mock.start()
        self.addCleanup(mock.stop)

    def record(self, method, seed, value):
        root = self.extra if method in (R2, R1) else self.root
        path = root / f"seed{seed}/queue_status.json"
        state = read(path)
        if value is None:
            state["failed"].append(dict(method=method))
        else:
            state["completed"].append(dict(method=method, run_dir=str(value)))
        write(path, state)

    def test_empty_and_mismatched_seeds(self):
        empty = summarize(self.extra)
        self.assertEqual((empty["expected_runs"], empty["supplement_expected_runs"]), (20, 8))
        with (self.extra / "per_seed.csv").open() as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])
        self.record("C__lora1", 7, 20)
        self.record("C__lora1", 42, None)
        self.record(BASELINE, 7, 10)
        self.record(R2, 42, 9)
        self.assertEqual(summarize(self.extra)["paired_aggregate"], {})
        self.record(R2, 7, 8)
        self.record(R1, 7, None)
        s = summarize(self.extra)
        self.assertEqual((s["completed_runs"], s["supplement_completed_runs"], s["failed_runs"]), (3, 2, 1))
        diff = s["paired_aggregate"][R2]
        self.assertEqual(diff["seeds"], [7])
        self.assertEqual(diff["cmapss-v2_rmse"], {"mean": -2, "sample_sd": None})
        self.assertFalse((self.root / "summary.json").exists())

    def test_completed_supplement_and_retry(self):
        self.record(R2, 7, None)
        for seed in SEEDS:
            self.record(R2, seed, 9)
            self.record(R1, seed, 11)
        s = summarize(self.extra)
        self.assertTrue(s["supplement_complete"])
        self.assertFalse(s["complete"])
        self.assertEqual(s["failed_runs"], 0)
        for seed in SEEDS:
            for method in (TR, BASELINE, "A__lora16"):
                self.record(method, seed, 10)
        s = summarize(self.extra)
        self.assertTrue(s["complete"])
        self.assertEqual(s, read(self.extra / "summary.json"))
        self.assertIn("-1.0000 ± 0.0000", (self.extra / "comparison.md").read_text())
