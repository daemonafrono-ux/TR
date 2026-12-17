"""Check reporting on a temporary 012 batch with synthetic test outputs."""

import csv
from pathlib import Path
import tempfile
import unittest

from batch012_report import summarize
from run_data_v2_comparison import read, write
from trcore.data import digest


TR, L1, L16 = METHODS = ["A__shared_private_grouped_uv", "A__lora1", "A__lora16"]
SEEDS = ("7", "42", "3407", "2025")


class Batch012ReportTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.batch = Path(root.name)
        seeds = {seed: dict(order=METHODS) for seed in SEEDS}
        write(self.batch / "group_config.json", dict(methods=METHODS, seeds=seeds, data_root=str(self.batch)))
        tep = self.batch / "tep"
        tep.mkdir()
        self.windows = tep / "windows.csv"
        self.windows.write_text("split,index,faultNumber,simulationRun,start,end\ntrain,0,5,2,21,50\n"
                                + "".join(f"test,{i},{max(0, i - 2)},3,161,190\n" for i in range(23)))
        write(tep / "summary.json", dict(windows_sha256=digest(self.windows)))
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
            outputs = run / "test_outputs"
            outputs.mkdir()
            self.pred = outputs / "tep_predictions.csv"
            self.pred.write_text("sample_index,label,prediction\n0,0.0,0\n2,0.0,1\n1,0.0,unknown\n"
                                 + "".join(f"{i},1.0,{'?' if i == 9 else '1'}\n" for i in range(22, 2, -1)))
            metrics = {"cmapss-v2": {"rmse": rmse, "mae": rmse - 1},
                       "tep": {"f1": .95}, "cwru-v2": {"f1": .9}}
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
        self.assertNotIn("source_deltas", empty)
        self.assertFalse((self.batch / "source_deltas.csv").exists())
        self.record(7, TR, 10)
        self.record(42, L1, 9)
        self.assertFalse(summarize(self.batch)["paired_aggregate"])
        self.record(7, L1, 12)
        delta = summarize(self.batch)["paired_aggregate"][TR]
        self.assertEqual(delta["seeds"], [7])
        self.assertEqual(delta["cmapss-v2_rmse"], {"mean": -2, "sample_sd": None})
        self.assertAlmostEqual(delta["tep_f1"]["mean"], 0.0)
        self.record(42, TR, 9)
        s = summarize(self.batch)
        self.assertAlmostEqual(s["paired_aggregate"][TR]["cmapss-v2_rmse"]["sample_sd"], 2 ** .5)
        self.assertIn("-1.0000 ± 1.4142", (self.batch / "comparison.md").read_text())

    def test_extension_pairs_each_method_with_its_own_original(self):
        source = self.batch
        for seed, method, rmse in [(7, TR, 10), (42, TR, 9), (7, L1, 11)]:
            self.record(seed, method, rmse)
            write(source / f"seed{seed}" / method / "config.json", dict(name=method, seed=seed))
        original = summarize(source)
        self.batch = source / "extension"
        plan = read(source / "group_config.json")
        plan["extension"] = dict(source_batch=str(source), source_epochs=100, epochs=50,
                                 learning_rate=3e-5, sampler_epoch_offset=100)
        for seed in SEEDS:
            folder = self.batch / f"seed{seed}"
            folder.mkdir(parents=True)
            write(folder / "queue_status.json", dict(gpu=4, completed=[], failed=[], active_jobs={}))
        write(self.batch / "group_config.json", plan)
        self.assertEqual(summarize(self.batch)["source_paired_aggregate"], {})
        for seed, method, rmse in [(7, TR, 8), (42, TR, 9), (7, L1, 12)]:
            self.record(seed, method, rmse)
            self.pred.write_text(self.pred.read_text().replace("2,0.0,1", "2,0.0,0").replace("9,1.0,?", "9,1.0,1"))
            run = self.batch / f"seed{seed}" / method
            summary = read(run / "experiment_summary.json")
            init = dict(source_run=str(source / f"seed{seed}" / method),
                        source_checkpoint=summary["best_checkpoint"], sha256="a" * 64)
            write(run / "initialization.json", init)
            summary.update(epochs_completed=50, best_checkpoint=dict(epoch=23, step=23))
            write(run / "experiment_summary.json", summary)

        s = summarize(self.batch)
        self.assertEqual(s["source_paired_aggregate"][TR]["seeds"], [7, 42])
        self.assertEqual(s["source_paired_aggregate"][TR]["cmapss-v2_rmse"]["mean"], -1)
        self.assertEqual(s["source_paired_aggregate"][L1]["cmapss-v2_rmse"]["mean"], 1)
        self.assertEqual(s["paired_aggregate"][TR]["cmapss-v2_rmse"]["mean"], -4)
        self.assertAlmostEqual(s["source_deltas"][0]["tep_fpr"], -1 / 3)
        self.assertAlmostEqual(s["source_deltas"][0]["tep_macro_recall"], 1 / 20)
        self.assertEqual(read(source / "summary.json"), original)
        with (self.batch / "per_seed.csv").open() as f:
            row = next(csv.DictReader(f))
        self.assertEqual((row["source_best_epoch"], row["best_epoch"]), ("85", "23"))
        with (self.batch / "source_deltas.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 3)
        self.assertIn("相对原始 012", (self.batch / "comparison.md").read_text())
        for bad in (dict(source_run=str(source / "seed7" / TR)), dict(source_checkpoint=dict(epoch=100))):
            write(run / "initialization.json", dict(init, **bad))
            with self.assertRaisesRegex(ValueError, "Extension source mismatch"):
                summarize(self.batch)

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
        self.assertIn("tep_f1", rows[0])
        self.assertEqual(len(s["tep_faults"]), 12 * 21)

    def test_alarm_rates_and_invalid_outputs(self):
        self.record(7, TR, 10)
        summary = summarize(self.batch)
        row = summary["runs"][0]
        self.assertEqual(row["tep_fpr"], 1 / 3)
        self.assertEqual(row["tep_macro_recall"], 19 / 20)
        self.assertEqual(row["tep_recall_07"], 0)
        self.assertEqual(row["tep_recall_20"], 1)
        with (self.batch / "tep_faults.csv").open() as f:
            counts = list(csv.DictReader(f))
        self.assertEqual(counts[0]["invalid"], "1")
        self.assertEqual(counts[7]["invalid"], "1")

    def test_reject_changed_mapping_and_prediction_errors(self):
        self.record(7, L1, 9)
        original = self.pred.read_text()
        for bad in (original.replace("2,0.0", "2,1.0"), original + "2,0.0,0\n",
                    original.replace("2,0.0,1\n", "")):
            self.pred.write_text(bad)
            with self.assertRaises(ValueError):
                summarize(self.batch)
        self.pred.write_text(original)
        self.windows.write_text(self.windows.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            summarize(self.batch)
