"""Synthetic 013 queue transitions and validation horizons. No model or GPU required."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from batch013_report import summarize
from run_data_v2_comparison import read, write
from trcore.data import digest


TR, L1, L16 = METHODS = ["A__shared_private_grouped_uv", "A__lora1", "A__lora16"]
SEEDS = ("7", "42", "3407", "2025")


class Batch013ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name)
        tep = self.batch / "tep"
        tep.mkdir()
        windows = tep / "windows.csv"
        windows.write_text("split,index,faultNumber\n" + "".join(f"test,{n},{n}\n" for n in range(21)))
        write(tep / "summary.json", {"windows_sha256": digest(windows)})
        write(self.batch / "group_config.json", dict(methods=METHODS, seeds={s: dict(order=METHODS) for s in SEEDS},
                                                    data_root=str(self.batch), epochs=150))
        for seed in SEEDS:
            folder = self.batch / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(gpu=3, active_jobs={}, completed=[], failed=[]))

    def start(self, seed, method, pid=101):
        folder = self.batch / f"seed{seed}"
        job = dict(pid=pid, gpu=3, gpu_query_errors=0)
        state = read(folder / "queue_status.json")
        state["active_jobs"][method] = job
        write(folder / "queue_status.json", state)
        run = folder / f"{pid}_{method}_seed{seed}_stamp"
        run.mkdir()
        write(run / "device.json", {"pid": pid})
        return run

    def finish(self, run, method, failed=False):
        queue = run.parent / "queue_status.json"
        state = read(queue)
        job = dict(state["active_jobs"].pop(method), method=method)
        if failed:
            state["failed"].append(job)
        else:
            state["completed"].append(dict(job, run_dir=str(run)))
        write(queue, state)

    def record(self, run, epochs, rmse, winner=87):
        out = run if epochs == 150 else run / "at_100"
        (out / "test_outputs").mkdir(parents=True)
        fpr = int(epochs == 100)
        csv_path = out / "test_outputs/tep_predictions.csv"
        csv_path.write_text(f"sample_index,label,prediction\n0,0,{fpr}\n"
                            + "".join(f"{n},1,{int(n != 7)}\n" for n in range(1, 21)))
        metrics = {"cmapss-full": {"rmse": rmse, "mae": rmse - 2}, "cwru-v2": {"f1": .91}, "tep": {"f1": .9}}
        best = dict(step=winner * 3, epoch=winner, score=.1)
        records = [dict(epoch=i, step=i * 3, selection_score=.1 if i in (winner, winner + 1) else .2)
                   for i in range(1, epochs + 1)]
        write(out / "experiment_summary.json", dict(
            status="completed", early_stopped=False, epochs_completed=epochs, optimizer_steps=3 * epochs,
            test_metrics=metrics, best_checkpoint=best, epoch_records=records, trainable_parameters=1,
            peak_allocated_gib=2, training_seconds=10, mean_training_seconds_per_epoch=.1,
            mean_training_seconds_per_step=.1, training_loop_including_eval_save_seconds=12,
            test_seconds=1, total_experiment_seconds=13))
        write(out / "test_metrics.json", dict(checkpoint=best, tasks=metrics))
        write(out / "progress.json", dict(status="completed"))
        return out

    def test_active_run_requires_matching_pid_and_completed_marker(self):
        empty = summarize(self.batch)
        self.assertEqual((empty["completed_runs"], empty["at_100"]["expected_runs"]), (0, 12))
        old = self.start(7, TR)
        self.record(old, 100, 99)
        new = self.start(7, TR, pid=102)
        self.assertEqual(summarize(self.batch)["at_100"]["completed_runs"], 0)
        out = self.record(new, 100, 14)
        write(out / "progress.json", {"status": "running"})
        self.assertEqual(summarize(self.batch)["at_100"]["completed_runs"], 0)
        write(out / "progress.json", {"status": "completed"})
        s = summarize(self.batch)
        self.assertEqual(s["at_100"]["completed_runs"], 1)
        self.assertEqual(s["at_100"]["runs"][0]["cmapss-full_rmse"], 14)
        self.assertEqual(s["completed_runs"], 0)
        self.assertFalse(s["finished"])
        self.assertEqual(s["paired_deltas"], [])

    def test_same_seed_same_run_pairing_and_fault_diagnostics(self):
        tr = self.start(7, TR)
        self.record(tr, 100, 16)
        self.record(tr, 150, 14, winner=132)
        self.finish(tr, TR)
        self.record(self.start(42, L1), 100, 27)
        self.assertFalse(summarize(self.batch)["at_100"]["paired_aggregate"])
        l1 = self.start(7, L1)
        self.record(l1, 100, 18)
        s = summarize(self.batch)
        self.assertEqual(s["at_100"]["paired_aggregate"][TR]["seeds"], [7])
        self.assertEqual(s["at_100"]["paired_aggregate"][TR]["cmapss-full_rmse"]["mean"], -2)
        self.assertFalse(s["paired_aggregate"])
        self.assertAlmostEqual(s["runs"][0]["tep_macro_recall"], .95)
        self.assertEqual(s["paired_deltas"][0]["tep_fpr"], -1)
        self.assertEqual(s["horizon_aggregate"][TR]["cmapss-full_rmse"]["mean"], -2)
        self.assertEqual((s["paired_deltas"][0]["best_epoch_100"], s["paired_deltas"][0]["best_epoch_150"]),
                         (87, 132))
        self.assertEqual(s, read(self.batch / "summary.json"))
        self.assertEqual(read(self.batch / "at_100/summary.json"), s["at_100"])
        self.assertEqual(read(self.batch / "at_150/summary.json")["completed_runs"], 1)
        with (self.batch / "paired_deltas.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 1)
        for sub in ("at_100", "at_150"):
            folder = self.batch / sub
            self.assertIn("cmapss-full_rmse", (folder / "per_seed.csv").read_text())
            self.assertIn("连续训练 150 轮", (folder / "comparison.md").read_text())
            self.assertTrue((folder / "tep_faults.csv").is_file())

    def test_late_failure_and_successful_retry(self):
        for seed in SEEDS:
            for method in METHODS:
                run = self.start(seed, method)
                self.record(run, 100, 17)
                if seed == "7" and method == TR:
                    self.finish(run, TR, failed=True)
                else:
                    self.record(run, 150, 17)
                    self.finish(run, method)
        s = summarize(self.batch)
        self.assertTrue(s["at_100"]["complete"])
        self.assertTrue(s["finished"])
        self.assertFalse(s["complete"])
        self.assertEqual((s["failed_runs"], len(s["paired_deltas"])), (1, 11))
        run = self.start("7", TR, pid=102)
        self.record(run, 100, 15)
        self.record(run, 150, 14, winner=120)
        self.finish(run, TR)
        s = summarize(self.batch)
        self.assertTrue(s["complete"])
        self.assertEqual((s["completed_runs"], s["failed_runs"], len(s["tep_faults"])), (12, 0, 12 * 21))
        self.assertEqual(s["paired_aggregate"][TR]["n_seeds"], 4)
        self.assertAlmostEqual(s["horizon_aggregate"][TR]["cmapss-full_rmse"]["mean"], -.25)
        self.assertAlmostEqual(s["horizon_aggregate"][TR]["cmapss-full_rmse"]["sample_sd"], .5)

    def test_invalid_checkpoint_and_validation_winner_rejected(self):
        run = self.start(7, TR)
        out = self.record(run, 100, 12)
        test = read(out / "test_metrics.json")
        write(out / "test_metrics.json", dict(test, checkpoint={"epoch": 105}))
        with self.assertRaisesRegex(ValueError, "Inconsistent test"):
            summarize(self.batch)
        write(out / "test_metrics.json", test)
        details = read(out / "experiment_summary.json")
        details["epoch_records"][0]["selection_score"] = .01
        write(out / "experiment_summary.json", details)
        with self.assertRaisesRegex(ValueError, "validation winner"):
            summarize(self.batch)
