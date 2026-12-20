"""Exercise prepared, partially completed and finished 014 queues without training."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from batch014_report import summarize
from run_data_v2_comparison import read, write
from trcore.data import digest


SP, L1, L16 = METHODS = ["A__shared_private_grouped_uv", "A__lora1", "A__lora16"]
TASKS = ["cwru-v4", "cmapss-v4", "tep-v4"]
SEEDS = ("7", "42", "3407", "2025")


class Batch014ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name)
        plan = dict(methods=METHODS, seeds={}, tasks=TASKS, epochs=100, expected_runs=12,
                    test_sizes=dict(zip(TASKS, [3611, 248, 42000])))
        for seed in SEEDS:
            folder = self.batch / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(gpu=3, active_jobs={}, completed=[], failed=[]))
            manifest = folder / "validation_manifest.json"
            write(manifest, dict(seed=int(seed)))
            plan["seeds"][seed] = dict(order=METHODS, split_sha256=digest(manifest))
        write(self.batch / "group_config.json", plan)

    def complete(self, seed, method, rmse=16):
        folder = self.batch / f"seed{seed}"
        run = folder / method
        (run / "checkpoints").mkdir(parents=True)
        write(run / "config.json", dict(name=method, seed=int(seed), tasks=TASKS))
        write(run / "validation_manifest.json", dict(seed=int(seed)))
        best = dict(epoch=40, step=120, score=.1, file="checkpoint-120.pt")
        write(run / "checkpoints/index.json", dict(best=best))
        (run / "checkpoints" / best["file"]).touch()
        write(run / "progress.json", dict(status="completed", best=best, epochs_completed=100, optimizer_steps=300))
        records = [dict(epoch=i, step=i * 3, selection_score=.1 if i in (40, 41) else .2) for i in range(1, 101)]
        metrics = {"cwru-v4": dict(f1=.9, acc=95., samples=3611),
                   "cmapss-v4": dict(rmse=rmse, mae=rmse - 3, samples=248),
                   "tep-v4": dict(f1=.8, acc=87 if method == SP else 85, samples=42000)}
        write(run / "experiment_summary.json", dict(
            status="completed", early_stopped=False, epochs_completed=100, optimizer_steps=300,
            selection_policy=dict(mode="equal_relative", rul_references={"cmapss-v4": 40}),
            test_metrics=metrics, best_checkpoint=best, epoch_records=records, trainable_parameters=1,
            peak_allocated_gib=2, training_seconds=10, mean_training_seconds_per_epoch=.1,
            mean_training_seconds_per_step=.1, training_loop_including_eval_save_seconds=12,
            test_seconds=1, total_experiment_seconds=13))
        write(run / "test_metrics.json", dict(checkpoint=best, tasks=metrics))
        state = read(folder / "queue_status.json")
        state["completed"].append(dict(method=method, run_dir=str(run)))
        write(folder / "queue_status.json", state)
        return run

    def test_prepared_and_partial_pairing(self):
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["expected_runs"], s["complete"]), (0, 12, False))
        self.assertIn("0/12", (self.batch / "comparison.md").read_text())
        self.complete(7, SP, 12)
        self.complete(42, L1, 30)
        self.assertEqual(summarize(self.batch)["paired_deltas"], [])
        self.complete(7, L1, 18)
        path = self.batch / "seed7/queue_status.json"
        state = read(path)
        state.update(active_jobs={L16: {"pid": 1234}}, failed=[dict(method=L16)])
        write(path, state)
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"], s["finished"]), (3, 0, False))
        self.assertAlmostEqual(s["runs"][0]["test_relative_error"], .2)
        self.assertEqual(s["paired_aggregate"][L1]["seeds"], [7])
        self.assertAlmostEqual(s["paired_deltas"][0]["test_relative_error"], -.05)
        self.assertEqual(s["paired_deltas"][0]["tep-v4_acc"], 2)
        self.assertEqual(s, read(self.batch / "summary.json"))
        with (self.batch / "paired_deltas.csv").open() as stream:
            pair, = csv.DictReader(stream)
            self.assertEqual((pair["method"], pair["baseline"]), (SP, L1))

    def test_failed_then_retried(self):
        for seed in SEEDS:
            for method in METHODS:
                if (seed, method) != ("42", L16):
                    self.complete(seed, method)
        path = self.batch / "seed42/queue_status.json"
        write(path, dict(read(path), failed=[dict(method=L16, error="interrupted")]))
        s = summarize(self.batch)
        self.assertEqual((s["finished"], s["complete"], s["failed_runs"]), (True, False, 1))
        self.complete(42, L16, 20)
        s = summarize(self.batch)
        self.assertTrue(s["complete"])
        self.assertEqual((s["completed_runs"], s["failed_runs"], len(s["paired_deltas"])), (12, 0, 8))
        self.assertEqual(s["paired_aggregate"][L16]["cmapss-v4_rmse"], dict(mean=-1., sample_sd=2.))

    def test_inconsistent_results_excluded_without_stopping_queue(self):
        run = self.complete(7, SP)
        test = run / "test_metrics.json"
        write(test, dict(read(test), checkpoint={"epoch": 105}))
        run = self.complete(42, SP)
        details = read(run / "experiment_summary.json")
        details["epoch_records"][0]["selection_score"] = .01
        write(run / "experiment_summary.json", details)
        run = self.complete(3407, L1)
        (run / "checkpoints/checkpoint-120.pt").unlink()
        self.complete(2025, L16)
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"], s["complete"]), (1, 3, False))
        self.assertEqual(list(s["aggregate"]), [L16])
        self.assertTrue(all(j["status"] == "invalid_result" for j in s["failed"]))
        self.assertIn("validation winner", s["failed"][1]["error"])
