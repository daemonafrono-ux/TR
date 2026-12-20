import csv
from pathlib import Path
import tempfile
import unittest

from batch010_extended_report import (BASELINE, LSTM, SHARED_ONLY, SOURCES, TASKS, TR3, TR4,
                                      digest, read, summarize, write)


SEEDS = (7, 42, 3407, 2025)


class ExtendedReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)
        self.output = self.parent / "A_comparison"
        self.prepare(".")
        write(self.parent / "summary.json", {"historical": True})

    def prepare(self, name):
        root = self.parent / name
        lanes = {}
        for seed in SEEDS:
            folder = root / f"seed{seed}"
            folder.mkdir(parents=True)
            write(folder / "queue_status.json", dict(gpu=3, active_jobs={}, completed=[], failed=[]))
            order = list(SOURCES[name]) + (["C__lora1"] if name == "." else [])
            write(folder / "validation_manifest.json", dict(seed=seed))
            lanes[str(seed)] = dict(order=order, split_sha256=digest(folder / "validation_manifest.json"))
        write(root / "group_config.json", dict(seeds=lanes))

    def finish(self, name, method, seed, value=10.0):
        folder = self.parent / name / f"seed{seed}"
        path = folder / "queue_status.json"
        state = read(path)
        run = folder / method
        if value is None:
            state["failed"].append(dict(method=method))
        else:
            run.mkdir()
            write(run / "validation_manifest.json", dict(seed=seed))
            cfg = dict(seed=seed, split_seed=seed, name=method, tasks=list(TASKS),
                       output_mode="numeric_expectation", epochs=100,
                       selection_mode="equal_relative", early_stopping=False)
            if method == SHARED_ONLY:
                cfg.update(method="matrix_tr", sharing="ffn_cross", compute="grouped_uv",
                           layer_routing="none", task_layer_cores=False, tr_rank=4)
            write(run / "config.json", cfg)
            metrics = {"cmapss-v2": dict(rmse=value, mae=value - 1, invalid_rate=0),
                       "cwru-v2": dict(f1=.9), "psm-old": dict(f1=.95)}
            write(run / "experiment_summary.json", dict(
                status="completed", epochs_completed=100, early_stopped=False, optimizer_steps=100,
                best_checkpoint=dict(epoch=80, step=80), test_metrics=metrics, trainable_parameters=1,
                peak_allocated_gib=1, training_seconds=10, mean_training_seconds_per_epoch=.1,
                mean_training_seconds_per_step=.1, training_loop_including_eval_save_seconds=12,
                test_seconds=1, total_experiment_seconds=13))
            state["completed"].append(dict(method=method, run_dir=str(run)))
        write(path, state)
        return run

    def test_source_queues_only_and_missing_supplements(self):
        self.finish(".", "C__lora1", 7)
        for name in (".", "A_TR_ranks", "A_TR_sparse"):
            if name != ".":
                self.prepare(name)
            for seed in SEEDS:
                for method in SOURCES[name]:
                    self.finish(name, method, seed)
        initial = summarize(self.parent)
        self.assertEqual((initial["completed_runs"], initial["expected_runs"]), (32, 40))
        self.assertEqual({j["status"] for j in initial["pending"]}, {"unprepared"})
        self.assertFalse(initial["finished"])
        for name, method in (("A_TR_r3", TR3), ("A_LSTM", LSTM)):
            self.prepare(name)
            for seed in SEEDS:
                self.finish(name, method, seed)
        final = summarize(self.parent)
        self.assertTrue(final["complete"])
        self.assertEqual(final, read(self.output / "summary.json"))
        self.assertEqual(read(self.parent / "summary.json"), {"historical": True})
        with (self.output / "per_seed.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({(r["seed"], r["method"]) for r in rows}), 40)
        self.assertFalse(any(r["method"].startswith("C__") for r in rows))
        self.assertEqual(final["paired_aggregate"][LSTM]["n_seeds"], 4)
        self.assertNotIn(SHARED_ONLY, final["methods"])
        self.assertNotIn("shared_only_ablation", final)
        self.prepare("A_TR_shared_only")
        queued = summarize(self.parent)
        self.assertEqual((queued["expected_runs"], queued["pending_runs"]), (44, 4))
        self.assertEqual(queued["shared_only_ablation"]["paired_aggregate"]["n_seeds"], 0)
        for seed in SEEDS:
            self.finish("A_TR_shared_only", SHARED_ONLY, seed)
        extended = summarize(self.parent)
        self.assertTrue(extended["complete"])
        self.assertEqual(extended["completed_runs"], 44)
        self.assertEqual(extended["paired_aggregate"][SHARED_ONLY]["n_seeds"], 4)

    def test_shared_only_pairs_use_common_seeds_and_shared_private_reference(self):
        self.prepare("A_TR_shared_only")
        self.finish(".", TR4, 7, 12.0)
        self.finish(".", TR4, 3407, 10.0)
        self.finish("A_TR_shared_only", SHARED_ONLY, 7, 13.0)
        run = self.finish("A_TR_shared_only", SHARED_ONLY, 42, 8.0)
        result = summarize(self.parent)["shared_only_ablation"]
        self.assertEqual((result["method"], result["baseline"]), (SHARED_ONLY, TR4))
        self.assertEqual(result["paired_aggregate"]["seeds"], [7])
        self.assertEqual(result["paired_deltas"][0]["cmapss-v2_rmse"], 1.0)
        self.finish(".", TR4, 42, 11.0)
        result = summarize(self.parent)["shared_only_ablation"]
        self.assertEqual(result["paired_aggregate"]["seeds"], [7, 42])
        self.assertEqual(result["paired_aggregate"]["cmapss-v2_rmse"]["mean"], -1.0)
        report = (self.output / "comparison.md").read_text()
        self.assertIn("纯共享 TR4 − Shared-Private TR4", report)
        self.assertIn("-1.0000 ± 2.8284", report)
        cfg = read(run / "config.json")
        for drift in (dict(layer_routing="shared_private"), dict(task_layer_cores=True), dict(tr_rank=3)):
            write(run / "config.json", dict(cfg, **drift))
            with self.assertRaisesRegex(ValueError, "protocol"):
                summarize(self.parent)

    def test_retry_and_matched_seeds(self):
        self.prepare("A_TR_r3")
        self.finish(".", BASELINE, 7, 12.0)
        self.finish("A_TR_r3", TR3, 42, 9.0)
        self.finish("A_TR_r3", TR3, 7, None)
        initial = summarize(self.parent)
        self.assertEqual(initial["failed_runs"], 1)
        self.assertNotIn(TR3, initial["paired_aggregate"])
        self.finish("A_TR_r3", TR3, 7, 10.0)
        updated = summarize(self.parent)
        self.assertEqual(updated["failed_runs"], 0)
        self.assertEqual(updated["paired_aggregate"][TR3]["seeds"], [7])
        self.assertEqual(updated["paired_aggregate"][TR3]["cmapss-v2_rmse"],
                         {"mean": -2.0, "sample_sd": None})
        self.finish(".", BASELINE, 42, 9.0)
        summarize(self.parent)
        self.assertIn("-1.0000 ± 1.4142", (self.output / "comparison.md").read_text())

    def test_reject_unfinished_and_changed_split(self):
        run = self.finish(".", BASELINE, 42)
        path = run / "experiment_summary.json"
        original = read(path)
        for invalid in (dict(epochs_completed=99), dict(status="running"), dict(early_stopped=True)):
            write(path, dict(original, **invalid))
            with self.assertRaises(ValueError):
                summarize(self.parent)
        write(path, original)
        write(run / "validation_manifest.json", dict(seed=7))
        with self.assertRaises(ValueError):
            summarize(self.parent)
