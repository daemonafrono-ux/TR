"""Exercise prepared, partially completed and finished 015 queues without training."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from batch015_report import summarize
from run_data_v2_comparison import read, write
from trcore.data import digest


SP, L1, L16, SHARED, R3 = METHODS = [
    "A__shared_private_grouped_uv", "A__lora1", "A__lora16",
    "A__ffn_cross_grouped_uv", "A__shared_private_grouped_uv_r3",
]
TASKS = ["cwru-v4", "cmapss-full", "tep-v4"]
SEEDS = ("7", "42", "3407", "2025")
CODED = "A__shared_private_grouped_uv_coded"
PARAMS = dict(zip(METHODS + [CODED], [452928, 427776, 6510336, 443136, 264768, 452928]))


class Batch015ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name)
        plan = dict(methods=METHODS, seeds={}, tasks=TASKS, epochs=100, expected_runs=20,
                    test_sizes=dict(zip(TASKS, [3611, 707, 42000])))
        for seed in SEEDS:
            folder = self.batch / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(gpu=3, active_jobs={}, completed=[], failed=[]))
            manifest = folder / "validation_manifest.json"
            write(manifest, dict(seed=int(seed)))
            plan["seeds"][seed] = dict(order=METHODS, split_sha256=digest(manifest), steps_per_epoch=3)
        write(self.batch / "group_config.json", plan)

    def extend(self, output=None):
        plan = read(self.batch / "group_config.json")
        plan["methods"].append(CODED)
        plan["expected_runs"] = 24
        for lane in plan["seeds"].values():
            lane["order"].append(CODED)
        write((output or self.batch) / "group_config.json", plan)

    def complete(self, seed, method, rmse=16, queue=None):
        folder = (queue or self.batch) / f"seed{seed}"
        run = folder / method
        (run / "checkpoints").mkdir(parents=True)
        cfg = dict(name=method, seed=int(seed), split_seed=int(seed), tasks=TASKS,
                   output_mode="numeric_expectation")
        if method in (L1, L16):
            rank = 1 if method == L1 else 16
            cfg.update(method=f"lora{rank}", lora_rank=rank, lora_alpha=2 * rank)
        else:
            cfg.update(method="matrix_tr", sharing="ffn_cross", compute="grouped_uv",
                       tr_rank=3 if method == R3 else 4, task_layer_cores=False,
                       layer_routing="none" if method == SHARED else "shared_private")
        if method == CODED:
            cfg["ffn_closure_code"] = "stack_sign"
        write(run / "config.json", cfg)
        write(run / "validation_manifest.json", dict(seed=int(seed)))
        best = dict(epoch=40, step=120, score=.1, file="checkpoint-120.pt")
        write(run / "checkpoints/index.json", dict(best=best))
        (run / "checkpoints" / best["file"]).touch()
        write(run / "progress.json", dict(status="completed", best=best, epochs_completed=100, optimizer_steps=300))
        records = [dict(epoch=i, step=i * 3, selection_score=.1 if i in (40, 41) else .2) for i in range(1, 101)]
        metrics = {"cwru-v4": dict(f1=.9, acc=95., samples=3611),
                   "cmapss-full": dict(rmse=rmse, mae=rmse - 3, samples=707),
                   "tep-v4": dict(f1=.8, acc=87 if method == SP else 85, samples=42000)}
        write(run / "experiment_summary.json", dict(
            status="completed", early_stopped=False, epochs_completed=100, optimizer_steps=300,
            selection_policy=dict(mode="equal_relative", rul_references={"cmapss-full": 40}),
            test_metrics=metrics, best_checkpoint=best, epoch_records=records, trainable_parameters=PARAMS[method],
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
        self.assertEqual((s["completed_runs"], s["expected_runs"], s["complete"]), (0, 20, False))
        self.assertIn("0/20", (self.batch / "comparison.md").read_text())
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
        self.assertEqual((s["completed_runs"], s["failed_runs"], len(s["paired_deltas"])), (20, 0, 16))
        self.assertEqual(s["paired_aggregate"][L16]["cmapss-full_rmse"], dict(mean=-1., sample_sd=2.))
        self.assertEqual(list(s["paired_aggregate"]), METHODS[1:])
        for method in (SHARED, R3):
            self.assertEqual(s["paired_aggregate"][method]["seeds"], list(map(int, SEEDS)))

    def test_coding_pairs_only_common_seeds_and_uses_coded_minus_original(self):
        self.complete(7, SP, 18)
        self.assertEqual(summarize(self.batch)["completed_runs"], 1)
        self.assertNotIn("编码 SP-TR4", (self.batch / "comparison.md").read_text())
        self.extend()
        self.complete(42, CODED, 20)
        self.assertEqual(summarize(self.batch)["paired_deltas"], [])
        self.complete(7, CODED, 12)
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["expected_runs"]), (3, 24))
        self.assertEqual(s["paired_aggregate"][SP]["seeds"], [7])
        pair, = s["paired_deltas"]
        self.assertEqual((pair["seed"], pair["method"], pair["baseline"]), (7, CODED, SP))
        self.assertAlmostEqual(pair["test_relative_error"], -.05)
        self.assertEqual(pair["tep-v4_acc"], -2)
        self.assertIn("编码 SP-TR4 − Shared-Private TR4", (self.batch / "comparison.md").read_text())

    def test_supplement_merges_results_and_preserves_live_original_report(self):
        self.complete(7, SP, 18)
        summarize(self.batch)
        reports = ["summary.json", "per_seed.csv", "paired_deltas.csv", "comparison.md"]
        original = {name: (self.batch / name).read_bytes() for name in reports}
        coded = self.batch / "coded"
        (coded / "seed7").mkdir(parents=True)
        self.extend(coded)
        self.assertEqual(summarize(self.batch)["expected_runs"], 24)
        path = coded / "seed7/queue_status.json"
        write(path, dict(gpu=3, active_jobs={}, completed=[], failed=[dict(method=CODED), dict(method=L1)]))
        self.assertEqual(summarize(self.batch)["failed_runs"], 1)
        write(path, dict(read(path), active_jobs={CODED: {"pid": 123}}))
        self.assertEqual(summarize(self.batch)["failed_runs"], 0)
        write(path, dict(read(path), active_jobs={}))
        self.complete(7, CODED, 12, queue=coded)
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"], s["expected_runs"]), (2, 0, 24))
        self.assertEqual(s, read(coded / "summary.json"))
        self.assertAlmostEqual(s["paired_aggregate"][SP]["test_relative_error"]["mean"], -.05)
        for name, data in original.items():
            self.assertEqual((self.batch / name).read_bytes(), data)
            self.assertTrue((coded / name).is_file())

    def test_extended_plan_complete(self):
        self.extend()
        for seed in SEEDS:
            for method in METHODS + [CODED]:
                self.complete(seed, method)
        s = summarize(self.batch)
        self.assertTrue(s["complete"])
        self.assertEqual((s["completed_runs"], s["failed_runs"], len(s["paired_deltas"])), (24, 0, 20))
        self.assertEqual(list(s["paired_aggregate"]), METHODS[1:] + [SP])
        for values in s["paired_aggregate"].values():
            self.assertEqual(values["seeds"], list(map(int, SEEDS)))

    def test_reject_mislabelled_coding(self):
        self.extend()
        for seed, method, code in [(7, SP, "stack_sign"), (7, CODED, None), (42, CODED, "none"),
                                    (3407, CODED, "unknown"), (2025, SP, "none")]:
            path = self.complete(seed, method) / "config.json"
            cfg = read(path)
            if code is None:
                del cfg["ffn_closure_code"]
            else:
                cfg["ffn_closure_code"] = code
            write(path, cfg)
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"], s["paired_deltas"]), (1, 4, []))
        self.assertEqual(s["aggregate"][SP]["seeds"], [2025])

    def test_ablation_drift_and_wrong_test_split(self):
        for method, change in ((SHARED, dict(layer_routing="shared_private")), (R3, dict(tr_rank=4))):
            path = self.complete(7, method) / "config.json"
            write(path, dict(read(path), **change))
        path = self.complete(7, SP) / "experiment_summary.json"
        write(path, dict(read(path), trainable_parameters=PARAMS[SHARED]))
        run = self.complete(7, L16)
        for filename, key in (("experiment_summary.json", "test_metrics"), ("test_metrics.json", "tasks")):
            obj = read(run / filename)
            obj[key]["cmapss-full"]["samples"] = 248
            write(run / filename, obj)
        self.complete(7, L1)
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"], s["paired_deltas"]), (1, 4, []))
        self.assertEqual(list(s["aggregate"]), [L1])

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
