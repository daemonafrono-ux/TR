"""Exercise 016 reports in temporary queues without training or touching live runs."""

import csv
import unittest
from unittest.mock import patch

import test_batch015_report as legacy
from batch015_report import CODED, L1, L16, R3, SHARED, SP
from batch016_report import CODED_METHODS, DPCC, DPCC_METHODS, METHODS, summarize, summarize_coded
from batch016_report import R1, R1_METHODS, summarize_r1
from run_data_v2_comparison import read, write
from trcore.data import digest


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

    def prepare_dpcc(self):
        extra = self.batch / "dpcc"
        extra.mkdir()
        plan = dict(read(self.plan), methods=list(DPCC_METHODS), expected_runs=24)
        checks = []
        for seed, lane in plan["seeds"].items():
            lane["order"] = list(DPCC_METHODS)
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(gpu=3, active_jobs={}, completed=[], failed=[]))
            cfg = read(self.batch / f"seed{seed}" / SP / "config.json")
            cfg["warmup_ratio"] = .1
            checks.append(dict(seed=int(seed), name=SP, config=cfg))
        write(self.batch / "protocol_checks.json", checks)
        write(extra / "protocol_checks.json", [dict(seed=row["seed"], name=DPCC,
              config=dict(row["config"], name=DPCC, dpcc=True)) for row in checks])
        plan["dpcc"] = dict(protocol_checks_sha256=digest(extra / "protocol_checks.json"))
        write(extra / "group_config.json", plan)
        return extra

    def finish_dpcc(self, seed, rmse=12):
        extra = self.batch / "dpcc"
        run = self.batch / f"seed{seed}" / DPCC
        self.fixture.complete(seed, SP, rmse, queue=extra).rename(run)
        queue = extra / f"seed{seed}/queue_status.json"
        write(queue, dict(read(queue), completed=[dict(method=DPCC, run_dir=str(run))]))
        checked = next(r for r in read(extra / "protocol_checks.json") if r["seed"] == int(seed))
        write(run / "config.json", checked["config"])
        write(run / "device.json", read(run.parent / SP / "device.json"))
        path = run / "experiment_summary.json"
        result = read(path)
        refs = ["cwru-v4/0HP", "cwru-v4/1HP", "cwru-v4/2HP", "cmapss-full", "tep-v4"]
        result["dpcc"] = result["epoch_records"][-1]["dpcc"] = dict(
            steps=270, active_steps=270, warmup_steps=30, refresh_interval=64, refreshes=5,
            reference_batch_size=20, reference_counts=dict.fromkeys(refs, 5),
            beta=.9, penalty=1., norm_cap_ratio=.1)
        write(path, result)
        return run

    def prepare_coded(self):
        extra = self.batch / "stack_sign"
        extra.mkdir()
        plan = dict(read(self.batch / "dpcc/group_config.json"), methods=list(CODED_METHODS), expected_runs=28)
        for seed, lane in plan["seeds"].items():
            lane["order"] = list(CODED_METHODS)
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(gpu=3, active_jobs={}, completed=[], failed=[]))
        write(extra / "protocol_checks.json", [
            dict(seed=r["seed"], name=CODED, config=dict(r["config"], name=CODED, ffn_closure_code="stack_sign"))
            for r in read(self.batch / "protocol_checks.json") if r["name"] == SP])
        plan["coded"] = dict(protocol_checks_sha256=digest(extra / "protocol_checks.json"))
        write(extra / "group_config.json", plan)
        return extra

    def finish_coded(self, seed, rmse=18):
        extra = self.batch / "stack_sign"
        run = self.batch / f"seed{seed}" / CODED
        self.fixture.complete(seed, CODED, rmse, queue=extra).rename(run)
        queue = extra / f"seed{seed}/queue_status.json"
        write(queue, dict(read(queue), completed=[dict(method=CODED, run_dir=str(run))]))
        checked = next(r for r in read(extra / "protocol_checks.json") if r["seed"] == int(seed))
        write(run / "config.json", checked["config"])
        write(run / "device.json", read(run.parent / SP / "device.json"))
        return run

    def prepare_r1(self):
        extra = self.batch / "sp_tr1"
        extra.mkdir()
        plan = dict(read(self.batch / "stack_sign/group_config.json"), methods=list(R1_METHODS), expected_runs=32)
        for seed, lane in plan["seeds"].items():
            lane["order"] = list(R1_METHODS)
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(gpu=3, active_jobs={}, completed=[], failed=[]))
        write(extra / "protocol_checks.json", [
            dict(seed=r["seed"], name=R1, config=dict(r["config"], name=R1, tr_rank=1))
            for r in read(self.batch / "protocol_checks.json") if r["name"] == SP])
        plan["sp_tr1"] = dict(protocol_checks_sha256=digest(extra / "protocol_checks.json"))
        write(extra / "group_config.json", plan)
        return extra

    def finish_r1(self, seed):
        extra = self.batch / "sp_tr1"
        with patch.dict(legacy.PARAMS, {R1: 49728}):
            run = self.fixture.complete(seed, R1, 19, queue=extra)
        checked = next(r for r in read(extra / "protocol_checks.json") if r["seed"] == int(seed))
        write(run / "config.json", checked["config"])
        write(run / "device.json", read(self.batch / f"seed{seed}" / SP / "device.json"))
        return run

    def test_r1_combined_report_preserves_earlier_reports(self):
        self.assertEqual(R1_METHODS, (*CODED_METHODS, "A__shared_private_grouped_uv_r1"))
        for seed in legacy.SEEDS:
            for method in METHODS:
                self.complete(seed, method)
        parent = summarize(self.batch)
        dpcc = self.prepare_dpcc()
        for seed in legacy.SEEDS:
            self.finish_dpcc(seed)
        summarize(self.batch)
        coded = self.prepare_coded()
        for seed in legacy.SEEDS:
            self.finish_coded(seed)
        seven = summarize(self.batch)
        original = {d / f: (d / f).read_bytes() for d in (self.batch, dpcc, coded)
                    for f in ("per_seed.csv", "paired_deltas.csv", "comparison.md", "summary.json")}
        extra = self.prepare_r1()
        pending = summarize(self.batch)
        self.assertEqual((pending["completed_runs"], pending["expected_runs"], pending["finished"]), (28, 32, False))
        for seed in legacy.SEEDS:
            self.finish_r1(seed)
        s = summarize_r1(self.batch)
        self.assertTrue(s["complete"])
        self.assertEqual((s["completed_runs"], len(s["paired_deltas"])), (32, 28))
        self.assertEqual(s, summarize(self.batch))
        self.assertEqual(s, read(extra / "summary.json"))
        self.assertEqual(s["aggregate"][R1]["trainable_parameters"]["mean"], 49728)
        self.assertEqual(s["paired_aggregate"][R1]["cmapss-full_rmse"]["mean"], 3.)
        self.assertEqual(s["paired_aggregate"][R1]["seeds"], list(map(int, legacy.SEEDS)))
        self.assertEqual({k: v for k, v in s["paired_aggregate"].items() if k != R1}, seven["paired_aggregate"])
        report = (extra / "comparison.md").read_text().split("## 同种子差值 · SP-TR1 减去原 SP-TR4")[1]
        self.assertIn("SP-TR1 − Shared-Private TR4", report)
        self.assertIn("49,728", report)
        self.assertIn("452,928", report)
        self.assertNotIn("两者均有", report)
        for path, before in original.items():
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(seven, summarize_coded(self.batch))
        self.assertEqual(parent, summarize(self.batch, include_dpcc=False))

    def test_r1_rejects_wrong_rank_count_and_protocol(self):
        for seed in legacy.SEEDS:
            self.complete(seed, SP)
        self.prepare_dpcc()
        self.prepare_coded()
        extra = self.prepare_r1()
        for seed, filename, change in ((7, "config.json", dict(tr_rank=4)),
                                       (42, "experiment_summary.json", dict(trainable_parameters=452928))):
            path = self.finish_r1(seed) / filename
            write(path, dict(read(path), **change))
        s = summarize(self.batch)
        self.assertEqual((s["failed_runs"], s["completed_runs"], s["paired_deltas"]), (2, 4, []))
        checks = extra / "protocol_checks.json"
        rows = read(checks)
        rows[0]["config"]["tr_rank"] = 3
        write(checks, rows)
        with self.assertRaisesRegex(ValueError, "protocol checks"):
            summarize(self.batch)
        plan = extra / "group_config.json"
        write(plan, dict(read(plan), sp_tr1=dict(protocol_checks_sha256=digest(checks))))
        with self.assertRaisesRegex(ValueError, "original 016"):
            summarize(self.batch)

    def test_stack_sign_preserves_parent_reports_and_keeps_both_pairs_separate(self):
        for seed in legacy.SEEDS:
            for method in METHODS:
                self.complete(seed, method)
        parent = summarize(self.batch)
        dpcc = self.prepare_dpcc()
        self.finish_dpcc(7)
        summarize(self.batch)
        original = {d / f: (d / f).read_bytes() for d in (self.batch, dpcc)
                    for f in ("per_seed.csv", "paired_deltas.csv", "comparison.md", "summary.json")}
        extra = self.prepare_coded()
        self.finish_coded(42)
        s = summarize_coded(self.batch)
        self.assertEqual((s["completed_runs"], s["expected_runs"], s["finished"]), (22, 28, False))
        self.assertEqual(s["paired_aggregate"][DPCC]["seeds"], [7])
        self.assertEqual(s["paired_aggregate"][CODED]["seeds"], [42])
        self.assertEqual(summarize(self.batch), s)
        for seed in legacy.SEEDS:
            if seed != "7":
                self.finish_dpcc(seed)
            if seed != "42":
                self.finish_coded(seed)
        s = summarize(self.batch)
        self.assertTrue(s["complete"])
        self.assertEqual(s["methods"], list(CODED_METHODS))
        self.assertEqual((s["completed_runs"], len(s["paired_deltas"])), (28, 24))
        self.assertEqual(list(s["paired_aggregate"]), [L1, L16, SHARED, R3, DPCC, CODED])
        for method, delta in ((DPCC, -4.), (CODED, 2.)):
            stats = s["paired_aggregate"][method]
            self.assertEqual(stats["seeds"], list(map(int, legacy.SEEDS)))
            self.assertEqual(stats["cmapss-full_rmse"], dict(mean=delta, sample_sd=0.))
            rows = [p for p in s["paired_deltas"] if p["method"] == method]
            self.assertEqual([(p["baseline"], p["cmapss-full_rmse"]) for p in rows], [(SP, delta)] * 4)
        report = (extra / "comparison.md").read_text()
        for label in ("28/28", "编码 SP-TR4 − Shared-Private TR4", "DPCC-SP-TR4 − Shared-Private TR4", "SP − LoRA1"):
            self.assertIn(label, report)
        self.assertEqual(s, read(extra / "summary.json"))
        for name, count in (("per_seed.csv", 28), ("paired_deltas.csv", 24)):
            with (extra / name).open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        for path, before in original.items():
            self.assertEqual(path.read_bytes(), before)
        self.assertFalse((self.batch / "coded").exists())
        self.assertEqual(summarize(self.batch, include_dpcc=False), parent)

    def test_stack_sign_rejects_protocol_drift_and_ignores_foreign_status_entries(self):
        for seed in legacy.SEEDS:
            self.complete(seed, SP)
        self.prepare_dpcc()
        self.finish_dpcc(7)
        extra = self.prepare_coded()
        for seed, changes in ((7, dict(dpcc=True)), (42, dict(ffn_closure_code="none")),
                              (3407, dict(warmup_ratio=.2))):
            cfg = self.finish_coded(seed) / "config.json"
            write(cfg, dict(read(cfg), **changes))
        queue = extra / "seed2025/queue_status.json"
        write(queue, dict(read(queue), active_jobs={CODED: {}}, failed=[dict(method=CODED), dict(method=DPCC)]))
        s = summarize_coded(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"]), (5, 3))
        self.assertEqual(list(s["paired_aggregate"]), [DPCC])
        checks = extra / "protocol_checks.json"
        rows = read(checks)
        rows[0]["config"]["dpcc"] = True
        write(checks, rows)
        with self.assertRaisesRegex(ValueError, "protocol checks"):
            summarize(self.batch)
        plan = extra / "group_config.json"
        write(plan, dict(read(plan), coded=dict(protocol_checks_sha256=digest(checks))))
        with self.assertRaisesRegex(ValueError, "original 016"):
            summarize(self.batch)
        self.assertEqual(read(extra / "summary.json"), s)

    def test_dpcc_supplement_combines_verified_runs_and_preserves_parent(self):
        for seed in legacy.SEEDS:
            for method in METHODS:
                self.complete(seed, method, rmse=16)
        parent = summarize(self.batch)
        original = {f: (self.batch / f).read_bytes() for f in
                    ["per_seed.csv", "paired_deltas.csv", "comparison.md", "summary.json"]}
        extra = self.prepare_dpcc()
        self.assertEqual(summarize(self.batch, include_dpcc=False), parent)
        self.assertEqual(summarize(self.batch)["completed_runs"], 20)
        self.finish_dpcc(7)
        s = summarize(self.batch)
        self.assertEqual(s["paired_aggregate"][SP]["seeds"], [7])
        self.assertEqual(s["paired_aggregate"][SP]["cmapss-full_rmse"]["mean"], -4.)
        for seed in legacy.SEEDS[1:]:
            self.finish_dpcc(seed)
        s = summarize(self.batch)
        self.assertTrue(s["complete"])
        self.assertEqual((s["completed_runs"], len(s["paired_deltas"])), (24, 20))
        self.assertEqual(s["methods"], list(DPCC_METHODS))
        self.assertEqual(s["paired_aggregate"][SP]["seeds"], list(map(int, legacy.SEEDS)))
        self.assertEqual(s, read(extra / "summary.json"))
        report = (extra / "comparison.md").read_text()
        self.assertIn("DPCC-SP-TR4 − Shared-Private TR4", report)
        self.assertNotIn("编码 SP-TR4", report)
        for f, before in original.items():
            self.assertTrue((extra / f).is_file())
            self.assertEqual((self.batch / f).read_bytes(), before)

    def test_dpcc_reject_mislabelling_protocol_drift_and_missing_diagnostics(self):
        for seed in legacy.SEEDS:
            self.complete(seed, SP)
        extra = self.prepare_dpcc()
        for seed, file, changes in (
            (7, "config.json", dict(dpcc=False)),
            (42, "config.json", dict(train_precision="fp32")),
            (3407, "experiment_summary.json", dict(trainable_parameters=123)),
            (2025, "experiment_summary.json", dict(dpcc={})),
        ):
            path = self.finish_dpcc(seed) / file
            write(path, dict(read(path), **changes))
        path = self.batch / "seed7" / SP / "config.json"
        write(path, dict(read(path), dpcc=True))
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"], s["paired_deltas"]), (3, 5, []))
        write(extra / "protocol_checks.json", [])
        with self.assertRaisesRegex(ValueError, "protocol checks"):
            summarize(self.batch)
        self.assertEqual(read(extra / "summary.json"), s)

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
