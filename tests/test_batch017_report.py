"""Exercise a single seven-method 017 queue per seed using temporary files."""

import csv
import unittest
from unittest.mock import patch

import test_batch015_report as legacy
from batch015_report import CODED, L1, L16, R3, SHARED, SP
from batch016_report import CODED_METHODS, DEVICE, DPCC
from batch017_report import METHODS, PROTOCOL, summarize
from run_data_v2_comparison import read, write
from trcore.config import Config
from trcore.data import digest


class Batch017ReportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = legacy.Batch015ReportTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.batch = self.fixture.batch
        self.plan = self.batch / "group_config.json"
        self.checks = self.batch / "protocol_checks.json"
        plan = dict(read(self.plan), batch_dir=str(self.batch), methods=list(METHODS),
                    expected_runs=28, **PROTOCOL)
        checks = []
        for seed, lane in plan["seeds"].items():
            folder = self.batch / f"seed{seed}"
            gpu = {"7": 3, "2025": 4, "3407": 5, "42": 6}[seed]
            lane.update(gpu=gpu, gpu_uuid=f"GPU-{gpu}", order=list(METHODS), commands={})
            state = folder / "queue_status.json"
            write(state, dict(read(state), gpu=gpu, status="prepared", order=list(METHODS), seed=int(seed)))
            for name in METHODS:
                lane["commands"][name] = ["train.py", "--name", name, "--prompt-length", "0"]
                cfg = Config(name=name, seed=int(seed), split_seed=int(seed), tasks=tuple(legacy.TASKS),
                             gpu=lane["gpu_uuid"], save_root=str(folder), early_stopping=False,
                             split_manifest=str(folder / "validation_manifest.json"), prompt_length=0,
                             output_mode="numeric_expectation", train_precision="bf16")
                if name in (L1, L16):
                    cfg.lora_rank = 1 if name == L1 else 16
                    cfg.lora_alpha = 2 * cfg.lora_rank
                    cfg.method = f"lora{cfg.lora_rank}"
                else:
                    cfg.compute = "grouped_uv"
                    cfg.tr_rank = 3 if name == R3 else 4
                    cfg.layer_routing = "none" if name == SHARED else "shared_private"
                    cfg.dpcc = name == DPCC
                    cfg.ffn_closure_code = "stack_sign" if name == CODED else "none"
                checks.append(dict(seed=int(seed), name=name, config=cfg.validate().to_dict()))
        write(self.checks, checks)
        write(self.plan, dict(plan, protocol_checks_sha256=digest(self.checks)))

    def complete(self, seed, method, rmse=16):
        with patch.dict(legacy.PARAMS, {DPCC: legacy.PARAMS[SP]}):
            run = self.fixture.complete(seed, method, rmse)
        cfg = next(r["config"] for r in read(self.checks) if (r["seed"], r["name"]) == (int(seed), method))
        write(run / "config.json", cfg)
        write(run / "device.json", DEVICE)
        if method == DPCC:
            path = run / "experiment_summary.json"
            details = read(path)
            refs = ["cwru-v4/0HP", "cwru-v4/1HP", "cwru-v4/2HP", "cmapss-full", "tep-v4"]
            details["dpcc"] = details["epoch_records"][-1]["dpcc"] = dict(
                steps=270, active_steps=270, warmup_steps=30, refresh_interval=64, refreshes=5,
                reference_batch_size=20, reference_counts=dict.fromkeys(refs, 5),
                beta=.9, penalty=1., norm_cap_ratio=.1)
            write(path, details)
        return run

    def test_prepared_partial_and_completed(self):
        self.assertEqual(METHODS, CODED_METHODS)
        empty = summarize(self.batch)
        self.assertEqual((empty["completed_runs"], empty["expected_runs"], empty["finished"]), (0, 28, False))
        self.assertEqual((empty["prompt_length"], empty["train_precision"], empty["eval_precision"]),
                         (0, "bf16", "fp32"))
        self.complete(7, SP)
        self.complete(7, DPCC, 12)
        self.complete(42, CODED, 18)
        partial = summarize(self.batch)
        self.assertEqual((partial["completed_runs"], partial["failed_runs"]), (3, 0))
        self.assertEqual(list(partial["paired_aggregate"]), [DPCC])
        self.assertEqual(partial["paired_aggregate"][DPCC]["seeds"], [7])
        for seed in legacy.SEEDS:
            for method in METHODS:
                if (seed, method) not in {("7", SP), ("7", DPCC), ("42", CODED)}:
                    self.complete(seed, method, {DPCC: 12, CODED: 18, L1: 17}.get(method, 16))
        summary = summarize(self.batch)
        self.assertTrue(summary["complete"])
        self.assertEqual((summary["completed_runs"], len(summary["paired_deltas"])), (28, 24))
        self.assertEqual(list(summary["aggregate"]), list(METHODS))
        self.assertEqual(list(summary["paired_aggregate"]), [L1, L16, SHARED, R3, DPCC, CODED])
        for method, delta in ((L1, -1.), (DPCC, -4.), (CODED, 2.)):
            stats = summary["paired_aggregate"][method]
            self.assertEqual(stats["seeds"], list(map(int, legacy.SEEDS)))
            self.assertEqual(stats["cmapss-full_rmse"], dict(mean=delta, sample_sd=0.))
        self.assertEqual(summary, read(self.batch / "summary.json"))
        report = (self.batch / "comparison.md").read_text()
        for label in ("# 017 组", "0 个 token", "BF16", "FP32", "28/28", "SP − LoRA1",
                      "编码 SP-TR4 − Shared-Private TR4", "DPCC-SP-TR4 − Shared-Private TR4"):
            self.assertIn(label, report)
        for name, count in (("per_seed.csv", 28), ("paired_deltas.csv", 24)):
            with (self.batch / name).open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        for directory in ("dpcc", "stack_sign"):
            self.assertFalse((self.batch / directory).exists())

    def test_excludes_invalid_config_device_and_dpcc_diagnostics(self):
        self.complete(7, SP)
        for method, file, changes in (
            (L1, "config.json", dict(prompt_length=24)),
            (L16, "config.json", dict(learning_rate=.05)),
            (SHARED, "device.json", dict(eval_precision="bf16")),
            (R3, "config.json", dict(train_precision="fp32")),
            (DPCC, "experiment_summary.json", dict(dpcc={})),
            (CODED, "config.json", dict(ffn_closure_code="none")),
        ):
            path = self.complete(7, method) / file
            write(path, dict(read(path), **changes))
        s = summarize(self.batch)
        self.assertEqual((s["completed_runs"], s["failed_runs"], s["paired_deltas"]), (1, 6, []))
        self.assertTrue(all(j["status"] == "invalid_result" for j in s["failed"]))

    def test_invalid_plan_or_checks_do_not_overwrite_report(self):
        initial = summarize(self.batch)
        plan = read(self.plan)
        for changes in (dict(prompt_length=24), dict(train_precision="fp32"), dict(methods=list(METHODS[:-1])),
                        dict(protocol_checks_sha256="bad")):
            write(self.plan, dict(plan, **changes))
            with self.assertRaises(ValueError):
                summarize(self.batch)
        checks = read(self.checks)
        for rows in (checks[:-1], checks[:-1] + checks[:1], checks):
            if rows is checks:
                rows[-1]["config"]["warmup_ratio"] = .2
            write(self.checks, rows)
            write(self.plan, dict(plan, protocol_checks_sha256=digest(self.checks)))
            with self.assertRaises(ValueError):
                summarize(self.batch)
        self.assertEqual(initial, read(self.batch / "summary.json"))
