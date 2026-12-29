"""Report tests for pure rank-three TR, using synthetic results in temporary folders."""

import csv
import unittest
from unittest.mock import patch

import test_batch015_report as legacy
import test_batch016_report as original
from batch015_report import R3, SHARED_R3, SP
from batch016_report import METHODS, R1_METHODS, summarize, summarize_tr3
from run_data_v2_comparison import read, write
from trcore.data import digest


class PureTR3ReportTests(unittest.TestCase):
    def setUp(self):
        fixture = self.fixture = original.Batch016ReportTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        batch = self.batch = fixture.batch
        for seed in legacy.SEEDS:
            for method in METHODS:
                fixture.complete(seed, method, 14 if method == R3 else 16)
        fixture.prepare_dpcc()
        fixture.prepare_coded()
        r1 = fixture.prepare_r1()
        for seed in legacy.SEEDS:
            fixture.finish_dpcc(seed)
            fixture.finish_coded(seed)
            fixture.finish_r1(seed)
        self.previous = summarize(batch)
        extra = self.extra = batch / "tr3"
        extra.mkdir()
        methods = [*R1_METHODS, SHARED_R3]
        plan = dict(read(r1 / "group_config.json"), methods=methods, expected_runs=36)
        orig = read(batch / "protocol_checks.json")
        checks = []
        for seed, lane in plan["seeds"].items():
            lane["order"] = methods
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(gpu=3, active_jobs={}, completed=[], failed=[]))
            cfg = read(batch / f"seed{seed}" / R3 / "config.json")
            orig.append(dict(seed=int(seed), name=R3, config=cfg))
            checks.append(dict(seed=int(seed), name=SHARED_R3,
                               config=dict(cfg, name=SHARED_R3, layer_routing="none")))
        write(batch / "protocol_checks.json", orig)
        write(extra / "protocol_checks.json", checks)
        plan["tr3"] = dict(protocol_checks_sha256=digest(extra / "protocol_checks.json"))
        write(extra / "group_config.json", plan)

    def finish(self, seed):
        with patch.dict(legacy.PARAMS, {SHARED_R3: 259008}):
            run = self.fixture.fixture.complete(seed, SHARED_R3, rmse=18, queue=self.extra)
        cfg = next(r["config"] for r in read(self.extra / "protocol_checks.json") if r["seed"] == int(seed))
        write(run / "config.json", cfg)
        write(run / "device.json", read(self.batch / f"seed{seed}" / SP / "device.json"))
        return run

    def test_same_rank_deltas_and_previous_snapshot(self):
        pending = summarize(self.batch)
        self.assertEqual((pending["completed_runs"], pending["expected_runs"]), (32, 36))
        self.assertEqual(pending["paired_aggregate"], self.previous["paired_aggregate"])
        self.finish(7)
        partial = summarize_tr3(self.batch)
        self.assertEqual(partial["paired_aggregate"][SHARED_R3]["seeds"], [7])
        for seed in legacy.SEEDS[1:]:
            self.finish(seed)
        result = summarize(self.batch)
        self.assertTrue(result["complete"])
        self.assertEqual(result, read(self.extra / "summary.json"))
        self.assertEqual(self.previous, read(self.batch / "sp_tr1/summary.json"))
        self.assertEqual(result["paired_aggregate"][R3]["cmapss-full_rmse"]["mean"], 2.)
        self.assertEqual(result["paired_aggregate"][SHARED_R3]["cmapss-full_rmse"]["mean"], -4.)
        self.assertEqual(result["aggregate"][SHARED_R3]["trainable_parameters"]["mean"], 259008)
        with (self.extra / "paired_deltas.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 32)
        self.assertEqual([(r["method"], r["baseline"], float(r["cmapss-full_rmse"]))
                          for r in rows if SHARED_R3 in (r["method"], r["baseline"])],
                         [(R3, SHARED_R3, -4.)] * 4)
        md = (self.extra / "comparison.md").read_text()
        self.assertIn("Shared-Private TR3 − 纯共享 TR3", md)
        self.assertNotIn("纯共享 TR3 − Shared-Private TR4", md)

    def test_invalid_rank_routing_parameters_or_base_config_excluded(self):
        for seed, file, change in (
            (7, "config.json", dict(layer_routing="shared_private")),
            (42, "config.json", dict(tr_rank=4)),
            (3407, "experiment_summary.json", dict(trainable_parameters=264768)),
        ):
            path = self.finish(seed) / file
            write(path, dict(read(path), **change))
        self.finish(2025)
        path = self.batch / "seed2025" / R3 / "config.json"
        write(path, dict(read(path), batch_size=16))
        result = summarize(self.batch)
        self.assertEqual(result["failed_runs"], 4)
        self.assertNotIn(SHARED_R3, result["paired_aggregate"])
        write(self.extra / "protocol_checks.json", [])
        with self.assertRaisesRegex(ValueError, "protocol checks"):
            summarize(self.batch)
