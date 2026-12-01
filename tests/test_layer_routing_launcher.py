"""Batch 005 protocol and reporting tests; never prepare a batch or launch jobs."""

import copy
from pathlib import Path
import tempfile
import unittest

import run_layer_routing_comparison as launcher
from trcore.config import Config, parse_config


class LayerRoutingLauncherTests(unittest.TestCase):
    def reference_config(self):
        return parse_config([*launcher.COMMON, "--method", "matrix_tr", "--sharing", "ffn_cross",
                             "--compute", "uv", "--seed", "7", "--split-seed", "7",
                             "--name", "ffn_cross_uv"])[0].to_dict()

    def test_orders_methods_and_old_reference_alignment(self):
        self.assertEqual(launcher.LANES, {
            7: (3, ("shared_private_uv", "core_bank_uv")), 42: (4, ("core_bank_uv", "shared_private_uv")),
            3407: (5, ("shared_private_uv", "core_bank_uv")), 2025: (6, ("core_bank_uv", "shared_private_uv"))})
        old = self.reference_config()
        for key in ("task_layer_cores", "layer_routing", "routing_bank_size", "routing_temperature"):
            del old[key]
        for method, flags in launcher.METHODS.items():
            config, _ = parse_config([*launcher.COMMON, *flags, "--seed", "7", "--split-seed", "7",
                                      "--name", method, "--gpu", "3", "--save-root", "/tmp/batch005_fixture",
                                      "--split-manifest", "/tmp/batch005_fixture/split.json"])
            launcher.validate_alignment(config, old)
            self.assertEqual(config.compute, "uv")
            self.assertEqual(config.routing_bank_size, 0)
            self.assertEqual(config.routing_temperature, 1.0)

    def test_every_non_location_non_routing_field_is_checked(self):
        reference = self.reference_config()
        for key, value in reference.items():
            if key in launcher.LOCATION_KEYS | {"layer_routing"}:
                continue
            changed = copy.deepcopy(reference)
            if isinstance(value, bool):
                changed[key] = not value
            elif isinstance(value, (int, float)):
                changed[key] = value + 1
            elif isinstance(value, (list, tuple)):
                changed[key] = list(reversed(value))
            else:
                changed[key] = "changed"
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                launcher.validate_alignment(Config(**changed), reference)

    def summary(self, value):
        return {"early_stopped": True, "best_checkpoint": {"epoch": 2, "step": 4},
                "epochs_completed": 3, "optimizer_steps": 6, "trainable_parameters": 450000,
                "peak_allocated_gib": 1.0, "training_seconds": 12 + value,
                "mean_training_seconds_per_epoch": 4, "mean_training_seconds_per_step": 2,
                "training_loop_including_eval_save_seconds": 20, "test_seconds": 2,
                "total_experiment_seconds": 24, "task_steps": {"cwru": 2, "cmapss": 2, "psm": 2},
                "test_metrics": {"cwru": {"f1": value, "acc": 90}, "psm": {"f1": value},
                                 "cmapss": {"rmse": 30 - value}}}

    def test_partial_and_complete_summaries_and_read_only_cross_batch_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            batch, reference = root / "batch", root / "reference"
            batch.mkdir()
            reference.mkdir()
            plan = {"reference_batch": str(reference), "seeds": {}}
            for index, (seed, (gpu, order)) in enumerate(launcher.LANES.items()):
                folder = batch / f"seed{seed}"
                folder.mkdir()
                prior = reference / f"seed{seed}"
                prior.mkdir()
                launcher.write(prior / "experiment_summary.json", self.summary(index))
                plan["seeds"][str(seed)] = {"reference_run": str(prior)}
                launcher.write(folder / "queue_status.json", {"gpu": gpu, "completed": []})
            before = {p: p.read_bytes() for p in reference.rglob("*") if p.is_file()}
            launcher.summarize(plan, batch)
            empty = launcher.read(batch / "summary.json")
            self.assertFalse(empty["complete"])
            self.assertEqual(empty["aggregate"], {})
            for index, (seed, (gpu, order)) in enumerate(launcher.LANES.items()):
                folder = batch / f"seed{seed}"
                completed = []
                for method in order:
                    run = folder / method
                    run.mkdir()
                    launcher.write(run / "experiment_summary.json", self.summary(
                        index + (2 if method == launcher.CORE_BANK else 1)))
                    # Missing profiles are valid in partial/CPU reports; CSV uses a union of fields.
                    if index == 0:
                        launcher.write(run / "compute_profile.json", {"tasks": {
                            task: {"supported_forward_backward_flops": 1e9}
                            for task in ("cwru", "cmapss", "psm")}})
                    completed.append({"method": method, "run_dir": str(run),
                                      "external_gpu_samples": 0, "gpu_query_errors": 0})
                launcher.write(folder / "queue_status.json", {"gpu": gpu, "completed": completed})
                launcher.summarize(plan, batch)
                summary = launcher.read(batch / "summary.json")
                self.assertEqual(summary["complete"], index == 3)
            self.assertEqual(summary["aggregate"][launcher.SHARED_PRIVATE]["n_seeds"], 4)
            self.assertEqual(summary["aggregate"][launcher.SHARED_PRIVATE]["cwru_f1"]["mean"], 2.5)
            self.assertAlmostEqual(summary["aggregate"][launcher.SHARED_PRIVATE]["cwru_f1"]["sample_sd"], (5 / 3)**0.5)
            paired = summary[launcher.PAIR_KEY]
            self.assertEqual(len(paired["per_seed"]), 4)
            self.assertEqual(paired["aggregate"]["cwru_f1"], {"mean": 1, "sample_sd": 0})
            cross = summary["reference_001_ffn_cross_uv"]
            self.assertIn("Cross-batch reference", cross["scope"])
            self.assertEqual(cross["missing_seeds"], [])
            for method, delta in ((launcher.SHARED_PRIVATE, 1), (launcher.CORE_BANK, 2)):
                self.assertEqual(cross["deltas"][f"{method}_minus_reference"]["aggregate"]["cwru_f1"]["mean"], delta)
            self.assertTrue((batch / "per_seed.csv").is_file())
            self.assertTrue((batch / f"{launcher.PAIR_KEY}.csv").is_file())
            self.assertEqual(before, {p: p.read_bytes() for p in reference.rglob("*") if p.is_file()})


if __name__ == "__main__":
    unittest.main()
