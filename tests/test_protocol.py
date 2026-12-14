import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from trcore.config import Config, parse_config
from trcore.data import TaskBatchSampler, build_manifest, validate_manifest
from trcore.engine import TopCheckpoints
from trcore.metrics import EarlyStop, compute_rul_references, selection_score, task_metrics


class SamplingTests(unittest.TestCase):
    def test_exhaustive_visits_every_sample_once(self):
        sampler = TaskBatchSampler([7, 11, 3], 4, 7, "exhaustive")
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        self.assertEqual(sorted(x for batch in batches for x in batch), list(range(21)))
        for batch in batches:
            self.assertEqual(len({0 if x < 7 else 1 if x < 18 else 2 for x in batch}), 1)

    def test_weighted_length_and_reproducibility(self):
        for policy in ("softmax_size", "proportional", "uniform"):
            sampler = TaskBatchSampler([7, 11, 3], 4, 7, policy)
            first = list(sampler)
            np.random.seed(18)
            np.random.rand(100)
            self.assertEqual(first, list(sampler))
            self.assertEqual(len(first), len(sampler))
            self.assertTrue(all(len(batch) == 4 for batch in first))
            sampler.set_epoch(1)
            self.assertNotEqual(first, list(sampler))
            for batch in first:
                self.assertEqual(len({0 if x < 7 else 1 if x < 18 else 2 for x in batch}), 1)

    def test_tail_and_small_dataset_are_not_dropped(self):
        batches = list(TaskBatchSampler([5], 4, 0, "uniform"))
        self.assertEqual(set(batches[0] + batches[1]), set(range(5)))
        self.assertEqual(len(list(TaskBatchSampler([1], 8, 0, "uniform"))[0]), 8)


class ProtocolTests(unittest.TestCase):
    def test_fixed_labels_and_invalid_outputs(self):
        result = task_metrics("cwru", [0, 1, 2, 3], ["0", "1", "2", "7"], ["0", "1", "2", "3"])
        self.assertEqual(result["f1"], 0.75)
        self.assertEqual(result["acc"], 75)
        self.assertEqual(result["invalid_rate"], 0.25)
        binary = task_metrics("psm", [0, 1], ["garbage", "1"], ["0", "1"])
        self.assertEqual(binary["acc"], 50)
        self.assertEqual(binary["invalid_rate"], 0.5)

    def test_bad_text_numbers_explicitly_counted(self):
        values = task_metrics("cmapss", [10, 20, 30], ["nan", "bad", "30"])
        self.assertEqual(values["invalid_rate"], 2 / 3)
        self.assertAlmostEqual(values["rmse"], (500 / 3) ** 0.5)

    def test_selection_and_early_stop(self):
        # Default equal_relative mode with explicit R0=20.0: (0.1 + 0.2 + 25/20) / 3 = 1.55 / 3
        score, errors = selection_score({"cwru": {"f1": 0.9}, "psm": {"f1": 0.8}, "cmapss": {"rmse": 25}},
                                        rul_references={"cmapss": 20.0})
        self.assertAlmostEqual(score, (0.1 + 0.2 + 1.25) / 3.0)
        self.assertAlmostEqual(errors["cmapss"], 1.25)
        # Legacy worst_plus_mean mode remains exact when requested
        legacy, _ = selection_score({"cwru": {"f1": 0.9}, "psm": {"f1": 0.8}, "cmapss": {"rmse": 25}},
                                    mode="worst_plus_mean")
        self.assertAlmostEqual(legacy, 0.2 + 0.1 * (0.5 / 3))
        # compute_rul_references uses training indices only (auto std) or explicit fixed R0
        class ToyTrain:
            y = np.array([10.0, 20.0, 30.0, 999.0])
            indices = np.array([0, 1, 2])
        refs_auto = compute_rul_references({"cwru": ToyTrain(), "cmapss": ToyTrain()}, 0.0)
        self.assertEqual(set(refs_auto), {"cmapss"})
        self.assertAlmostEqual(refs_auto["cmapss"], float(np.std([10.0, 20.0, 30.0])))
        refs_fixed = compute_rul_references({"cmapss": ToyTrain()}, 20.0)
        self.assertEqual(refs_fixed, {"cmapss": 20.0})
        stopper = EarlyStop(2, 3, 0.01)
        self.assertFalse(stopper.update(1, 1))
        self.assertFalse(stopper.update(1, 2))
        self.assertFalse(stopper.update(1, 3))
        self.assertTrue(stopper.update(1, 4))
        disabled = EarlyStop(1, 0, 0.01, False)
        self.assertFalse(disabled.update(1, 1))
        self.assertFalse(disabled.update(1, 2))

    def test_only_top_three_saved(self):
        class Model:
            def trainable_state(self):
                return {"x": torch.zeros(1)}

        with tempfile.TemporaryDirectory() as folder:
            checkpoints = TopCheckpoints(Path(folder) / "ckpt", 3)
            for step, score in enumerate([4, 2, 5, 3, 1, 6], 1):
                checkpoints.add(Model(), step, step, score, {})
            self.assertEqual([r["score"] for r in checkpoints.records], [1, 2, 3])
            self.assertEqual(len(list(checkpoints.directory.glob("*.pt"))), 3)
            state = torch.load(checkpoints.directory / checkpoints.records[0]["file"], weights_only=True)
            self.assertEqual(state["step"], 5)

    def test_cli_validation(self):
        cfg, dry = parse_config(["--method", "matrix_tr", "--compute", "icr_uv", "--no-early-stopping", "--dry-run"])
        self.assertFalse(cfg.early_stopping)
        self.assertTrue(dry)
        with self.assertRaises(ValueError):
            Config(compute="icr_uv", cross_kv_dropout="independent").validate()
        with self.assertRaises(ValueError):
            Config(gpu="0,1").validate()
        with self.assertRaises(ValueError):
            Config(selection_mode="unknown").validate()
        with self.assertRaises(ValueError):
            Config(selection_rul_reference=-1.0).validate()

    def test_fixed_lora_ranks_keep_default_scaling(self):
        for method, rank in (("lora1", 1), ("lora16", 16)):
            cfg, _ = parse_config(["--method", method])
            self.assertEqual((cfg.lora_rank, cfg.lora_alpha), (rank, 2 * rank))
            with self.assertRaisesRegex(ValueError, "fixed rank"):
                Config(method=method, lora_rank=2).validate()
        self.assertEqual(parse_config(["--method", "lora1", "--lora-alpha", "3"])[0].lora_alpha, 3)

    def test_split_hashes_and_membership(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "cwru"
            folder.mkdir()
            np.save(folder / "x_train.npy", np.zeros((40, 3, 2), dtype=np.float32))
            np.save(folder / "y_train.npy", np.tile(np.arange(4), 10))
            np.save(folder / "x_test.npy", np.zeros((8, 3, 2), dtype=np.float32))
            np.save(folder / "y_test.npy", np.tile(np.arange(4), 2))
            manifest = build_manifest(root, ["cwru"], 0.2, 7)
            entry = manifest["tasks"]["cwru"]
            self.assertFalse(set(entry["train_indices"]) & set(entry["validation_indices"]))
            self.assertEqual(entry["train_size"], 32)
            self.assertEqual(entry["test_size"], 8)
            validate_manifest(manifest, build_manifest(root, ["cwru"], 0.2, 7))
            entry["train_indices"][0] = entry["validation_indices"][0]
            with self.assertRaises(ValueError):
                validate_manifest(manifest, build_manifest(root, ["cwru"], 0.2, 7))


if __name__ == "__main__":
    unittest.main()
