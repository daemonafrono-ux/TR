"""PSM-v2 routing, chronological membership and positive-class metrics on CPU."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from trcore.config import parse_config
from trcore.data import PROMPTS, build_manifest, load_data, validate_manifest
from trcore.metrics import task_metrics


class PsmV2CoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "psm-v2"
        self.folder.mkdir()
        self.metadata = dict(dataset="PSM V2", window_size=100, stride=10,
                             split_offsets=[0, 52704, 70272, 87841],
                             train_windows=5261, validation_windows=1747, test_windows=1747)
        (self.folder / "summary.json").write_text(json.dumps(self.metadata))
        for split, n in (("train", 7008), ("test", 1747)):
            np.lib.format.open_memmap(self.folder / f"x_{split}.npy", mode="w+",
                                      dtype=np.float32, shape=(n, 100, 28))
            np.save(self.folder / f"y_{split}.npy", np.arange(n) % 2)

    def test_fixed_time_split_and_prompt(self):
        self.assertEqual(PROMPTS["psm-v2"], PROMPTS["psm-old"])
        for seed in (7, 42, 3407, 2025):
            cfg, _ = parse_config(["--device", "cpu", "--data-root", str(self.root), "--tasks", "psm-v2",
                                   "--output-mode", "numeric_expectation", "--seed", str(seed)])
            sets, manifest, classes, width = load_data(cfg)
            self.assertEqual(width, 28)
            self.assertEqual(classes["psm-v2"], ["0", "1"])
            self.assertIn("final 20% of the labeled stream", manifest["test_policy"])
            self.assertEqual(manifest["tasks"]["psm-v2"]["strategy"], "fixed_chronological_60_20_20")
            for split, start, end in (("train", 0, 5261), ("validation", 5261, 7008), ("test", 0, 1747)):
                dataset = sets[split]["psm-v2"]
                np.testing.assert_array_equal(dataset.indices, np.arange(start, end))
                self.assertEqual(dataset[0]["series"].shape, (100, 28))
                self.assertEqual(dataset.x.filename, self.folder / ("x_test.npy" if split == "test" else "x_train.npy"))

    def test_manifest_rejects_random_resplit_and_metadata_drift(self):
        expected = build_manifest(self.root, ("psm-v2",), 0.2, 7)
        validate_manifest(json.loads(json.dumps(expected)), expected)
        with self.assertRaisesRegex(ValueError, "test_policy"):
            validate_manifest(dict(expected, test_policy="Original test membership"), expected)
        for key, replacement in (("strategy", "stratified_class_sample_holdout"),
                                 ("train_indices", list(range(1, 5262))), ("stride", 20),
                                 ("summary_sha256", "invalid")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = copy.deepcopy(expected)
                changed["tasks"]["psm-v2"][key] = replacement
                validate_manifest(changed, expected)
        self.metadata["stride"] = 20
        (self.folder / "summary.json").write_text(json.dumps(self.metadata))
        with self.assertRaisesRegex(ValueError, "psm-v2"):
            build_manifest(self.root, ("psm-v2",), 0.2, 7)

    def test_same_positive_class_metrics(self):
        args = ([0, 0, 0, 1, 1], ["0", "0", "0", "1", "invalid"], ["0", "1"])
        metrics = task_metrics("psm-v2", *args)
        self.assertEqual(metrics, task_metrics("psm-old", *args))
        self.assertAlmostEqual(metrics["f1"], 2 / 3)
        self.assertAlmostEqual(metrics["invalid_rate"], 0.2)
