"""The prepared PSM event groups must survive loading and checkpoint replay."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from trcore.config import parse_config
from trcore.data import NPY_FILES, PROMPTS, build_manifest, digest, load_data, validate_manifest
from trcore.metrics import task_metrics


TASK = "psm-grouped"


class PsmGroupedCoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / TASK
        self.folder.mkdir()
        for source, labels in (("train", [0, 1, 1, 0, 0, 0, 1]), ("test", [1, 0])):
            np.save(self.folder / f"x_{source}.npy", np.zeros((len(labels), 100, 28), np.float32))
            np.save(self.folder / f"y_{source}.npy", np.asarray(labels, np.float32))
        self.summary = {
            "dataset": "PSM GROUPED", "window_size": 100, "stride": 20, "window_label_rule": "last timestep",
            "train_windows": 4, "validation_windows": 3, "test_windows": 2,
            "splits": {"train": {"windows": 4, "positive": 2, "spans": [[0, 160]]},
                       "validation": {"windows": 3, "positive": 1, "spans": [[260, 400]]},
                       "test": {"windows": 2, "positive": 1, "spans": [[500, 620]]}},
            "audit": {"shared_timestamps": 0, "shared_events": 0, "scaler_fit": "train_windows_only",
                      "guard_minutes": 100},
            "scaler": {"fit": "train_windows_only"},
            "array_sha256": {name: digest(self.folder / name) for name in NPY_FILES},
        }
        self.write_summary(self.summary)

    def write_summary(self, summary):
        (self.folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def test_cli_indices_and_metrics(self):
        self.assertEqual(PROMPTS[TASK], PROMPTS["psm-old"])
        for seed in (7, 42, 3407, 2025):
            config, _ = parse_config(["--device", "cpu", "--data-root", str(self.root), "--tasks", TASK,
                                      "--output-mode", "numeric_expectation", "--seed", str(seed)])
            sets, manifest, classes, width = load_data(config)
            self.assertEqual(width, 28)
            self.assertEqual(classes[TASK], ["0", "1"])
            self.assertIn("each source stream", manifest["test_policy"])
            self.assertEqual(manifest["tasks"][TASK]["strategy"], "fixed_event_group_holdout")
            for split, indices in (("train", [0, 1, 2, 3]), ("validation", [4, 5, 6]), ("test", [0, 1])):
                dataset = sets[split][TASK]
                np.testing.assert_array_equal(dataset.indices, indices)
                self.assertEqual(dataset.x.filename.name, "x_test.npy" if split == "test" else "x_train.npy")
        args = ([0, 0, 1, 1], ["0", "0", "1", "0"], ["0", "1"])
        self.assertAlmostEqual(task_metrics(TASK, *args)["f1"], 2 / 3)
        with self.assertRaisesRegex(ValueError, TASK):
            parse_config(["--tasks", TASK, "psm-old"])

    def test_reject_stale_or_unsafe_summary(self):
        for keys, replacement in [
            (("dataset",), "PSM V2"), (("stride",), 10), (("train_windows",), 5),
            (("audit", "shared_timestamps"), 1), (("audit", "shared_events"), 1),
            (("audit", "scaler_fit"), "all_windows"), (("scaler", "fit"), "all_windows"),
            (("splits", "validation", "spans"), [[140, 280]]),
            (("splits", "test", "spans"), [[480, 600]]),
            (("splits", "train", "spans"), [[0, 140]]),
            (("splits", "validation", "positive"), 2), (("splits", "test", "windows"), 1),
        ]:
            summary = copy.deepcopy(self.summary)
            d = summary
            for key in keys[:-1]:
                d = d[key]
            d[keys[-1]] = replacement
            self.write_summary(summary)
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, TASK):
                build_manifest(self.root, (TASK,), 0.2, 42)
        self.write_summary(self.summary)
        np.save(self.folder / "x_train.npy", np.ones((7, 100, 28), np.float32))
        with self.assertRaisesRegex(ValueError, "hash"):
            build_manifest(self.root, (TASK,), 0.2, 42)

    def test_reject_random_resplit_or_manifest_drift(self):
        expected = build_manifest(self.root, (TASK,), 0.2, 42)
        validate_manifest(json.loads(json.dumps(expected)), expected)
        for key, replacement in (("strategy", "stratified_class_sample_holdout"),
                                 ("train_indices", [0, 2, 3, 4]), ("stride", 10),
                                 ("audit", {}), ("summary_sha256", "stale")):
            changed = copy.deepcopy(expected)
            changed["tasks"][TASK][key] = replacement
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, TASK):
                validate_manifest(changed, expected)
        with self.assertRaisesRegex(ValueError, "test_policy"):
            validate_manifest(dict(expected, test_policy="Original test membership"), expected)
