"""Verify data_processed_v2 integration: cmapss-v2, cwru-v2 zero-overlap val split, and psm-old."""

import json
from pathlib import Path
import unittest

import numpy as np

from trcore.config import Config, ROOT
from trcore.data import build_manifest, load_data, validate_manifest

V2_ROOT = ROOT / "data/data_processed_v2"


class DataV2Tests(unittest.TestCase):
    @unittest.skipUnless((V2_ROOT / "verification.json").is_file(), "data_processed_v2 not present")
    def test_load_data_and_manifest_roundtrip_all_four_seeds(self):
        for seed in (7, 42, 3407, 2025):
            cfg = Config(
                data_root=str(V2_ROOT),
                tasks=("cwru-v2", "cmapss-v2", "psm-old"),
                seed=seed,
                split_seed=seed,
                validation_ratio=0.2,
            ).validate()
            sets, manifest, classes, width = load_data(cfg)
            self.assertEqual(width, 28)
            self.assertEqual(classes["cwru-v2"], ["0", "1", "2", "3"])
            self.assertEqual(classes["psm-old"], ["0", "1"])
            # Round-trip validation
            expected = build_manifest(cfg.data_root, cfg.tasks, cfg.validation_ratio, seed)
            validate_manifest(manifest, expected)

            # Check cmapss-v2 engine counts match FD001..FD004 stratified 80/20 holdout
            cm = manifest["tasks"]["cmapss-v2"]
            self.assertEqual(cm["subset_engine_counts"], {
                "FD001": {"train": 80, "validation": 20},
                "FD002": {"train": 208, "validation": 52},
                "FD003": {"train": 80, "validation": 20},
                "FD004": {"train": 199, "validation": 50},
            })
            self.assertEqual(set(cm["train_indices"]) & set(cm["validation_indices"]), set())
            self.assertEqual(cm["train_size"] + cm["validation_size"], 20688)
            self.assertEqual(cm["test_size"], 707)

            # Check cwru-v2 strict zero sample overlap between train and validation on Normal recordings
            cw = manifest["tasks"]["cwru-v2"]
            self.assertEqual(cw["train_loads_hp"], [0, 1, 2])
            self.assertEqual(cw["test_loads_hp"], [3])
            self.assertEqual(cw["train_val_sample_overlap"], 0)
            self.assertEqual(set(cw["train_indices"]) & set(cw["validation_indices"]), set())
            summary = json.loads((V2_ROOT / "cwru-v2/summary.json").read_text())
            window_samples = int(summary["window_samples"])
            tr_set = set(cw["train_indices"])
            va_set = set(cw["validation_indices"])
            for f in summary["files"]:
                if f["split"] != "train" or int(f["class_id"]) != 0:
                    continue
                lo, hi = f["output_range"]
                stride = int(f["stride"])
                tr_spans = [(k * stride, k * stride + window_samples)
                            for k, idx in enumerate(range(lo, hi)) if idx in tr_set]
                va_spans = [(k * stride, k * stride + window_samples)
                            for k, idx in enumerate(range(lo, hi)) if idx in va_set]
                self.assertGreater(len(tr_spans), 0)
                self.assertGreater(len(va_spans), 0)
                # Validation Normal windows must be pairwise non-overlapping
                for a, b in zip(va_spans, va_spans[1:]):
                    self.assertLessEqual(a[1], b[0])
                # Train and validation Normal windows must share zero raw samples
                for ts, te in tr_spans:
                    for vs, ve in va_spans:
                        self.assertTrue(te <= vs or ts >= ve)


if __name__ == "__main__":
    unittest.main()
