"""Audit the prepared bundle and subset-aware holdout without GPU training."""

import copy
import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.model_selection import train_test_split

from trcore.config import Config, ROOT
from trcore.data import (CMAPSS_SUBSETS, NPY_FILES, PROMPTS, RUL_SCALES,
                         build_manifest, digest, engine_split, load_data, validate_manifest)
from trcore.metrics import task_metrics


BUNDLE = ROOT / "data/full-cmapss"
TASKS = ("cwru-12k-4", "cmapss-full", "psm-old")


class FullDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = build_manifest(BUNDLE, TASKS, 0.2, 7)

    def test_bundle_location_shapes_types_ranges_and_finite_values(self):
        self.assertTrue(BUNDLE.is_symlink())
        self.assertEqual(BUNDLE.resolve(), Path("/mnt/sda/ps/xqf/projects/TR/data/full-cmapss"))
        expected = {"cmapss-full": (139798, 707, 30), "psm-old": (8806, 2202, 100)}
        for task in TASKS:
            folder = BUNDLE / task
            self.assertTrue((folder / "summary.json").is_file())
            for split, offset in (("train", 0), ("test", 1)):
                with self.subTest(task=task, split=split):
                    x = np.load(folder / f"x_{split}.npy", mmap_mode="r")
                    y = np.load(folder / f"y_{split}.npy", mmap_mode="r")
                    self.assertEqual(x.ndim, 3)
                    self.assertEqual(x.shape[-1], 28)
                    self.assertEqual(y.shape, (len(x),))
                    if task in expected:
                        self.assertEqual(x.shape, (expected[task][offset], expected[task][2], 28))
                    if task != "psm-old":
                        self.assertEqual(x.dtype, np.float32)
                        self.assertEqual(y.dtype, np.float32 if task == "cmapss-full" else np.int64)
                    for start in range(0, len(x), 2048):
                        self.assertTrue(np.isfinite(x[start:start + 2048]).all())
                    self.assertTrue(np.isfinite(y).all())
                    if task == "cmapss-full":
                        self.assertGreaterEqual(y.min(), 0)
                        self.assertLessEqual(y.max(), 125)
                        self.assertTrue((x[:, :, 24:] == 0).all())
                    else:
                        self.assertEqual(set(np.unique(y)), {0, 1, 2, 3} if task == "cwru-12k-4" else {0, 1})

    def test_psm_copy_and_all_raw_hashes(self):
        for name in NPY_FILES:
            self.assertEqual(digest(BUNDLE / "psm-old" / name), digest(ROOT / "data/old/psm_old" / name))
        summary = json.loads((BUNDLE / "cmapss-full/summary.json").read_text())
        self.assertEqual((summary["train_engines"], summary["test_engines"]), (709, 707))
        self.assertEqual(summary["subsets"], list(CMAPSS_SUBSETS))
        self.assertEqual(len(summary["raw_sha256"]), 12)
        for name, value in summary["raw_sha256"].items():
            self.assertEqual(digest(Path(summary["raw_dir"]) / name), value)

    def test_cwru_chronology_mapping_and_training_scaler(self):
        from scipy.io import loadmat
        from scipy.signal import decimate

        folder = BUNDLE / "cwru-12k-4"
        summary = json.loads((folder / "summary.json").read_text())
        self.assertEqual(len(summary["files"]), 64)
        self.assertEqual(len(summary["file_mapping"]), 64)
        xtrain = np.load(folder / "x_train.npy", mmap_mode="r")
        xtest = np.load(folder / "x_test.npy", mmap_mode="r")
        ytrain = np.load(folder / "y_train.npy")
        ytest = np.load(folder / "y_test.npy")
        mean = np.asarray(summary["scaler"]["mean"])
        std = np.asarray(summary["scaler"]["std"])
        raw_windows = []
        counts = {"train": 0, "test": 0}
        for row in summary["files"]:
            self.assertEqual(summary["file_mapping"][row["file"]]["class_id"], row["class_id"])
            self.assertGreaterEqual(row["test_segment"][0] - row["train_segment"][1], 840)
            self.assertEqual(row["test_segment"][0], int(0.8 * row["aligned_samples"]))
            source = ROOT / "data/raw/cwru_raw" / row["file"]
            self.assertEqual(row["sha256"], digest(source))
            signal = loadmat(source)[row["de_channel"]].reshape(-1)
            if row["file"].startswith("normal_baseline/"):
                self.assertEqual(row["class_id"], 0)
                self.assertEqual(row["decimation_factor"], 4)
                signal = decimate(signal, 4, zero_phase=True)
            else:
                self.assertEqual(row["decimation_factor"], 1)
            self.assertEqual(len(signal), row["aligned_samples"])
            for split, data, labels in (("train", xtrain, ytrain), ("test", xtest, ytest)):
                lo, hi = row[f"{split}_segment"]
                start, end = row[f"{split}_output_range"]
                self.assertEqual(start, counts[split])
                self.assertEqual(end - start, (hi - lo) // 840)
                self.assertEqual(end - start, row[f"{split}_windows"])
                self.assertGreater(end - start, 0)
                self.assertTrue((labels[start:end] == row["class_id"]).all())
                windows = signal[lo:lo + (end - start) * 840].reshape(-1, 30, 28).astype(np.float32)
                np.testing.assert_allclose(data[start:end], (windows - mean) / std, rtol=2e-5, atol=2e-5)
                if split == "train":
                    raw_windows.append(windows)
                counts[split] = end
        self.assertEqual(counts, {"train": len(xtrain), "test": len(xtest)})
        fit = np.concatenate(raw_windows)
        # Use float64 here to independently check the stored training-only moments.
        np.testing.assert_allclose(mean, fit.mean(axis=(0, 1), dtype=np.float64), rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(std, fit.std(axis=(0, 1), dtype=np.float64), rtol=2e-5, atol=2e-6)
        for split, labels in (("train", ytrain), ("test", ytest)):
            actual = {str(int(k)): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
            self.assertEqual(summary["class_counts"][split], actual)
            self.assertGreater(min(actual.values()), 10)

    def test_full_engine_holdout_and_independent_training_cycle_refit(self):
        entry = self.manifest["tasks"]["cmapss-full"]
        train = set(map(tuple, entry["train_engine_ids"]))
        val = set(map(tuple, entry["validation_engine_ids"]))
        self.assertEqual((len(train), len(val)), (567, 142))
        self.assertFalse(train & val)
        self.assertEqual(len(train | val), 709)
        self.assertEqual(entry["subset_engine_counts"], {
            "FD001": {"train": 80, "validation": 20}, "FD002": {"train": 208, "validation": 52},
            "FD003": {"train": 80, "validation": 20}, "FD004": {"train": 199, "validation": 50}})
        fit, all_raw, groups = [], [], []
        for subset in CMAPSS_SUBSETS:
            raw = np.loadtxt(ROOT / f"data/raw/cmapss_raw/train_{subset}.txt", dtype=np.float32)
            features = np.pad(raw[:, 2:], ((0, 0), (0, 4)))
            fit.append(features[np.isin(raw[:, 0], [k[1] for k in train if k[0] == subset])])
            all_raw.append(features)
            for engine_id in np.unique(raw[:, 0]).astype(int):
                groups.extend([(subset, engine_id)] * (np.count_nonzero(raw[:, 0] == engine_id) - 29))
        fit = np.concatenate(fit)
        mean, std = fit.mean(axis=0), fit.std(axis=0)
        std[std < 1e-8] = 1
        normalization = entry["normalization"]
        np.testing.assert_array_equal(normalization["mean"], mean)
        np.testing.assert_array_equal(normalization["std"], std)
        self.assertFalse(np.array_equal(mean, np.concatenate(all_raw).mean(axis=0)))
        saved = json.loads((BUNDLE / "cmapss-full/summary.json").read_text())["scaler"]
        np.testing.assert_array_equal(normalization["scale"], np.asarray(saved["std"], np.float32) / std)
        np.testing.assert_array_equal(normalization["shift"], (np.asarray(saved["mean"], np.float32) - mean) / std)
        self.assertEqual({groups[i] for i in entry["train_indices"]}, train)
        self.assertEqual({groups[i] for i in entry["validation_indices"]}, val)
        self.assertEqual(sorted(entry["train_indices"] + entry["validation_indices"]), list(range(139798)))
        self.assertEqual(set(entry["raw_sha256"]), {f"train_{s}.txt" for s in CMAPSS_SUBSETS})

    def test_manifest_metadata_tampering_rejected(self):
        validate_manifest(self.manifest, self.manifest)
        for key in self.manifest["tasks"]["cmapss-full"]:
            changed = copy.deepcopy(self.manifest)
            del changed["tasks"]["cmapss-full"][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_manifest(changed, self.manifest)
        for key in ("version", "data_root", "test_policy", "limitations"):
            changed = copy.deepcopy(self.manifest)
            del changed[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_manifest(changed, self.manifest)

    def test_alias_prompts_metrics_and_load_data(self):
        for new, old in zip(TASKS, ("cwru", "cmapss", "psm")):
            self.assertEqual(PROMPTS[new], PROMPTS[old])
        self.assertEqual(RUL_SCALES["cmapss-full"], 125)
        result = task_metrics("psm-old", [0, 0, 1, 1], ["0", "1", "1", "1"], ["0", "1"])
        self.assertEqual(result["f1"], 0.8)
        sets, _, classes, width = load_data(Config(tasks=TASKS, data_root=str(BUNDLE)).validate())
        self.assertEqual(classes, {"cwru-12k-4": ["0", "1", "2", "3"], "psm-old": ["0", "1"]})
        self.assertEqual(width, 28)
        item = sets["validation"]["cmapss-full"][0]
        self.assertEqual(item["series"].dtype, np.float32)
        self.assertTrue(np.isfinite(item["series"]).all())
        entry = self.manifest["tasks"]["cmapss-full"]
        offset = 0
        matched = False
        for subset in CMAPSS_SUBSETS:
            raw = np.loadtxt(ROOT / f"data/raw/cmapss_raw/train_{subset}.txt", dtype=np.float32)
            for engine_id in np.unique(raw[:, 0]).astype(int):
                trajectory = raw[raw[:, 0] == engine_id]
                count = len(trajectory) - 29
                if offset <= item["index"] < offset + count:
                    start = item["index"] - offset
                    features = np.pad(trajectory[start:start + 30, 2:], ((0, 0), (0, 4)))
                    norm = entry["normalization"]
                    expected = (features - np.asarray(norm["mean"], np.float32)) / np.asarray(norm["std"], np.float32)
                    np.testing.assert_allclose(item["series"], expected, atol=2e-5, rtol=2e-5)
                    matched = True
                offset += count
        self.assertTrue(matched)

    def test_fd001_historical_membership_and_scaler_unchanged(self):
        folder = ROOT / "data/old/cmapss_old"
        labels = np.load(folder / "y_train.npy")
        train, val, extra = engine_split(folder, labels, 0.2, 7)
        raw = np.loadtxt(ROOT / "data/raw/cmapss_raw/train_FD001.txt", dtype=np.float32)
        engines = np.unique(raw[:, 0]).astype(int)
        tr_ids, va_ids = train_test_split(engines, test_size=0.2, random_state=7)
        self.assertEqual(extra["train_engine_ids"], sorted(tr_ids.tolist()))
        self.assertEqual(extra["validation_engine_ids"], sorted(va_ids.tolist()))
        fit = np.pad(raw[:, 2:], ((0, 0), (0, 4)))[np.isin(raw[:, 0], tr_ids)]
        mean, std = fit.mean(axis=0), fit.std(axis=0)
        std[std < 1e-8] = 1
        np.testing.assert_array_equal(extra["normalization"]["mean"], mean)
        np.testing.assert_array_equal(extra["normalization"]["std"], std)
        groups = np.concatenate([np.repeat(engine, np.count_nonzero(raw[:, 0] == engine) - 29) for engine in engines])
        self.assertEqual(train, np.flatnonzero(np.isin(groups, tr_ids)).tolist())
        self.assertEqual(val, np.flatnonzero(np.isin(groups, va_ids)).tolist())


if __name__ == "__main__":
    unittest.main()
