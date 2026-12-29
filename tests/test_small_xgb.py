"""Joint XGBoost masks, sampler equivalence and best-round replay on CPU."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from trcore.config import Config, SMALL_TASKS
from trcore.data import TaskBatchSampler

HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None
if HAS_XGBOOST:
    from trcore import small_xgb as tree


@unittest.skipUnless(HAS_XGBOOST, "Batch 016 trees require xgboost-cpu")
class TreeTests(unittest.TestCase):
    def test_one_hot_and_shared_output_mask(self):
        x = torch.randn(2, 30, 28)
        features = [tree.tree_features(dict(series=x, task=t)) for t in SMALL_TASKS]
        for task, feats in enumerate(features):
            self.assertEqual(feats.shape, (2, 171))
            np.testing.assert_array_equal(feats[:, :168], features[0][:, :168])
            np.testing.assert_array_equal(feats[:, 168:], np.eye(3)[[task, task]])

        labels = {task: np.array([i]) for i, task in enumerate(SMALL_TASKS)}
        counts = np.array([2, 1, 3], dtype=np.float32)
        margins = np.zeros((3, 26), dtype=np.float32)
        # Invalid logits must have no impact on the softmax either.
        margins[0, 10:] = 500
        margins[2, 21:] = 500
        grad, hess = tree.masked_derivatives(margins, labels, counts)
        for i, width in enumerate((10, 26, 21)):
            expected = np.full(width, 1 / width)
            expected[i] -= 1
            np.testing.assert_allclose(grad[i, :width], expected * counts[i], rtol=1e-6)
            np.testing.assert_allclose(hess[i, :width], 2 * counts[i] * (1 - 1/width) / width,
                                       rtol=1e-6)
            self.assertTrue(np.all(grad[i, width:] == 0))
            self.assertTrue(np.all(hess[i, width:] == 0))
        counts[1] = 0
        grad, hess = tree.masked_derivatives(margins, labels, counts)
        self.assertTrue(np.all(grad[1] == 0))
        self.assertTrue(np.all(hess[1] == 0))

    def test_rul_bins_and_row_multiplicity(self):
        bins = tree.class_labels("cmapss-full", torch.tensor([0, 2.5, 3, 123, 125]))
        self.assertEqual(bins.tolist(), [0, 0, 1, 25, 25])
        sampler = TaskBatchSampler([5, 21, 9], 8, 42)
        sampler.set_epoch(3)
        expected = np.zeros(35)
        for batch in sampler:
            np.add.at(expected, batch, 1)
        np.testing.assert_array_equal(tree.sample_counts(sampler, 3), expected)

    def test_best_round_replay(self):
        rng = np.random.default_rng(4)
        config = Config(tasks=SMALL_TASKS, method="small_xgboost", device="cpu", epochs=2,
                        early_stopping=False, keep_checkpoints=1, learning_rate=0.03,
                        selection_mode="equal_relative", output_mode="numeric_expectation",
                        prompt_length=0)
        rows = {t: [dict(task=t, series=rng.normal(size=(30, 28)).astype("float32"),
                         target=i % n, index=i) for i in range(96)]
                for t, n in zip(SMALL_TASKS, [10, 126, 21])}
        datasets = dict(train=rows, validation=rows, test=rows)
        classes = {task: list(map(str, range(n))) for task, n in (("cwru-v4", 10), ("tep-v4", 21))}
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                patch.object(tree, "load_data", return_value=(datasets, {}, classes, 28)):
            run = Path(folder)
            tree.train(config, run)
            report = json.loads((run / "experiment_summary.json").read_text())
            self.assertEqual(report["epochs_completed"], 2)
            self.assertEqual(report["test_metrics"], report["best_validation_metrics"])
            self.assertEqual(len(list((run / "checkpoints").glob("*.pt"))), 1)
            state = torch.load(run / "checkpoints" / report["best_checkpoint"]["file"],
                               map_location="cpu", weights_only=True)
            self.assertEqual(state["epoch"], report["best_checkpoint"]["epoch"])
            self.assertEqual(tree.evaluate_checkpoint(state, rows, classes, config), report["test_metrics"])
            for task in SMALL_TASKS:
                self.assertTrue((run / "test_outputs" / f"{task}_predictions.csv").is_file())
