"""Loop plumbing on four artificial scalar samples, never project datasets."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from trcore import engine
from trcore.config import Config, parse_config
from trcore.model import TimeSeriesModel


class ToyModel(nn.Module):
    parameter_report = TimeSeriesModel.parameter_report
    trainable_state = TimeSeriesModel.trainable_state
    load_trainable_state = TimeSeriesModel.load_trainable_state

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 2)
        self.adapter_report = {"site_count": 1}

    def forward(self, batch):
        logits = self.linear(batch["series"])
        return {"loss": nn.functional.cross_entropy(logits, batch["targets"].long()), "logits": logits}

    def generate(self, batch):
        return self.linear(batch["series"]).argmax(dim=-1, keepdim=True)


class ToyTokenizer:
    def batch_decode(self, values, **kwargs):
        return [str(row[0]) for row in values.tolist()]


def collate(rows):
    return {"task": "cwru", "series": torch.tensor([[row["x"]] for row in rows]),
            "targets": torch.tensor([row["y"] for row in rows], dtype=torch.float32),
            "indices": [row["index"] for row in rows]}


class EngineTests(unittest.TestCase):
    def test_interim_option_defaults_and_bounds(self):
        default = parse_config([])[0]
        self.assertNotIn("interim_test_epoch", default.to_dict())
        cfg, _ = parse_config(["--epochs", "150", "--interim-test-epoch", "100"])
        self.assertEqual(cfg.to_dict()["interim_test_epoch"], 100)
        for epoch in (-1, 150, 151):
            with self.assertRaisesRegex(ValueError, "interim_test_epoch"):
                Config(epochs=150, interim_test_epoch=epoch).validate()

    def test_interim_test_preserves_training_and_independent_winner(self):
        from run_data_v2_comparison import read, result_row

        class StochasticModel(ToyModel):
            def forward(self, batch):
                if self.training:
                    batch = dict(batch, series=nn.functional.dropout(batch["series"], p=.25))
                return super().forward(batch)

            def generate(self, batch):
                # Force test-time RNG use even though production decoding is greedy.
                random.random()
                np.random.rand()
                torch.rand(1)
                return super().generate(batch)

        rows = [{"x": float(i), "y": i % 2, "index": i} for i in range(4)]
        sets = {split: {"cwru": list(rows)} for split in ("train", "validation", "test")}
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            results = []
            for epoch in (0, 100):
                run = Path(directory) / str(epoch)
                run.mkdir()
                cfg = Config(tasks=("cwru",), output_mode="text", device="cpu", epochs=150,
                             early_stopping=False, batch_size=4, eval_batch_size=4,
                             keep_checkpoints=1, interim_test_epoch=epoch)
                # Force a winner before the boundary and then evict it from the main top K.
                scores = [(.1 if i == 147 else .2 if i == 79 else .3, {}) for i in range(1, 151)]
                with patch.object(engine, "load_data", return_value=(sets, {}, {"cwru": ["0", "1"]}, 1)), \
                        patch.object(engine, "model_fingerprint", return_value={}), \
                        patch.object(engine, "load_model", side_effect=lambda *args: (StochasticModel(), ToyTokenizer())), \
                        patch.object(engine, "selection_score", side_effect=scores), \
                        patch.object(engine, "Collator", return_value=collate):
                    engine.train(cfg, run)
                summary = read(run / "experiment_summary.json")
                best = summary["best_checkpoint"]
                self.assertEqual((best["epoch"], summary["optimizer_steps"]), (147, 150))
                self.assertEqual(len((run / "test_metrics.jsonl").read_text().splitlines()), 1)
                params = torch.load(run / "checkpoints" / best["file"], weights_only=True)["parameters"]
                results.append((summary, params, torch.get_rng_state(), random.random(), np.random.rand()))
            control, measured = results
            self.assertEqual(control[0]["test_metrics"], measured[0]["test_metrics"])
            self.assertEqual([r["task_losses"] for r in control[0]["epoch_records"]],
                             [r["task_losses"] for r in measured[0]["epoch_records"]])
            for name, param in control[1].items():
                self.assertTrue(torch.equal(param, measured[1][name]))
            self.assertTrue(torch.equal(control[2], measured[2]))
            self.assertEqual(control[3:], measured[3:])
            self.assertGreater(measured[0]["interim_evaluation_seconds"], 0)
            interim = run / "at_100"
            best = read(interim / "checkpoints/index.json")["best"]
            self.assertEqual(best["epoch"], 79)
            self.assertTrue((interim / "checkpoints" / best["file"]).is_file())
            self.assertFalse((run / "checkpoints" / best["file"]).exists())
            self.assertEqual(read(interim / "test_metrics.json")["checkpoint"], best)
            self.assertEqual(read(interim / "progress.json")["status"], "completed")
            self.assertEqual(read(interim / "config.json")["epochs"], 150)
            self.assertTrue((interim / "test_outputs/cwru_predictions.csv").is_file())
            row = result_row(interim, cfg.seed, cfg.method, None)
            self.assertEqual((row["epochs"], row["steps"], row["best_epoch"]), (100, 100, 79))

    def test_cpu_fixture_loop_selects_on_validation_then_tests(self):
        rows = [{"x": float(i), "y": i % 2, "index": i} for i in range(4)]
        sets = {split: {"cwru": list(rows)} for split in ("train", "validation", "test")}
        calls = []
        evaluate = engine.evaluate

        def observe(model, datasets, *args, **kwargs):
            calls.append("test" if datasets is sets["test"] else "validation")
            return evaluate(model, datasets, *args, **kwargs)

        config = Config(tasks=("cwru",), output_mode="text", device="cpu", epochs=2,
                        early_stopping=False, batch_size=2, eval_batch_size=2)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            run = Path(directory)
            with patch.object(engine, "load_data", return_value=(sets, {"mode": "train_holdout"}, {"cwru": ["0", "1"]}, 1)), \
                    patch.object(engine, "load_model", side_effect=lambda *args: (ToyModel(), ToyTokenizer())), \
                    patch.object(engine, "model_fingerprint", return_value={}), \
                    patch.object(engine, "Collator", return_value=collate), \
                    patch.object(engine, "evaluate", side_effect=observe):
                engine.train(config, run)
            summary = json.loads((run / "experiment_summary.json").read_text())
            self.assertEqual(summary["optimizer_steps"], 4)
            self.assertEqual(summary["epochs_completed"], 2)
            self.assertEqual(calls, ["validation", "validation", "test"])
            self.assertEqual(summary["task_steps"], {"cwru": 4})
            self.assertFalse(summary["early_stopped"])
            self.assertTrue((run / "test_outputs/cwru_predictions.csv").is_file())
            self.assertEqual(json.loads((run / "progress.json").read_text())["status"], "completed")
            best = json.loads((run / "checkpoints/index.json").read_text())["best"]
            self.assertEqual(summary["best_checkpoint"], best)
            self.assertLessEqual(len(list((run / "checkpoints").glob("*.pt"))), 3)


if __name__ == "__main__":
    unittest.main()
