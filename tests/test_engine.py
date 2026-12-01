"""Loop plumbing on four artificial scalar samples, never project datasets."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from trcore import engine
from trcore.config import Config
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
