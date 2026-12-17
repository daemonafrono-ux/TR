"""010 small-model baseline. All checks run on CPU, with no pretrained assets."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from trcore import engine
from trcore.config import Config, LSTM_TASKS, parse_config
from trcore.data import Collator
from trcore.model import load_model


def settings(**kwargs):
    options = dict(method="lstm", tasks=LSTM_TASKS, output_mode="numeric_expectation",
                   model_path="/missing-t5", device="cpu")
    options.update(kwargs)
    return Config(**options).validate()


def rows(task, labels):
    length = 100 if task == "psm-old" else 30
    return [dict(series=np.full((length, 28), i, dtype=np.float32), target=y, index=i, task=task)
            for i, y in enumerate(labels)]


class LSTM010Tests(unittest.TestCase):
    def test_cli_and_constraints(self):
        cfg, _ = parse_config(["--method", "lstm", "--output-mode", "numeric_expectation",
                               "--tasks", *LSTM_TASKS, "--device", "cpu"])
        self.assertEqual(cfg.method, "lstm")
        for bad in (dict(tasks=("cwru-v2",)), dict(output_mode="hybrid"), dict(teacher=True),
                    dict(layer_routing="shared_private")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                settings(**bad)

    def test_task_outputs_and_shared_gradients(self):
        cfg = settings()
        model, tokenizer = load_model(cfg, 28)
        self.assertIsNone(tokenizer)
        self.assertEqual(engine.model_fingerprint(cfg), {})
        self.assertEqual(model.parameter_report()["trainable"], 454240)
        self.assertEqual(model.parameter_report()["total"], 454240)
        model.eval()
        collate = Collator(tokenizer, cfg)
        for task, labels in (("psm-old", [0, 1]), ("cwru-v2", [1, 2, 3]),
                             ("cmapss-v2", [0, 7, 8, 125])):
            model.zero_grad(set_to_none=True)
            batch = collate(rows(task, labels))
            self.assertEqual(set(batch), {"series", "targets", "indices", "task"})
            captured = []
            hook = model.heads[task].register_forward_hook(lambda module, inputs, output: captured.append(output))
            out = model(batch)
            hook.remove()
            logits, = captured
            if task == "cmapss-v2":
                predicted = logits.softmax(-1) @ torch.arange(0., 126., 5.)
                classes = torch.tensor([0, 1, 2, 25])
            else:
                predicted, classes = logits.argmax(-1), torch.tensor(labels)
            torch.testing.assert_close(out["predictions"], predicted)
            torch.testing.assert_close(out["loss"], F.cross_entropy(logits, classes))
            out["loss"].backward()
            self.assertGreater(model.encoder.weight_ih_l0.grad.abs().sum().item(), 0)
            for name, head in model.heads.items():
                self.assertEqual(head.weight.grad is not None, name == task)

    def test_shared_training_loop_and_checkpoint(self):
        cfg = settings(epochs=1, batch_size=2, eval_batch_size=2, sampling="exhaustive")
        samples = {"cwru-v2": rows("cwru-v2", [0, 1, 2, 3]), "psm-old": rows("psm-old", [0, 1]),
                   "cmapss-v2": rows("cmapss-v2", [0, 125])}
        datasets = {stage: samples for stage in ("train", "validation", "test")}
        classes = {"cwru-v2": ["0", "1", "2", "3"], "psm-old": ["0", "1"]}
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            run = Path(temp)
            with patch.object(engine, "load_data", return_value=(datasets, {}, classes, 28)):
                engine.train(cfg, run)
            result = json.loads((run / "experiment_summary.json").read_text())
            self.assertEqual(result["task_steps"], {"cwru-v2": 2, "cmapss-v2": 1, "psm-old": 1})
            checkpoint = run / "checkpoints" / result["best_checkpoint"]["file"]
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model, tokenizer = load_model(cfg, 28)
            model.load_trainable_state(weights["parameters"])
            metrics = engine.evaluate(model, samples, Collator(tokenizer, cfg), tokenizer,
                                      classes, cfg, torch.device("cpu"))
            self.assertEqual(metrics, result["test_metrics"])
            self.assertTrue(all(m["invalid_rate"] == 0.0 for m in metrics.values()))


if __name__ == "__main__":
    unittest.main()
