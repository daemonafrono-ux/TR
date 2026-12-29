"""CPU checks for the seven Batch 016 small neural baselines."""

import unittest

import torch
from torch.nn import functional as F

from trcore.config import Config, SMALL_METHODS, SMALL_TASKS
from trcore.data import Collator
from trcore.engine import model_fingerprint, training_autocast
from trcore.model import load_model
from trcore.small_models import stat_features


# (016 joint model, identical encoder with just the reference 21-class TEP head)
EXPECTED = {
    "small_1dcnn": (35_694, 35_285),
    "small_cnn": (225_486, 224_757),
    "small_lstm": (92_398, 91_989),
    "small_transformer": (408_430, 407_701),
    "small_ipo_vit": (601_710, 600_341),
    "small_mlp": (118_926, 118_677),
    "small_stat_mlp": (32_046, 31_637),
}


def config(method):
    return Config(method=method, tasks=SMALL_TASKS, output_mode="numeric_expectation", device="cpu",
                  train_precision="bf16", prompt_length=0, model_path="/no-t5").validate()


def samples(task):
    labels = {"cwru-v4": [0, 1, 8, 9], "cmapss-full": [0, 7, 8, 125], "tep-v4": [0, 1, 10, 20]}
    x = torch.randn(4, 30, 28, generator=torch.Generator().manual_seed(42)).numpy()
    return [dict(task=task, series=x[i], target=y, index=i) for i, y in enumerate(labels[task])]


class SmallModelsTests(unittest.TestCase):
    def test_parameter_counts_and_shapes(self):
        self.assertEqual(set(SMALL_METHODS), set(EXPECTED))
        for method, (joint, tep) in EXPECTED.items():
            with self.subTest(method=method):
                cfg = config(method)
                model, tokenizer = load_model(cfg, 28)
                self.assertIsNone(tokenizer)
                self.assertEqual(model_fingerprint(cfg), {})
                self.assertEqual(model.adapter_report["task_widths"],
                                 {"cwru-v4": 10, "cmapss-full": 26, "tep-v4": 21})
                self.assertEqual(model.head.out_features, 26)
                self.assertEqual(model.task_bias.shape, (3, 28))
                self.assertEqual(model.parameter_report()["trainable"], joint)
                self.assertEqual(model.parameter_report()["total"], joint)
                self.assertEqual(model.adapter_report["encoder_parameters"] +
                                 21 * (model.head.in_features + 1), tep)
                batch = Collator(None, cfg)(samples("tep-v4"))
                batch["series"] = batch["series"][:, :-1]
                with self.assertRaisesRegex(ValueError, "30 x 28"):
                    model(batch)

    def test_shared_gradients_and_outputs(self):
        for method in SMALL_METHODS:
            cfg = config(method)
            model, _ = load_model(cfg, 28)
            collate = Collator(None, cfg)
            for task in SMALL_TASKS:
                with self.subTest(method=method, task=task):
                    model.zero_grad(set_to_none=True)
                    batch = collate(samples(task))
                    self.assertEqual(set(batch), {"series", "targets", "indices", "task"})
                    captured = []
                    handle = model.head.register_forward_hook(lambda m, args, z: captured.append(z))
                    with training_autocast(torch.device("cpu"), cfg.train_precision):
                        out = model(batch)
                    handle.remove()
                    width = model.adapter_report["task_widths"][task]
                    self.assertEqual(captured[0].shape, (4, 26))
                    logits = captured[0][:, :width].float()
                    if task == "cmapss-full":
                        expected = (logits.softmax(-1) * torch.arange(0., 126., 5.)).sum(-1)
                        labels = torch.tensor([0, 1, 2, 25])
                    else:
                        expected = logits.argmax(-1)
                        labels = batch["targets"].long()
                    torch.testing.assert_close(out["predictions"], expected)
                    torch.testing.assert_close(out["loss"], F.cross_entropy(logits, labels))
                    out["loss"].backward()
                    self.assertTrue(any(p.grad.abs().sum() > 0 for p in model.encoder.parameters()))
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.encoder.parameters()))
                    self.assertGreater(model.head.weight.grad[:width].abs().sum().item(), 0)
                    self.assertEqual(model.head.weight.grad[width:].count_nonzero().item(), 0)
                    self.assertEqual(model.head.bias.grad[width:].count_nonzero().item(), 0)
                    for key, grad in zip(SMALL_TASKS, model.task_bias.grad):
                        self.assertTrue(torch.isfinite(grad).all())
                        self.assertEqual(grad.abs().sum().item() > 0, key == task)

    def test_batchnorm_buffers_survive_selection(self):
        for method in ("small_1dcnn", "small_stat_mlp", "small_ipo_vit"):
            with self.subTest(method=method):
                cfg = config(method)
                model, _ = load_model(cfg, 28)
                batch = Collator(None, cfg)(samples("cmapss-full"))
                with torch.no_grad():
                    model.train()(batch)
                    snapshot = model.trainable_state()
                    self.assertTrue(any(key.endswith(".running_mean") for key in snapshot))
                    expected = model.eval()(batch)
                    model.train()(batch)
                    model.load_trainable_state(snapshot)
                    torch.testing.assert_close(model.eval()(batch), expected, rtol=0, atol=0)
                    self.assertTrue(all(x.item() == 1 for key, x in model.state_dict().items()
                                        if key.endswith(".num_batches_tracked")))

    def test_statistics_are_window_local(self):
        x = torch.zeros(2, 30, 28)
        x[0, ::2] = 2
        x[1] = -3
        features = stat_features(x)
        self.assertEqual(features.shape, (2, 168))
        torch.testing.assert_close(features[0, ::28], torch.tensor([1, 1, 0, 2, 2 ** 0.5, 2]))
        torch.testing.assert_close(features[1, ::28], torch.tensor([-3., 0., -3., -3., 3., 0.]))
        padded = torch.zeros(1, 30, 28, requires_grad=True)
        stat_features(padded).sum().backward()
        self.assertTrue(torch.isfinite(padded.grad).all())


if __name__ == "__main__":
    unittest.main()
