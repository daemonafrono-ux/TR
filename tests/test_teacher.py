"""Mean Teacher ownership, arithmetic and CPU-only tiny T5 loop verification."""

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
from torch.nn import functional as F

from trcore import engine
from trcore.adapters import TRAdapter
from trcore.config import Config, parse_config
from trcore.model import TimeSeriesModel
from trcore.teacher import MeanTeacher
from test_adapters import batch, tiny_base


class TinyTokenizer:
    pad_token_id = 0

    def __call__(self, text, *, max_length, **kwargs):
        rows = [[2, 3, 1]] if isinstance(text, str) else [[4 + int(label), 1] for label in text]
        ids = torch.tensor([row[:max_length] + [0] * max(0, max_length - len(row)) for row in rows])
        return {"input_ids": ids, "attention_mask": ids.ne(0).long()}

    def batch_decode(self, rows, **kwargs):
        return ["1" if 5 in row else "0" for row in rows.tolist()]


class TeacherTests(unittest.TestCase):
    def make_model(self, **settings):
        return TimeSeriesModel(tiny_base(), Config(teacher=True, **settings).validate(), 3)

    def test_configuration_defaults_flags_and_validation(self):
        default, _ = parse_config([])
        disabled, _ = parse_config(["--no-teacher"])
        self.assertEqual(default.to_dict(), disabled.to_dict())
        self.assertFalse(default.teacher)
        enabled, _ = parse_config(["--teacher", "--teacher-rampup-steps", "0"])
        self.assertTrue(enabled.teacher)
        self.assertEqual(enabled.teacher_rampup_steps, 0)
        invalid = {"teacher_decay": (-1, 1, float("inf"), float("nan")),
                   "teacher_weight": (-1, float("inf"), float("nan")),
                   "teacher_noise_std": (-1, float("inf"), float("nan")),
                   "teacher_rampup_steps": (-1, 1.5, True)}
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    Config(**{name: value}).validate()

    def test_no_teacher_rng_state_outputs_gradients_are_bitwise_identical(self):
        for method in ("matrix_tr", "lora1"):
            results = []
            for extra in ([], ["--no-teacher"]):
                engine.seed_everything(93)
                config, _ = parse_config(["--method", method, "--compute", "grouped_uv", *extra])
                model = TimeSeriesModel(tiny_base(), config, 3).train()
                with patch.object(engine, "MeanTeacher", side_effect=AssertionError("Disabled teacher constructed")):
                    teacher = engine.MeanTeacher(model, config, 0) if config.teacher else None
                    self.assertIsNone(teacher)
                    outputs = []
                    for task in ("cwru", "cmapss"):
                        out = model(batch(task))
                        outputs.extend(value.detach().clone() for value in out.values())
                        out["loss"].backward()
                results.append((model.state_dict(), outputs,
                                {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None},
                                torch.get_rng_state().clone()))
            left, right = results
            for index in (0, 2):
                self.assertEqual(left[index].keys(), right[index].keys())
                for name in left[index]:
                    torch.testing.assert_close(left[index][name], right[index][name], rtol=0, atol=0)
            for a, b in zip(left[1], right[1]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(left[3], right[3], rtol=0, atol=0)

    def test_copy_shares_only_frozen_parameters_and_has_own_execution(self):
        for method in ("matrix_tr", "lora1", "lora16"):
            with self.subTest(method=method):
                student = self.make_model(method=method, compute="grouped_uv")
                state = torch.get_rng_state().clone()
                teacher = MeanTeacher(student, student.settings, 0)
                torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)
                self.assertFalse(teacher.model.training)
                self.assertIsNot(student.execution, teacher.model.execution)
                target = dict(teacher.model.named_parameters())
                for name, p in student.named_parameters():
                    self.assertFalse(target[name].requires_grad)
                    if p.requires_grad:
                        self.assertNotEqual(p.data_ptr(), target[name].data_ptr(), name)
                    else:
                        self.assertEqual(p.data_ptr(), target[name].data_ptr(), name)
                    torch.testing.assert_close(p, target[name], rtol=0, atol=0)
                if method == "matrix_tr":
                    original = dict(student.named_modules())
                    for name, module in teacher.model.named_modules():
                        if isinstance(module, TRAdapter):
                            self.assertIs(module.execution, teacher.model.execution)
                            self.assertIs(module.group, teacher.model.base.tr_groups[module.group_name])
                            self.assertIsNot(module.group, original[name].group)

    def test_no_teacher_actual_engine_preserves_rng_gradients_outputs_and_profile(self):
        rows = [{"task": "cmapss", "series": np.arange(12, dtype=np.float32).reshape(4, 3) + i,
                 "target": float(20 + 10 * i), "index": i} for i in range(4)]
        datasets = {split: {"cmapss": list(rows)} for split in ("train", "validation", "test")}
        results = []
        for flag in ([], ["--no-teacher"]):
            config, _ = parse_config([*flag, "--device", "cpu", "--epochs", "1", "--no-early-stopping",
                                      "--batch-size", "2", "--eval-batch-size", "2", "--sampling", "exhaustive",
                                      "--prompt-length", "4", "--profile-flops", "--tasks", "cmapss"])
            models, outputs = [], []

            def load_model(*args):
                model = TimeSeriesModel(tiny_base(), config, 3)
                model.register_forward_hook(lambda module, inputs, out: outputs.append(
                    {name: value.detach().clone() for name, value in out.items()}))
                models.append(model)
                return model, TinyTokenizer()

            with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                run = Path(directory)
                with patch.object(engine, "load_data", return_value=(datasets, {}, {}, 3)), \
                        patch.object(engine, "load_model", side_effect=load_model), \
                        patch.object(engine, "model_fingerprint", return_value={}), \
                        patch.object(engine, "MeanTeacher", side_effect=AssertionError("Disabled teacher constructed")) as disabled:
                    engine.train(config, run)
                    disabled.assert_not_called()
                model = models[0]
                summary = json.loads((run / "experiment_summary.json").read_text())
                profile = json.loads((run / "compute_profile.json").read_text())
                self.assertNotIn("teacher", summary)
                self.assertNotIn("teacher", profile)
                self.assertNotIn("task_consistency_losses", summary["epoch_records"][0])
                results.append({"state": model.state_dict(), "outputs": outputs,
                                "gradients": {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None},
                                "torch_rng": torch.get_rng_state().clone(), "numpy_rng": np.random.get_state(),
                                "python_rng": random.getstate(), "profile": profile,
                                "test_metrics": summary["test_metrics"]})
        left, right = results
        for key in ("state", "gradients"):
            self.assertEqual(left[key].keys(), right[key].keys())
            for name in left[key]:
                torch.testing.assert_close(left[key][name], right[key][name], rtol=0, atol=0)
        self.assertEqual(len(left["outputs"]), len(right["outputs"]))
        for a, b in zip(left["outputs"], right["outputs"]):
            for name in a:
                torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
        torch.testing.assert_close(left["torch_rng"], right["torch_rng"], rtol=0, atol=0)
        np.testing.assert_array_equal(left["numpy_rng"][1], right["numpy_rng"][1])
        self.assertEqual(left["numpy_rng"][2:], right["numpy_rng"][2:])
        for key in ("python_rng", "profile", "test_metrics"):
            self.assertEqual(left[key], right[key])

    def test_relative_jitter_preserves_constant_and_zero_channels(self):
        student = self.make_model(teacher_noise_std=0.2)
        teacher = MeanTeacher(student, student.settings, 0)
        series = torch.tensor([[[1., 9., 0.], [2., 9., 0.], [3., 9., 0.]],
                               [[4., -2., 0.], [8., -2., 0.], [12., -2., 0.]]])
        inputs = {"series": series.clone(), "task": "cwru", "labels": torch.tensor([1])}
        torch.manual_seed(21)
        expected = series + torch.randn_like(series) * series.std(dim=-2, keepdim=True, unbiased=False) * 0.2
        torch.manual_seed(21)
        actual = teacher.student_batch(inputs)
        torch.testing.assert_close(actual["series"], expected, rtol=0, atol=0)
        torch.testing.assert_close(actual["series"][..., 1:], series[..., 1:], rtol=0, atol=0)
        torch.testing.assert_close(inputs["series"], series, rtol=0, atol=0)
        self.assertIs(actual["labels"], inputs["labels"])
        teacher.settings.teacher_noise_std = 0
        state = torch.get_rng_state().clone()
        self.assertIs(teacher.student_batch(inputs)["series"], inputs["series"])
        torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)

    def test_ema_running_mean_decay_cap_and_buffers(self):
        student = self.make_model(teacher_decay=0.6)
        student.register_buffer("update_marker", torch.tensor([0.]))
        teacher = MeanTeacher(student, student.settings, 0)
        self.assertNotEqual(student.update_marker.data_ptr(), teacher.model.update_marker.data_ptr())
        for update, expected_decay in enumerate((0., 0.5, 0.6, 0.6)):
            old = {name: p.clone() for name, p in teacher.parameters.items()}
            with torch.no_grad():
                for p in student.parameters():
                    if p.requires_grad:
                        p.add_(update + 1.)
                student.update_marker.fill_(update + 10)
            teacher.update(student)
            self.assertEqual(teacher.last_decay, expected_decay)
            self.assertEqual(teacher.num_updates, update + 1)
            current = dict(student.named_parameters())
            for name, p in teacher.parameters.items():
                expected = old[name].mul_(expected_decay).add_(current[name], alpha=1 - expected_decay)
                torch.testing.assert_close(p, expected, rtol=0, atol=0)
                if update == 0:
                    torch.testing.assert_close(p, current[name], rtol=0, atol=0)
            torch.testing.assert_close(teacher.model.update_marker, student.update_marker, rtol=0, atol=0)

    def test_regression_consistency_and_ramp(self):
        student = self.make_model(teacher_weight=0.2, teacher_rampup_steps=4)
        teacher = MeanTeacher(student, student.settings, 0)
        prediction = torch.tensor([0., 125.], requires_grad=True)
        target = torch.tensor([125., 0.], requires_grad=True)
        loss = teacher.consistency_loss({"predictions": prediction}, {"predictions": target}, {"task": "cmapss"})
        self.assertEqual(loss.item(), 1.)
        loss.backward()
        self.assertIsNotNone(prediction.grad)
        self.assertIsNone(target.grad)
        self.assertEqual([teacher.weight(step) for step in (0, 1, 3, 10)], [0.05, 0.1, 0.2, 0.2])
        teacher.settings.teacher_rampup_steps = 0
        self.assertEqual(teacher.weight(0), 0.2)

    def test_token_consistency_masks_padding_and_detaches_teacher(self):
        student = self.make_model()
        teacher = MeanTeacher(student, student.settings, 0)
        logits = torch.randn(2, 3, 5, requires_grad=True)
        target = torch.randn(2, 3, 5, requires_grad=True)
        labels = torch.tensor([[1, -100, 0], [2, 1, -100]])
        mask = labels.ne(-100) & labels.ne(0)
        expected = F.kl_div(logits[mask].log_softmax(-1), target.detach()[mask].softmax(-1), reduction="batchmean")
        actual = teacher.consistency_loss({"logits": logits}, {"logits": target}, {"labels": labels})
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertIsNone(target.grad)
        self.assertEqual(logits.grad[~mask].count_nonzero().item(), 0)
        empty = teacher.consistency_loss({"logits": logits}, {"logits": target}, {"labels": labels.new_full(labels.shape, -100)})
        self.assertEqual(empty.item(), 0)

    def test_step_orders_clean_teacher_before_noisy_student(self):
        student = self.make_model()
        teacher = MeanTeacher(student, student.settings, 0)
        calls = []
        inputs = batch("cwru")
        handles = [model.register_forward_pre_hook(
            lambda model, args, name=name: calls.append((name, torch.is_grad_enabled(), model.training, args[0]["series"].clone())))
            for name, model in (("teacher", teacher.model), ("student", student))]
        try:
            total, supervised, consistency, weight = teacher.step_loss(student, inputs, 0)
            total.backward()
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual([row[:3] for row in calls], [("teacher", False, False), ("student", True, True)])
        torch.testing.assert_close(calls[0][3], inputs["series"], rtol=0, atol=0)
        self.assertFalse(torch.equal(calls[1][3], inputs["series"]))
        torch.testing.assert_close(total, supervised + weight * consistency)
        self.assertTrue(all(p.grad is None for p in teacher.model.parameters()))
        self.assertFalse(student.execution.active)
        self.assertFalse(teacher.model.execution.active)

    def test_profile_includes_teacher_without_changing_rng_or_ema(self):
        student = self.make_model(tasks=("cmapss",))
        teacher = MeanTeacher(student, student.settings, 0)
        data = batch("cmapss")
        kwargs = (student, {"cmapss": [0]}, lambda rows: data, torch.device("cpu"), 2)
        state = torch.get_rng_state().clone()
        plain = engine.profile_compute(*kwargs)
        enabled = engine.profile_compute(*kwargs, teacher=teacher)
        torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)
        self.assertGreater(enabled["tasks"]["cmapss"]["supported_forward_backward_flops"],
                           plain["tasks"]["cmapss"]["supported_forward_backward_flops"])
        self.assertIn("teacher", enabled)
        self.assertNotIn("teacher", plain)
        self.assertEqual(teacher.num_updates, 0)

    def test_tiny_t5_engine_loop_evaluates_and_restores_student(self):
        config, _ = parse_config(["--teacher", "--device", "cpu", "--epochs", "2", "--no-early-stopping",
                                  "--batch-size", "2", "--eval-batch-size", "2", "--sampling", "exhaustive",
                                  "--prompt-length", "4", "--target-length", "3", "--profile-flops",
                                  "--compute", "grouped_uv", "--tasks", "cwru", "cmapss"])
        rows = {task: [{"task": task, "series": np.arange(12, dtype=np.float32).reshape(4, 3) + i,
                        "target": i % 2 if task == "cwru" else float(20 + i * 10), "index": i}
                       for i in range(4)] for task in config.tasks}
        datasets = {split: {task: list(data) for task, data in rows.items()}
                    for split in ("train", "validation", "test")}
        student, tokenizer = TimeSeriesModel(tiny_base(), config, 3), TinyTokenizer()
        teachers, calls = [], []
        evaluate = engine.evaluate

        def make_teacher(*args):
            teacher = MeanTeacher(*args)
            teachers.append(teacher)
            return teacher

        def observe(model, data, *args, **kwargs):
            self.assertIs(model, student)
            self.assertIsNot(model, teachers[0].model)
            before = teachers[0].num_updates

            def clean_input(module, inputs):
                values = inputs[0]
                expected = torch.from_numpy(np.stack([rows[values["task"]][index]["series"] for index in values["indices"]]))
                torch.testing.assert_close(values["series"], expected, rtol=0, atol=0)
                self.assertFalse(module.training)
                self.assertFalse(torch.is_grad_enabled())

            hook = model.register_forward_pre_hook(clean_input)
            try:
                with patch.object(teachers[0], "predict", side_effect=AssertionError("Teacher used in evaluation")):
                    result = evaluate(model, data, *args, **kwargs)
            finally:
                hook.remove()
            self.assertEqual(teachers[0].num_updates, before)
            calls.append("test" if data is datasets["test"] else "validation")
            return result

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            run = Path(directory)
            with patch.object(engine, "load_data", return_value=(datasets, {}, {"cwru": ["0", "1"]}, 3)), \
                    patch.object(engine, "load_model", return_value=(student, tokenizer)), \
                    patch.object(engine, "model_fingerprint", return_value={}), \
                    patch.object(engine, "MeanTeacher", side_effect=make_teacher), \
                    patch.object(engine, "evaluate", side_effect=observe):
                engine.train(config, run)
            summary = json.loads((run / "experiment_summary.json").read_text())
            self.assertEqual(calls, ["validation", "validation", "test"])
            self.assertEqual(summary["optimizer_steps"], 8)
            self.assertEqual(summary["teacher"]["ema_updates"], 8)
            self.assertEqual(summary["teacher"]["evaluation_model"], "student")
            self.assertEqual(len(teachers), 1)
            for record in summary["epoch_records"]:
                self.assertEqual(set(record["task_supervised_losses"]), {"cwru", "cmapss"})
                self.assertEqual(set(record["task_consistency_losses"]), {"cwru", "cmapss"})
            self.assertIn("teacher", json.loads((run / "compute_profile.json").read_text()))
            checkpoint = torch.load(run / "checkpoints" / summary["best_checkpoint"]["file"], weights_only=True)
            self.assertEqual(set(checkpoint["parameters"]), set(student.trainable_state()))
            for name, value in student.trainable_state().items():
                torch.testing.assert_close(value, checkpoint["parameters"][name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
