"""CPU coverage of time-series-only encoder inputs in Batch 017."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_adapters import tiny_base
from test_dpcc_reference import TASKS, fixture
from test_output_modes_010 import rows
from test_teacher import TinyTokenizer
from trcore.config import Config, parse_config
from trcore.data import Collator
from trcore.dpcc import DPCC
from trcore.dpcc_reference import DPCCReferences
from trcore.engine import evaluate, training_autocast
from trcore.model import TimeSeriesModel


class LabelsOnlyTokenizer(TinyTokenizer):
    def __call__(self, text, **kwargs):
        if isinstance(text, str):
            raise AssertionError("Encoder prompts must never be tokenized")
        return super().__call__(text, **kwargs)


class NoPromptTests(unittest.TestCase):
    def test_cli_and_positive_prompt_compatibility(self):
        cfg, _ = parse_config(["--prompt-length", "0", "--device", "cpu"])
        self.assertEqual(cfg.to_dict()["prompt_length"], 0)
        self.assertEqual(parse_config([])[0].prompt_length, 128)
        for invalid in (-1, 0.5, False):
            with self.assertRaisesRegex(ValueError, "prompt_length"):
                replace(cfg, prompt_length=invalid).validate()
        with self.assertRaisesRegex(ValueError, "target_length"):
            replace(cfg, target_length=0).validate()

        data = rows("cwru", [0, 1])
        batch = Collator(LabelsOnlyTokenizer(), cfg)(data)
        self.assertNotIn("input_ids", batch)
        self.assertNotIn("attention_mask", batch)
        self.assertEqual(batch["labels"][0].tolist(), [4, 1, -100, -100, -100, -100])
        self.assertEqual(batch["decoder_input_ids"][0].tolist(), [0, 4, 1, 0, 0, 0])
        prompted = replace(cfg, prompt_length=24, train_precision="bf16")
        old_batch = Collator(TinyTokenizer(), prompted)(data)
        for key in ("series", "targets", "labels", "decoder_input_ids"):
            torch.testing.assert_close(batch[key], old_batch[key])
        model = TimeSeriesModel(tiny_base(), prompted, 3)
        inputs, mask = model.embeddings(old_batch)
        self.assertEqual(inputs.shape, (2, 4 + 24, 16))
        torch.testing.assert_close(inputs[:, 4:], model.base.shared(old_batch["input_ids"]))
        torch.testing.assert_close(mask[:, 4:], old_batch["attention_mask"])

    def test_time_series_matches_prompted_encoder_prefix(self):
        cfg = Config(device="cpu", train_precision="bf16", prompt_length=24).validate()
        model = TimeSeriesModel(tiny_base(), cfg, 3)
        batch = Collator(TinyTokenizer(), cfg)(rows("cwru", [0, 1]))
        for precision in ("fp32", "bf16"):
            with self.subTest(precision=precision), training_autocast(torch.device("cpu"), precision):
                cfg.prompt_length = 24
                original, mask = model.embeddings(batch)
                cfg.prompt_length = 0
                # Ignore even stale prompt fields and do not perform an embedding lookup.
                with patch.object(model.base.shared, "forward", side_effect=AssertionError("token lookup")):
                    actual, actual_mask = model.embeddings(batch)
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, original[:, :4], atol=0, rtol=0)
                torch.testing.assert_close(actual_mask, mask[:, :4])

    def track_encoder(self, model):
        tasks, projected = [], []

        def check(module, args, kwargs):
            self.assertIsNone(kwargs.get("input_ids"))
            self.assertEqual(kwargs["inputs_embeds"].dtype, torch.float32)
            torch.testing.assert_close(kwargs["inputs_embeds"], projected.pop().float(), atol=0, rtol=0)
            mask = kwargs["attention_mask"]
            self.assertEqual(mask.shape, kwargs["inputs_embeds"].shape[:2])
            self.assertTrue(mask.eq(1).all())
            tasks.append(model.execution.task)

        projection_hook = model.ts_projection.register_forward_hook(lambda mod, args, ts: projected.append(ts))
        encoder_hook = model.base.encoder.register_forward_pre_hook(check, with_kwargs=True)
        self.addCleanup(projection_hook.remove)
        self.addCleanup(encoder_hook.remove)
        return tasks

    def test_bf16_train_fp32_evaluation_and_generation(self):
        cpu = torch.device("cpu")
        data = {task: rows(task, [0, 125] if task == "cmapss-full" else [0, 1]) for task in TASKS}
        classes = {task: ["0", "1"] for task in ("cwru-v4", "tep-v4")}
        for method, routing in (("lora1", "none"), ("matrix_tr", "shared_private")):
            with self.subTest(method=method):
                cfg = Config(tasks=TASKS, method=method, layer_routing=routing, compute="grouped_uv",
                             output_mode="numeric_expectation", device="cpu", train_precision="bf16",
                             prompt_length=0).validate()
                tok = LabelsOnlyTokenizer()
                collate = Collator(tok, cfg)
                model = TimeSeriesModel(tiny_base(), cfg, 3, range(6, 32)).train()
                calls = self.track_encoder(model)
                for task, samples in data.items():
                    batch = collate(samples)
                    model.zero_grad(set_to_none=True)
                    with training_autocast(cpu, cfg.train_precision):
                        out = model(batch)
                    self.assertEqual("predictions" in out, task == "cmapss-full")
                    out["loss"].backward()
                    self.assertTrue(torch.isfinite(model.ts_projection.weight.grad).all())
                self.assertEqual(calls, list(TASKS))
                calls.clear()
                evaluate(model, data, collate, tok, classes, cfg, cpu)
                # Classification uses a second encoder pass for free generation.
                self.assertEqual(calls, ["cwru-v4", "cwru-v4", "cmapss-full", "tep-v4", "tep-v4"])

    def test_dpcc_train_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, train = fixture(Path(tmp))
            cfg = replace(cfg, prompt_length=0).validate()
            model = TimeSeriesModel(tiny_base(), cfg, 3, range(6, 32))
            calls = self.track_encoder(model)
            dpcc = DPCC(model, cfg.tasks)
            DPCCReferences(cfg, train).refresh(dpcc, model, Collator(LabelsOnlyTokenizer(), cfg), torch.device("cpu"))
            self.assertEqual(calls, ["cwru-v4"] * 3 + ["cmapss-full", "tep-v4"])
            self.assertEqual(list(dpcc.diagnostics()["reference_counts"].values()), [1] * 5)
