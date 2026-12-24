"""CPU-only coverage of the Batch 016 BF16 training path."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_adapters import tiny_base
from test_teacher import TinyTokenizer
from trcore import engine
from trcore.adapters import TRAdapter
from trcore.config import Config, parse_config
from trcore.data import Collator
from trcore.model import TimeSeriesModel, numeric_rul_output


class AmpTests(unittest.TestCase):
    def test_legacy_config_and_cuda_guard(self):
        legacy, _ = parse_config([])
        self.assertNotIn("train_precision", legacy.to_dict())
        self.assertEqual(Config(**legacy.to_dict()).train_precision, "fp32")
        self.assertEqual(legacy.prompt_length, 128)
        self.assertEqual(engine.device_info(torch.device("cpu"))["precision"], "float32")
        with self.assertRaisesRegex(ValueError, "train_precision"):
            Config(train_precision="fp16").validate()
        with patch.object(torch.cuda, "is_bf16_supported", return_value=False) as supported:
            with self.assertRaisesRegex(RuntimeError, "native CUDA BF16"):
                engine.training_autocast(torch.device("cuda:0"), "bf16")
            supported.assert_called_once_with(including_emulation=False)

    def test_no_bf16_prompt_truncation(self):
        def tokenizer(text, *, max_length, truncation, **kwargs):
            length = max_length if truncation else max(17, max_length)
            return {"input_ids": torch.zeros(1, length, dtype=torch.long)}

        cfg = Config(tasks=("tep-v4",), prompt_length=16)
        self.assertEqual(Collator(tokenizer, cfg).prompts["tep-v4"]["input_ids"].size(1), 16)
        cfg.train_precision = "bf16"
        with self.assertRaisesRegex(ValueError, "tep-v4 prompt needs 17"):
            Collator(tokenizer, cfg)
        cfg.prompt_length = 24
        self.assertEqual(Collator(tokenizer, cfg).prompts["tep-v4"]["input_ids"].size(1), 24)

    def test_numeric_expectation_and_shared_private_cores_stay_fp32(self):
        cfg = Config(tasks=("cmapss-full",), train_precision="bf16", compute="grouped_uv",
                     layer_routing="shared_private", ffn_closure_code="stack_sign")
        model = TimeSeriesModel(tiny_base(), cfg, 3)
        group = model.base.tr_groups["ffn__wo"]
        adapter = TRAdapter(group, "ffn__wo", 0, model.execution, p=0)
        logits = torch.linspace(-1, 1, 26, dtype=torch.bfloat16)[None]
        targets = torch.tensor([36.])
        values = torch.arange(26, dtype=torch.float32) * 5
        with engine.training_autocast(torch.device("cpu"), "bf16"), model.execution.scope("cmapss-full"):
            self.assertEqual(group.layer_core("cmapss-full").dtype, torch.float32)
            adapter(torch.randn(1, 4, group.inputs))
            self.assertEqual(model.execution.cache["grouped_u", "ffn__wo"].dtype, torch.bfloat16)
            result = numeric_rul_output(logits, targets, values)
        reference = numeric_rul_output(logits.float(), targets, values)
        torch.testing.assert_close(result, reference, atol=0, rtol=0)

    def test_engine_scopes_autocast_to_profile_and_train_forward(self):
        cfg, _ = parse_config([
            "--train-precision", "bf16", "--prompt-length", "24", "--device", "cpu",
            "--compute", "grouped_uv", "--layer-routing", "shared_private",
            "--tasks", "cmapss-full", "--output-mode", "numeric_expectation",
            "--batch-size", "2", "--sampling", "exhaustive", "--epochs", "1", "--profile-flops"])
        self.assertEqual(cfg.to_dict()["train_precision"], "bf16")
        rows = [{"task": "cmapss-full", "index": i, "target": 20 + 5 * i,
                 "series": np.full((4, 3), i, dtype=np.float32)} for i in range(4)]
        datasets = {split: {"cmapss-full": rows} for split in ("train", "validation", "test")}
        model = TimeSeriesModel(tiny_base(), cfg, 3, range(6, 32))
        forwards, backwards = [], []

        def projection(layer, inputs, output):
            forwards.append((layer.training, torch.is_autocast_enabled("cpu"), output.dtype))

        def gradient(grad):
            backwards.append((torch.is_autocast_enabled("cpu"), grad.dtype))

        model.ts_projection.register_forward_hook(projection)
        model.ts_projection.weight.register_hook(gradient)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                patch.object(engine, "load_data", return_value=(datasets, {}, {}, 3)), \
                patch.object(engine, "load_model", return_value=(model, TinyTokenizer())), \
                patch.object(engine, "model_fingerprint", return_value={}), \
                patch.object(engine, "dependency_info", return_value={}):
            run = Path(folder)
            engine.train(cfg, run)
            info = json.loads((run / "device.json").read_text())
            self.assertEqual(info["precision"], "bf16_mixed")
            self.assertEqual(info["eval_precision"], "fp32")
            state = torch.load(next((run / "checkpoints").glob("*.pt")), weights_only=True)
            self.assertTrue(all(t.dtype == torch.float32 for t in state["parameters"].values()))
        # Profile, two train steps, validation, test.
        self.assertEqual(forwards, [(True, True, torch.bfloat16)] * 3 + [(False, False, torch.float32)] * 2)
        self.assertEqual(backwards, [(False, torch.float32)] * 3)
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
