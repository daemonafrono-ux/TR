"""Task-core routing, optimizer isolation, and compatibility with shared TR."""
import copy
import unittest

import torch
from transformers import T5Config, T5ForConditionalGeneration

from trcore.adapters import Execution, TRAdapter, TRGroup
from trcore.config import Config, parse_config
from trcore.model import TimeSeriesModel
from test_adapters import tiny_base, batch


class TaskCoreTests(unittest.TestCase):
    def test_parameter_budget_and_flag(self):
        cfg, _ = parse_config(["--task-layer-cores", "--compute", "grouped_uv"])
        with torch.device("meta"):
            model = TimeSeriesModel(T5ForConditionalGeneration(T5Config(
                d_model=768, d_kv=64, num_heads=12, d_ff=3072,
                num_layers=12, num_decoder_layers=12)), cfg, 28)
        self.assertEqual(model.parameter_report()["trainable"], 450049)
        self.assertEqual(model.adapter_report["site_count"], 192)
        self.assertFalse(Config().task_layer_cores)
        with self.assertRaises(ValueError):
            Config(method="lora1", task_layer_cores=True).validate()

    def test_identical_initialization_rng_and_forward(self):
        models = []
        rngs = []
        for enabled in (False, True):
            torch.manual_seed(71)
            models.append(TimeSeriesModel(tiny_base(), Config(
                task_layer_cores=enabled, compute="grouped_uv", adapter_dropout=0), 3).eval())
            rngs.append(torch.get_rng_state())
        torch.testing.assert_close(*rngs, atol=0, rtol=0)
        shared, routed = models
        for name, group in shared.base.tr_groups.items():
            other = routed.base.tr_groups[name]
            torch.testing.assert_close(group.g_in, other.g_in, atol=0, rtol=0)
            # Check equivalence even with nonzero adapters, not just zero outputs.
            with torch.no_grad():
                torch.nn.init.normal_(group.g_out, std=0.01)
                other.g_out.copy_(group.g_out)
            for core in other.task_layers.values():
                torch.testing.assert_close(core, group.g_layer, atol=0, rtol=0)
        for task in ("cwru", "psm", "cmapss"):
            data = batch(task)
            for key, value in shared(data).items():
                torch.testing.assert_close(value, routed(data)[key], atol=0, rtol=0)

    def test_all_modes_and_inactive_tasks_unchanged(self):
        torch.manual_seed(90)
        initial = TRGroup(3, 5, 7, 2, ("cwru", "psm", "cmapss")).double()
        torch.nn.init.normal_(initial.g_out)
        with torch.no_grad():
            initial.task_layers["psm"].add_(0.4)
        x = torch.randn(2, 4, 5, dtype=torch.double)
        references = {}
        for mode in ("dense", "uv", "direct", "grouped_uv", "icr_uv"):
            group = copy.deepcopy(initial)
            execution = Execution(mode)
            adapter = TRAdapter(group, "g", 1, execution, p=0, cross_tag="cross.k")
            for task in ("cwru", "psm", "cmapss"):
                group.zero_grad(set_to_none=True)
                z = x.clone().requires_grad_()
                with execution.scope(task):
                    y = adapter(z)
                y.square().sum().backward()
                self.assertIsNone(execution.task)
                self.assertFalse(execution.cache)
                for other, core in group.task_layers.items():
                    if other != task:
                        self.assertIsNone(core.grad)
                values = [y, z.grad, group.g_in.grad, group.g_out.grad, group.task_layers[task].grad]
                if task not in references:
                    references[task] = [v.detach().clone() for v in values]
                else:
                    for actual, expected in zip(values, references[task]):
                        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
            before = group.task_layers["cwru"].detach().clone()
            torch.optim.AdamW(group.parameters(), lr=0.01, weight_decay=0.1).step()
            torch.testing.assert_close(before, group.task_layers["cwru"], atol=0, rtol=0)
            with self.assertRaises(ValueError), execution.scope("unknown"):
                adapter(x)
            self.assertIsNone(execution.task)
        self.assertFalse(torch.allclose(references["cwru"][0], references["psm"][0]))

    def test_model_task_gradient_generation_and_checkpoint(self):
        cfg = Config(task_layer_cores=True, compute="grouped_uv", adapter_dropout=0)
        model = TimeSeriesModel(tiny_base(), cfg, 3)
        for g in model.base.tr_groups.values():
            torch.nn.init.normal_(g.g_out, std=0.01)
        for task in ("cwru", "psm", "cmapss"):
            model.zero_grad(set_to_none=True)
            model(batch(task))["loss"].backward()
            for g in model.base.tr_groups.values():
                self.assertIsNotNone(g.task_layers[task].grad)
                for other, core in g.task_layers.items():
                    if other != task:
                        self.assertIsNone(core.grad)
        rebuilt = TimeSeriesModel(tiny_base(), cfg, 3)
        rebuilt.load_trainable_state(model.trainable_state())
        for name, value in model.trainable_state().items():
            torch.testing.assert_close(value, rebuilt.trainable_state()[name], atol=0, rtol=0)
        model.eval()
        for task in ("cwru", "psm"):
            tokens = model.generate(batch(task))
            self.assertEqual(tokens.shape[0], 2)
            self.assertFalse(model.execution.cache)
            self.assertIsNone(model.execution.task)
