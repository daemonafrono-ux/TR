"""CPU routing algebra, initialization, isolation and tiny T5 compatibility."""

import copy
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration

from trcore import engine
from trcore.adapters import Execution, TRAdapter, TRGroup
from trcore.config import COMPUTE_MODES, METHODS, Config, parse_config
from trcore.layer_routing import LAYER_ROUTING_MODES, build_layer_router, export_routing_diagnostics
from trcore.model import TimeSeriesModel
from test_adapters import batch, tiny_base


class LegacySharedGroup(nn.Module):
    """Pre-routing shared TR, kept independent to detect default-path regressions."""

    def __init__(self, layers, inputs, outputs, rank, tasks=(), **kwargs):
        super().__init__()
        assert not tasks and kwargs.get("layer_routing", "none") == "none"
        self.layers, self.inputs, self.outputs, self.rank = layers, inputs, outputs, rank
        std = (2.0 / inputs) ** (1.0 / 3.0) / math.sqrt(rank)
        self.g_layer = nn.Parameter(torch.randn(rank, layers, rank) * std)
        self.g_in = nn.Parameter(torch.randn(rank, inputs, rank) * std)
        self.g_out = nn.Parameter(torch.randn(rank, outputs, rank) * std)
        nn.init.zeros_(self.g_out)
        self.task_layers = None

    def layer_core(self, task=None):
        return self.g_layer

    def layer_slice(self, index, task=None):
        return self.g_layer[:, index, :]

    def weight(self, index, task=None):
        return torch.einsum("ab,bic,coa->io", self.g_layer[:, index, :], self.g_in, self.g_out)

    def factors(self, index, task=None):
        u = torch.einsum("ab,bic->iac", self.g_layer[:, index, :], self.g_in)
        return u.reshape(self.inputs, self.rank**2), self.output_factor()

    def output_factor(self):
        return self.g_out.permute(2, 0, 1).reshape(self.rank**2, self.outputs)


class RoutingConfigTests(unittest.TestCase):
    def test_defaults_cli_and_old_configs(self):
        old = Config().to_dict()
        for key in ("layer_routing", "routing_bank_size", "routing_temperature"):
            del old[key]
        restored = Config(**json.loads(json.dumps(old))).validate()
        self.assertEqual((restored.layer_routing, restored.routing_bank_size, restored.routing_temperature),
                         ("none", 0, 1.0))
        self.assertEqual(parse_config([])[0].layer_routing, "none")
        for mode in LAYER_ROUTING_MODES:
            config, dry = parse_config(["--layer-routing", mode, "--routing-bank-size", "8",
                                       "--routing-temperature", "0.7", "--compute", "uv", "--dry-run"])
            self.assertEqual((config.layer_routing, config.routing_bank_size, config.routing_temperature), (mode, 8, 0.7))
            self.assertTrue(dry)

    def test_invalid_configs(self):
        for mode in LAYER_ROUTING_MODES[1:]:
            for method in METHODS:
                if method != "matrix_tr":
                    with self.subTest(mode=mode, method=method), self.assertRaises(ValueError):
                        Config(method=method, layer_routing=mode).validate()
            with self.assertRaises(ValueError):
                Config(layer_routing=mode, task_layer_cores=True).validate()
        for value in (-1, 1.5, True, "8"):
            with self.subTest(bank_size=value), self.assertRaises(ValueError):
                Config(routing_bank_size=value).validate()
        for value in (0, -1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(temperature=value), self.assertRaises(ValueError):
                Config(routing_temperature=value).validate()
        with self.assertRaises(ValueError):
            Config(layer_routing="unknown").validate()

    def test_full_t5_base_parameter_counts(self):
        cases = (("shared_private", 0, 453697), ("core_bank", 0, 452545), ("core_bank", 8, 447233))
        for mode, bank_size, expected in cases:
            with self.subTest(mode=mode, bank_size=bank_size), torch.device("meta"):
                model = TimeSeriesModel(T5ForConditionalGeneration(T5Config(
                    d_model=768, d_kv=64, num_heads=12, d_ff=3072,
                    num_layers=12, num_decoder_layers=12)), Config(
                        layer_routing=mode, routing_bank_size=bank_size), 28)
            self.assertEqual(model.parameter_report()["trainable"], expected)
            self.assertEqual(model.adapter_report["site_count"], 192)
            self.assertEqual(model.adapter_report["layer_routing"], mode)
            self.assertEqual(model.adapter_report["routing_bank_size"], bank_size)
            self.assertEqual(model.adapter_report["routing_temperature"], 1.0)
            if mode == "core_bank" and bank_size == 8:
                # 12 attention groups at L=12 and 2 FFN groups at L=24; common heads included.
                self.assertEqual(expected, 443905 - 192 * 4**2 + 14 * 8 * 4**2 + 3 * 192 * 8)


class RoutingCompatibilityTests(unittest.TestCase):
    def test_none_matches_pre_routing_rng_names_state_outputs_and_gradients(self):
        for mode in COMPUTE_MODES:
            with self.subTest(compute=mode):
                models, rngs = [], []
                for group_type in (LegacySharedGroup, TRGroup):
                    torch.manual_seed(71)
                    with patch("trcore.adapters.TRGroup", group_type):
                        model = TimeSeriesModel(tiny_base(), Config(compute=mode, adapter_dropout=0.2), 3)
                    rngs.append(torch.get_rng_state())
                    models.append(model)
                torch.testing.assert_close(*rngs, atol=0, rtol=0)
                legacy, current = models
                self.assertEqual(legacy.parameter_report(), current.parameter_report())
                self.assertEqual(list(legacy.state_dict()), list(current.state_dict()))
                for name, value in legacy.state_dict().items():
                    torch.testing.assert_close(value, current.state_dict()[name], atol=0, rtol=0)
                self.assertTrue(all(g.layer_router is None for g in current.base.tr_groups.values()))
                self.assertIsNone(export_routing_diagnostics(current))
                # Nonzero adapters make this a meaningful backward comparison.
                for name, group in legacy.base.tr_groups.items():
                    with torch.no_grad():
                        nn.init.normal_(group.g_out, std=0.02)
                        current.base.tr_groups[name].g_out.copy_(group.g_out)
                for task in ("cwru", "cmapss", "psm"):
                    data = batch(task)
                    results, grads, forward_rngs = [], [], []
                    for model in models:
                        model.zero_grad(set_to_none=True)
                        torch.manual_seed(123)
                        results.append(model(data))
                        results[-1]["loss"].backward()
                        grads.append({n: p.grad for n, p in model.named_parameters() if p.requires_grad})
                        forward_rngs.append(torch.get_rng_state())
                    torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)
                    torch.testing.assert_close(grads[0], grads[1], atol=0, rtol=0)
                    torch.testing.assert_close(*forward_rngs, atol=0, rtol=0)
                current.load_trainable_state(legacy.trainable_state())
                torch.testing.assert_close(current.trainable_state(), legacy.trainable_state(), atol=0, rtol=0)

    def test_router_initialization_preserves_rng_and_shared_input_output_cores(self):
        for mode, bank_size in (("shared_private", 0), ("core_bank", 0), ("core_bank", 1),
                                ("core_bank", 2), ("core_bank", 99)):
            torch.manual_seed(12)
            baseline = TRGroup(5, 7, 9, 2)
            rng = torch.get_rng_state()
            torch.manual_seed(12)
            group = TRGroup(5, 7, 9, 2, ("cwru", "psm"), layer_routing=mode, routing_bank_size=bank_size)
            torch.testing.assert_close(rng, torch.get_rng_state(), atol=0, rtol=0)
            for name in ("g_in", "g_out"):
                torch.testing.assert_close(getattr(baseline, name), getattr(group, name), atol=0, rtol=0)
            router = group.layer_router
            if mode == "shared_private":
                torch.testing.assert_close(group.g_layer, baseline.g_layer, atol=0, rtol=0)
                for task in ("cwru", "psm"):
                    self.assertEqual(torch.count_nonzero(router.delta_layers[task]).item(), 0)
                    self.assertEqual(torch.count_nonzero(router.gate_logits[task]).item(), 0)
                    self.assertEqual(router.diagnostics()["gates"][task], [0.5] * 5)
                with torch.no_grad():
                    nn.init.normal_(baseline.g_out)
                    group.g_out.copy_(baseline.g_out)
                for index in range(5):
                    for task in ("cwru", "psm"):
                        torch.testing.assert_close(group.weight(index, task), baseline.weight(index), atol=0, rtol=0)
            else:
                self.assertIsNone(group.g_layer)
                self.assertNotIn("g_layer", group.state_dict())
                k = min(bank_size, 5) if bank_size else 5
                torch.testing.assert_close(router.bank, baseline.g_layer[:, :k, :], atol=0, rtol=0)


class RoutingAlgebraTests(unittest.TestCase):
    def test_all_modes_outputs_input_and_all_parameter_gradients(self):
        for routing, bank_size in (("shared_private", 0), ("core_bank", 0), ("core_bank", 2), ("core_bank", 1)):
            torch.manual_seed(90)
            initial = TRGroup(4, 5, 7, 2, ("cwru", "psm", "cmapss"),
                              layer_routing=routing, routing_bank_size=bank_size, routing_temperature=0.7).double()
            nn.init.normal_(initial.g_out)
            # Exercise task-conditioned, nonzero gates and nontrivial routing derivatives.
            for p in initial.layer_router.parameters():
                if p.ndim != 3 or routing == "shared_private":
                    nn.init.normal_(p, std=0.2)
            x = torch.randn(2, 4, 5, dtype=torch.double)
            references = {}
            for mode in COMPUTE_MODES:
                for cross_tag in (None, "cross.k"):
                    group = copy.deepcopy(initial)
                    execution = Execution(mode)
                    adapters = [TRAdapter(group, "g", i, execution, p=0.2, cross_tag=cross_tag) for i in range(4)]
                    for task in ("cwru", "psm", "cmapss"):
                        with self.subTest(routing=routing, bank_size=bank_size, compute=mode, task=task, tag=cross_tag):
                            for index in range(4):
                                torch.testing.assert_close(group.layer_slice(index, task), group.layer_core(task)[:, index, :],
                                                           atol=1e-9, rtol=1e-9)
                            group.zero_grad(set_to_none=True)
                            z = x.clone().requires_grad_()
                            # p=0 for independent sites; shared dropout also tests ICR reuse.
                            for adapter in adapters:
                                adapter.p = 0.2 if cross_tag else 0
                            torch.manual_seed(123)
                            with execution.scope(task):
                                y = sum((i + 1) * adapter(z) for i, adapter in enumerate(adapters))
                            y.square().sum().backward()
                            values = {"output": y.detach(), "input_grad": z.grad,
                                      **{name: p.grad for name, p in group.named_parameters()}}
                            key = (task, cross_tag)
                            if key not in references:
                                references[key] = {name: v.detach().clone() if v is not None else None
                                                   for name, v in values.items()}
                            else:
                                torch.testing.assert_close(values, references[key], atol=1e-9, rtol=1e-9)
                            self.assertFalse(execution.cache)
                            self.assertIsNone(execution.task)
                            if mode == "icr_uv" and cross_tag:
                                self.assertEqual(execution.builds["input_contraction"], 1)

    def test_shared_private_step_zero_gradient_and_optimizer_isolation(self):
        torch.manual_seed(3)
        group = TRGroup(4, 5, 7, 2, ("cwru", "psm", "cmapss"), layer_routing="shared_private").double()
        router = group.layer_router
        # Zero g_out delays core gradients; the first optimizer update opens the path.
        execution = Execution("uv")
        adapter = TRAdapter(group, "g", 1, execution, p=0)
        with execution.scope("cwru"):
            adapter(torch.randn(2, 5, dtype=torch.double)).sum().backward()
        torch.testing.assert_close(router.delta_layers["cwru"].grad, torch.zeros_like(router.delta_layers["cwru"]))
        optimizer = torch.optim.AdamW(group.parameters(), lr=0.01, weight_decay=0.1)
        optimizer.step()
        for task in ("cwru", "psm", "cmapss"):
            for nonzero_delta in (False, True):
                group.zero_grad(set_to_none=True)
                with torch.no_grad():
                    router.delta_layers[task].fill_(0.2 if nonzero_delta else 0)
                before = {n: p.detach().clone() for n, p in router.named_parameters() if not n.endswith("." + task)}
                with execution.scope(task):
                    sum(group.weight(i, task).square().sum() for i in range(4)).backward()
                self.assertGreater(group.g_layer.grad.abs().sum().item(), 0)
                self.assertGreater(router.delta_layers[task].grad.abs().sum().item(), 0)
                gate_grad = router.gate_logits[task].grad
                self.assertIsNotNone(gate_grad)
                if nonzero_delta:
                    self.assertTrue(torch.all(gate_grad != 0))
                else:
                    torch.testing.assert_close(gate_grad, torch.zeros_like(gate_grad), atol=0, rtol=0)
                for name, p in router.named_parameters():
                    if name in before:
                        self.assertIsNone(p.grad)
                optimizer.step()  # Includes inactive tasks with existing Adam moments.
                for name, p in router.named_parameters():
                    if name in before:
                        torch.testing.assert_close(p, before[name], atol=0, rtol=0)

    def test_core_bank_anchors_gradients_and_optimizer_isolation(self):
        for bank_size in (0, 1, 2, 3, 99):
            torch.manual_seed(9)
            group = TRGroup(5, 5, 7, 2, ("cwru", "psm", "cmapss"), layer_routing="core_bank",
                            routing_bank_size=bank_size, routing_temperature=0.7).double()
            router, tasks = group.layer_router, ("cwru", "psm", "cmapss")
            k = router.bank_size
            for task in tasks:
                torch.testing.assert_close(router.weights(task), router.weights(tasks[0]), atol=0, rtol=0)
                weights = router.weights(task)
                expected = torch.full_like(weights, 1.0 if k == 1 else 0.5 / (k - 1))
                if k > 1:
                    for layer in range(5):
                        anchor = layer if k == 5 else layer * k // 5
                        expected[layer, anchor] = 0.5
                # The specified log/softmax initialization has ordinary float rounding.
                torch.testing.assert_close(weights, expected, atol=1e-7, rtol=1e-7)
                self.assertTrue(torch.all(weights > 0))
            nn.init.normal_(group.g_out)
            optimizer = torch.optim.AdamW(group.parameters(), lr=0.01, weight_decay=0.1)
            for task in tasks:
                group.zero_grad(set_to_none=True)
                before = {other: logits.detach().clone() for other, logits in router.route_logits.items() if other != task}
                # One layer alone must send gradient to every bank prototype.
                group.weight(2, task).square().sum().backward()
                self.assertTrue(torch.all(router.bank.grad.abs().sum(dim=(0, 2)) > 0))
                self.assertIsNotNone(router.route_logits[task].grad)
                if k > 1:
                    self.assertGreater(router.route_logits[task].grad.abs().sum().item(), 0)
                for other in before:
                    self.assertIsNone(router.route_logits[other].grad)
                optimizer.step()
                for other, previous in before.items():
                    torch.testing.assert_close(router.route_logits[other], previous, atol=0, rtol=0)

    def test_unknown_task_errors_clear_execution_even_after_cache_build(self):
        for routing in LAYER_ROUTING_MODES[1:]:
            for mode in COMPUTE_MODES:
                group = TRGroup(3, 5, 7, 2, ("cwru",), layer_routing=routing)
                execution = Execution(mode)
                adapter = TRAdapter(group, "g", 1, execution, p=0, cross_tag="cross.k")
                for task in (None, "unknown"):
                    with self.subTest(routing=routing, compute=mode, task=task):
                        with self.assertRaises(ValueError), execution.scope(task):
                            execution.cached(("sentinel",), lambda: torch.ones(1))
                            adapter(torch.randn(2, 5))
                        self.assertIsNone(execution.task)
                        self.assertFalse(execution.cache)
                        self.assertFalse(execution.active)
                        with self.assertRaises(ValueError):
                            group.layer_core(task)
                        with self.assertRaises(ValueError):
                            group.layer_slice(1, task)

    def test_factory_contract(self):
        core = torch.randn(2, 3, 2)
        self.assertEqual(build_layer_router("none", core, 3, 2, ()), (None, True))
        for mode, keep in (("shared_private", True), ("core_bank", False)):
            router, actual = build_layer_router(mode, core, 3, 2, ("cwru",))
            self.assertEqual(actual, keep)
            self.assertEqual(tuple(router.layer_core(core, "cwru").shape), (2, 3, 2))
            json.dumps(router.diagnostics(), allow_nan=False)
        for mode, tasks, size, temp in (("bad", ("cwru",), 0, 1), ("core_bank", (), 0, 1),
                                        ("core_bank", ("cwru",), -1, 1), ("core_bank", ("cwru",), 0, 0)):
            with self.assertRaises(ValueError):
                build_layer_router(mode, core, 3, 2, tasks, size, temp)


class RoutingModelTests(unittest.TestCase):
    def test_diagnostics_follow_best_checkpoint_restore_and_final_test(self):
        for routing in LAYER_ROUTING_MODES:
            cfg = Config(layer_routing=routing, tasks=("cwru",), output_mode="text", device="cpu",
                         epochs=2, early_stopping=False, batch_size=2, adapter_dropout=0)
            model = TimeSeriesModel(tiny_base(), cfg, 3)
            sets = {split: {"cwru": [0, 1, 2, 3]} for split in ("train", "validation", "test")}
            calls = []
            with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
                run = Path(temporary)

                def evaluate(current, datasets, *args, **kwargs):
                    final = datasets is sets["test"]
                    calls.append("test" if final else "validation")
                    if final:
                        best = torch.load(run / "checkpoints/checkpoint-2.pt", weights_only=True)
                        torch.testing.assert_close(current.trainable_state(), best["parameters"], atol=0, rtol=0)
                    return {"cwru": {"f1": 0.9 if len(calls) == 1 else 0.1}}

                def export(current):
                    self.assertEqual(calls[-1], "test")
                    calls.append("diagnostics")
                    return export_routing_diagnostics(current)

                with patch.object(engine, "load_data", return_value=(sets, {}, {}, 3)), \
                        patch.object(engine, "load_model", return_value=(model, None)), \
                        patch.object(engine, "model_fingerprint", return_value={}), \
                        patch.object(engine, "Collator", return_value=lambda rows: batch("cwru")), \
                        patch.object(engine, "evaluate", side_effect=evaluate), \
                        patch.object(engine, "export_routing_diagnostics", side_effect=export):
                    engine.train(cfg, run)
                if routing == "none":
                    self.assertEqual(calls, ["validation", "validation", "test"])
                    self.assertFalse((run / "routing_weights.json").exists())
                else:
                    self.assertEqual(calls, ["validation", "validation", "test", "diagnostics"])
                    self.assertEqual(json.loads((run / "routing_weights.json").read_text()),
                                     export_routing_diagnostics(model))

    def test_snapshot_includes_router(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            engine.snapshot(run)
            hashes = json.loads((run / "source_hashes.json").read_text())
            self.assertIn("trcore/layer_routing.py", hashes)
            self.assertEqual((run / "code/trcore/layer_routing.py").read_bytes(),
                             (engine.ROOT / "trcore/layer_routing.py").read_bytes())

    def test_tiny_t5_tasks_generation_checkpoint_and_diagnostics(self):
        for routing in LAYER_ROUTING_MODES[1:]:
            for mode in COMPUTE_MODES:
                with self.subTest(routing=routing, compute=mode):
                    cfg = Config(layer_routing=routing, compute=mode, adapter_dropout=0, routing_bank_size=1)
                    model = TimeSeriesModel(tiny_base(), cfg, 3)
                    for group in model.base.tr_groups.values():
                        nn.init.normal_(group.g_out, std=0.01)
                    for task in cfg.tasks:
                        model.zero_grad(set_to_none=True)
                        output = model(batch(task))
                        self.assertIn("predictions" if task == "cmapss" else "logits", output)
                        self.assertTrue(torch.isfinite(output["loss"]))
                        output["loss"].backward()
                        self.assertIsNotNone(model.ts_projection.weight.grad)
                        if task == "cmapss":
                            self.assertIsNotNone(model.regression_head.weight.grad)
                        for group in model.base.tr_groups.values():
                            router = group.layer_router
                            parameters = router.delta_layers if routing == "shared_private" else router.route_logits
                            self.assertIsNotNone(parameters[task].grad)
                            for other, p in parameters.items():
                                if other != task:
                                    self.assertIsNone(p.grad)
                        for p in model.parameters():
                            if not p.requires_grad:
                                self.assertIsNone(p.grad)
                    state = model.trainable_state()
                    rebuilt = copy.deepcopy(model)
                    with torch.no_grad():
                        for p in rebuilt.parameters():
                            if p.requires_grad:
                                p.add_(1)
                    rebuilt.load_trainable_state(state)
                    torch.testing.assert_close(state, rebuilt.trainable_state(), atol=0, rtol=0)
                    model.eval()
                    rebuilt.eval()
                    model.base.generation_config.min_length = 4
                    for task in cfg.tasks:
                        data = batch(task)
                        torch.testing.assert_close(model(data), rebuilt(data), atol=0, rtol=0)
                        # Real T5 generation requests and receives decoder KV cache.
                        with patch.object(model.base.decoder, "forward", wraps=model.base.decoder.forward) as decode:
                            tokens = model.generate(data)
                            self.assertTrue(all(call.kwargs["use_cache"] for call in decode.call_args_list))
                            self.assertTrue(any(call.kwargs.get("past_key_values") is not None
                                                for call in decode.call_args_list[1:]))
                        self.assertEqual(tokens.shape[0], 2)
                        self.assertFalse(model.execution.cache)
                        self.assertIsNone(model.execution.task)
                    diagnostics = export_routing_diagnostics(model)
                    self.assertEqual(set(diagnostics), set(model.base.tr_groups))
                    self.assertTrue(all(value["mode"] == routing for value in diagnostics.values()))
                    self.assertEqual(json.loads(json.dumps(diagnostics, allow_nan=False)), diagnostics)


if __name__ == "__main__":
    unittest.main()
