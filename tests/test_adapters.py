"""CPU-only algebra, gradient and tiny T5 integration tests; no experiments."""

import copy
import unittest

import torch
from transformers import T5Config, T5ForConditionalGeneration

from trcore.adapters import Execution, TRAdapter, TRGroup
from trcore.config import Config
from trcore.model import TimeSeriesModel

torch.set_num_threads(1)


def tiny_base():
    return T5ForConditionalGeneration(T5Config(
        vocab_size=32, d_model=16, d_ff=32, d_kv=8, num_layers=2, num_decoder_layers=2,
        num_heads=2, dropout_rate=0.0, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))


def batch(task="cwru"):
    return {"task": task, "series": torch.randn(2, 4, 3), "input_ids": torch.tensor([[2, 3, 1], [2, 3, 1]]),
            "attention_mask": torch.ones(2, 3, dtype=torch.long),
            "decoder_input_ids": torch.tensor([[0, 4, 1], [0, 5, 1]]),
            "labels": torch.tensor([[4, 1, -100], [5, 1, -100]]), "targets": torch.tensor([20.0, 70.0])}


class AlgebraTests(unittest.TestCase):
    def test_all_paths_outputs_and_all_gradients(self):
        torch.manual_seed(4)
        original = TRGroup(3, 5, 7, 2).double()
        torch.nn.init.normal_(original.g_out)
        x = torch.randn(2, 4, 5, dtype=torch.double)
        reference = None
        for mode in ("dense", "uv", "grouped_uv", "icr_uv", "direct"):
            group = copy.deepcopy(original)
            inputs = x.clone().requires_grad_()
            execution = Execution(mode)
            adapters = [TRAdapter(group, "g", i, execution, p=0.2, cross_tag="cross.k") for i in range(3)]
            torch.manual_seed(123)
            with execution.scope():
                y = sum((i + 1) * adapter(inputs) for i, adapter in enumerate(adapters))
            self.assertEqual(execution.cache, {})
            y.square().sum().backward()
            values = [y, inputs.grad] + [p.grad for p in group.parameters()]
            self.assertTrue(all(v is not None for v in values))
            if reference is None:
                reference = [v.detach().clone() for v in values]
            else:
                for actual, expected in zip(values, reference):
                    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
            if mode == "icr_uv":
                self.assertEqual(execution.builds["input_contraction"], 1)

    def test_scope_drops_cache_on_error(self):
        execution = Execution()
        with self.assertRaisesRegex(RuntimeError, "test"):
            with execution.scope():
                execution.cached(("a",), lambda: torch.ones(3))
                raise RuntimeError("test")
        self.assertFalse(execution.active)
        self.assertFalse(execution.cache)

    def test_icr_does_not_reuse_different_inputs(self):
        group = TRGroup(2, 5, 5, 2)
        execution = Execution("icr_uv")
        adapter = TRAdapter(group, "g", 0, execution, cross_tag="cross.k")
        with execution.scope():
            adapter(torch.randn(2, 5))
            adapter(torch.randn(2, 5))
        self.assertEqual(execution.builds["input_contraction"], 2)

    def test_block_icr_rejected(self):
        with self.assertRaisesRegex(ValueError, "block inputs differ"):
            Config(method="block_tr", compute="icr_uv").validate()


class ModelTests(unittest.TestCase):
    def test_full_t5_base_parameter_counts_without_allocating_weights(self):
        settings = T5Config(vocab_size=32128, d_model=768, d_kv=64, d_ff=3072,
                            num_layers=12, num_decoder_layers=12, num_heads=12,
                            decoder_start_token_id=0)
        cases = [("lora16", "ffn_cross", "separate", 6511105),
                 ("lora1", "ffn_cross", "separate", 428545),
                 ("matrix_tr", "separate", "separate", 566785),
                 ("matrix_tr", "ffn_cross", "separate", 443905),
                 ("matrix_tr", "self_attn_cross", "separate", 345601),
                 ("matrix_tr", "attn_cross", "separate", 247297),
                 ("block_tr", "ffn_cross", "separate", 72577),
                 ("block_tr", "ffn_cross", "block_cross", 48001),
                 ("sublayer_tr", "ffn_cross", "separate", 146881)]
        for method, sharing, block, expected in cases:
            with torch.device("meta"):
                model = TimeSeriesModel(T5ForConditionalGeneration(settings),
                                        Config(method=method, sharing=sharing, block_sharing=block), 28)
            self.assertEqual(model.parameter_report()["trainable"], expected)

    def test_group_membership(self):
        for sharing, count in (("separate", 16), ("ffn_cross", 14), ("self_attn_cross", 10), ("attn_cross", 6)):
            model = TimeSeriesModel(tiny_base(), Config(sharing=sharing), 3)
            report = model.adapter_report
            self.assertEqual(len(report["groups"]), count)
            self.assertEqual(report["site_count"], 32)
            names = [entry["module"] for group in report["groups"] for entry in group["members"]]
            self.assertEqual(len(names), len(set(names)))
            if sharing == "attn_cross":
                q = next(g for g in report["groups"] if g["name"] == "attn__q")
                self.assertEqual([e["module"].split(".")[0] for e in q["members"]], ["encoder"] * 2 + ["decoder"] * 4)

    def test_t5_output_and_gradient_equivalence(self):
        for method, sharing in (("matrix_tr", "ffn_cross"), ("matrix_tr", "attn_cross"), ("block_tr", "ffn_cross"), ("sublayer_tr", "ffn_cross")):
            torch.manual_seed(10)
            common = batch()
            reference_model = TimeSeriesModel(tiny_base(), Config(method=method, sharing=sharing, compute="dense", adapter_dropout=0.0, tr_rank=2), 3).double()
            common["series"] = common["series"].double()
            for group in reference_model.base.tr_groups.values():
                torch.nn.init.normal_(group.g_out, std=0.1)
            state = copy.deepcopy(reference_model.state_dict())
            reference = None
            modes = ("dense", "uv", "direct", "grouped_uv", "icr_uv") if method == "matrix_tr" else ("dense", "uv", "direct", "grouped_uv")
            for mode in modes:
                model = TimeSeriesModel(tiny_base(), Config(method=method, sharing=sharing, compute=mode, adapter_dropout=0.0, tr_rank=2), 3).double()
                model.load_state_dict(state, strict=True)
                result = model(common)
                result["loss"].backward()
                grads = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
                # Regression head is inactive on the CWRU batch.
                values = {k: v for k, v in grads.items() if not k.startswith("regression_head")}
                self.assertTrue(all(v is not None for v in values.values()))
                if reference is None:
                    reference = {"logits": result["logits"].detach(), **{k: v.detach() for k, v in values.items()}}
                else:
                    torch.testing.assert_close(result["logits"], reference["logits"], atol=1e-9, rtol=1e-8)
                    for name, grad in values.items():
                        torch.testing.assert_close(grad, reference[name], atol=1e-9, rtol=1e-8)
                self.assertFalse(model.execution.cache)

    def test_freezing_hybrid_generation_and_checkpoint(self):
        for method in ("lora16", "lora1", "matrix_tr", "block_tr", "sublayer_tr"):
            for sharing in (("separate", "block_cross") if method == "block_tr" else ("separate",)):
                cfg = Config(method=method, block_sharing=sharing, adapter_dropout=0.0)
                model = TimeSeriesModel(tiny_base(), cfg, 3)
                numeric = model(batch("cmapss"))
                self.assertEqual(tuple(numeric["predictions"].shape), (2,))
                numeric["loss"].backward()
                self.assertIsNotNone(model.ts_projection.weight.grad)
                self.assertIsNotNone(model.regression_head.weight.grad)
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        self.assertIsNone(p.grad, name)
                state = model.trainable_state()
                rebuilt = TimeSeriesModel(tiny_base(), cfg, 3)
                rebuilt.load_trainable_state(state)
                self.assertEqual(state.keys(), rebuilt.trainable_state().keys())
                model.eval()
                tokens = model.generate(batch())
                self.assertEqual(tokens.shape[0], 2)
                self.assertFalse(model.execution.cache)

    def test_common_heads_identical_across_methods(self):
        models = [TimeSeriesModel(tiny_base(), Config(method=method), 3) for method in ("lora16", "matrix_tr", "block_tr")]
        for other in models[1:]:
            torch.testing.assert_close(models[0].ts_projection.weight, other.ts_projection.weight, rtol=0, atol=0)
            torch.testing.assert_close(models[0].regression_head.weight, other.regression_head.weight, rtol=0, atol=0)

    def test_icr_training_shared_dropout_integration(self):
        torch.manual_seed(14)
        data = batch("cmapss")
        reference = TimeSeriesModel(tiny_base(), Config(compute="uv", tr_rank=2, adapter_dropout=0.2), 3)
        for group in reference.base.tr_groups.values():
            torch.nn.init.normal_(group.g_out, std=0.02)
        icr = TimeSeriesModel(tiny_base(), Config(compute="icr_uv", tr_rank=2, adapter_dropout=0.2), 3)
        icr.load_state_dict(reference.state_dict())
        results = []
        for model in (reference, icr):
            torch.manual_seed(99)
            output = model(data)
            output["loss"].backward()
            results.append((output, {n: p.grad for n, p in model.named_parameters() if p.requires_grad}))
        torch.testing.assert_close(results[0][0]["predictions"], results[1][0]["predictions"], rtol=1e-5, atol=1e-5)
        for name, grad in results[0][1].items():
            torch.testing.assert_close(grad, results[1][1][name], rtol=1e-4, atol=1e-6)
        self.assertEqual(icr.execution.builds["input_contraction"], 2)
        self.assertEqual(icr.execution.builds["drop"], 2)

    def test_zero_adapter_is_identity(self):
        for method in ("matrix_tr", "block_tr", "sublayer_tr"):
            base = tiny_base().eval()
            reference = copy.deepcopy(base)
            model = TimeSeriesModel(base, Config(method=method, adapter_dropout=0), 3).eval()
            data = batch()
            embeddings, mask = model.embeddings(data)
            expected = reference(inputs_embeds=embeddings, attention_mask=mask,
                                 decoder_input_ids=data["decoder_input_ids"], labels=data["labels"])
            actual = model(data)
            torch.testing.assert_close(actual["logits"], expected.logits, atol=0, rtol=0)

    def test_sublayer_sites_and_residual_input(self):
        model = TimeSeriesModel(tiny_base(), Config(method="sublayer_tr", adapter_dropout=0), 3).eval()
        self.assertEqual(model.adapter_report["site_count"], 10)
        groups = model.base.tr_groups
        self.assertEqual(len(groups), 5)
        for stack, roles in (("encoder", ("self_attn", "ffn")), ("decoder", ("self_attn", "cross_attn", "ffn"))):
            for i, block in enumerate(getattr(model.base, stack).block):
                for layer, role in zip(block.layer, roles, strict=True):
                    self.assertIs(layer.adapter.group, groups[f"{stack}__{role}"])
                    self.assertEqual(layer.adapter.index, i)
        x = torch.randn(2, 4, 16)
        with model.execution.scope():
            for layer in model.base.encoder.block[0].layer:
                torch.nn.init.normal_(layer.adapter.group.g_out)
                base, out, delta = layer.base(x), layer(x), layer.adapter(x)
                self.assertGreater(delta.abs().max().item(), 0)
                if isinstance(base, tuple):
                    torch.testing.assert_close(out[1:], base[1:])
                    base, out = base[0], out[0]
                torch.testing.assert_close(out, base + delta)


if __name__ == "__main__":
    unittest.main()
