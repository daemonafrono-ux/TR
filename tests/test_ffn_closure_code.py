"""Fixed FFN closure signs in the grouped SP-TR4 adapter."""

import unittest

import torch
from transformers import T5Config, T5ForConditionalGeneration

from test_adapters import batch
from trcore.adapters import TRAdapter
from trcore.config import Config, parse_config
from trcore.model import TimeSeriesModel


def settings(code="stack_sign"):
    return Config(tasks=("cwru-v4", "cmapss-full", "tep-v4"), output_mode="numeric_expectation",
                  compute="grouped_uv", layer_routing="shared_private", ffn_closure_code=code,
                  adapter_dropout=0, device="cpu")


def tiny_model(code="stack_sign"):
    # Unequal depths expose any assumption that the midpoint separates stacks.
    cfg = T5Config(vocab_size=32, d_model=16, d_ff=32, d_kv=8, num_heads=2,
                   num_layers=1, num_decoder_layers=2, dropout_rate=0, decoder_start_token_id=0)
    return TimeSeriesModel(T5ForConditionalGeneration(cfg), settings(code), 3, range(6, 32))


class FFNClosureTests(unittest.TestCase):
    def test_cli_and_protocol_guards(self):
        cfg, _ = parse_config(["--layer-routing", "shared_private", "--compute", "grouped_uv",
                               "--ffn-closure-code", "stack_sign"])
        self.assertEqual(cfg.to_dict()["ffn_closure_code"], "stack_sign")
        old = settings("none").to_dict()
        self.assertNotIn("ffn_closure_code", old)
        self.assertEqual(Config(**old).validate().ffn_closure_code, "none")
        for key, value in (("layer_routing", "none"), ("method", "lora1"), ("tr_rank", 3),
                           ("compute", "uv"), ("sharing", "separate"), ("ffn_closure_code", "bad")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Config(**{**settings().to_dict(), key: value}).validate()

    def test_full_parameter_count_and_unchanged_initialization(self):
        with torch.device("meta"):
            cfg = T5Config(d_model=768, d_kv=64, num_heads=12, d_ff=3072, num_layers=12)
            model = TimeSeriesModel(T5ForConditionalGeneration(cfg), settings(), 28, range(26))
        self.assertEqual(model.parameter_report()["trainable"], 452928)
        self.assertEqual(model.adapter_report["site_count"], 192)
        torch.manual_seed(17)
        original = tiny_model("none")
        rng = torch.get_rng_state()
        torch.manual_seed(17)
        coded = tiny_model()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        torch.testing.assert_close(coded.state_dict(), original.state_dict(), rtol=0, atol=0)
        self.assertEqual(coded.parameter_report(), original.parameter_report())
        self.assertEqual(coded.adapter_report["ffn_closure_code"], "stack_sign")
        for name, group in coded.base.tr_groups.items():
            if name in ("ffn__wi", "ffn__wo"):
                self.assertEqual(group.closure_signs.tolist(), [[1] * 4, [1, 1, -1, -1], [1, 1, -1, -1]])
            else:
                self.assertIsNone(getattr(group, "closure_signs", None))
        data = batch("cwru-v4")
        torch.testing.assert_close(coded(data), original(data), rtol=0, atol=0)
        optimizer = torch.optim.AdamW(coded.parameters(), lr=0.01)
        coded(data)["loss"].backward()
        optimizer.step()
        self.assertGreater(coded.base.tr_groups["ffn__wo"].g_out.norm().item(), 0)
        original.load_trainable_state(coded.trainable_state())
        self.assertFalse(torch.allclose(coded(data)["logits"], original(data)["logits"]))
        torch.manual_seed(17)
        restored = tiny_model().eval()
        restored.load_trainable_state(coded.trainable_state())
        coded.eval()
        for task in coded.settings.tasks:
            data = batch(task)
            torch.testing.assert_close(coded(data), restored(data), rtol=0, atol=0)

    def test_grouped_forward_and_gradients_match_signed_ring(self):
        torch.manual_seed(23)
        model = tiny_model().double()
        task = "cmapss-full"
        for name in ("ffn__wi", "ffn__wo"):
            group = model.base.tr_groups[name]
            self.assertEqual(group.closure_signs.dtype, torch.double)
            torch.nn.init.normal_(group.g_out)
            torch.nn.init.normal_(group.layer_router.delta_layers[task])
            torch.nn.init.normal_(group.layer_router.gate_logits[task])
            x = torch.randn(2, 4, group.inputs, dtype=torch.double, requires_grad=True)
            actual, expected = [], []
            with model.execution.scope(task):
                for i in range(group.layers):
                    signs = x.new_tensor([1, 1, -1, -1] if i else [1] * 4)
                    w = torch.einsum("ab,bic,c,coa->io", group.layer_slice(i, task),
                                     group.g_in, signs, group.g_out)
                    torch.testing.assert_close(group.weight(i, task), w)
                    u, v = group.factors(i, task)
                    torch.testing.assert_close(u @ v, w)
                    expected.append(x @ w)
                    actual.append(TRAdapter(group, name, i, model.execution, p=0)(x))
                self.assertEqual(model.execution.builds, {"grouped_u": 1, "v": 1})
            torch.testing.assert_close(actual, expected)
            params = (x, group.g_layer, group.g_in, group.g_out,
                      group.layer_router.delta_layers[task], group.layer_router.gate_logits[task])
            grads = [torch.autograd.grad(torch.stack(ys).square().mean(), params)
                     for ys in (actual, expected)]
            torch.testing.assert_close(*grads, rtol=1e-9, atol=1e-9)
