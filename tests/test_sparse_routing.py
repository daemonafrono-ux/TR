"""CPU checks for task-specific, block-level routing in 010 and 011."""

from collections import Counter
import unittest

import torch
from transformers import T5Config, T5ForConditionalGeneration

from trcore.adapters import TRLinear
from trcore.config import Config
from trcore.layer_routing import export_routing_diagnostics
from trcore.model import TimeSeriesModel
from test_adapters import batch


TASKS = ("cwru-v2", "cmapss-v2", "psm-v2")
STACKS = ("encoder", "decoder")


def model_for_test(*, sparse=True, full=False, top_k=8, tasks=TASKS):
    base = T5ForConditionalGeneration(T5Config(
        vocab_size=32128 if full else 32, d_model=768 if full else 16,
        d_ff=3072 if full else 32, d_kv=64 if full else 8, num_heads=12 if full else 2,
        num_layers=12, num_decoder_layers=12, dropout_rate=0.0, decoder_start_token_id=0))
    cfg = Config(tasks=tasks, output_mode="numeric_expectation", adapter_dropout=0.0, sparse_top_k=top_k,
                 method="matrix_tr", tr_rank=4, sharing="ffn_cross", cross_kv_dropout="independent",
                 compute="grouped_uv" if sparse else "dense",
                 layer_routing="sparse_routing" if sparse else "none", device="cpu")
    return TimeSeriesModel(base, cfg, 28 if full else 3, numeric_token_ids=tuple(range(2, 28)))


def block(path):
    stack, _, depth, *_ = path.split(".")
    return STACKS.index(stack), int(depth)


def set_routes(model):
    # Distinct, noncontiguous winners, in a different order from their block indices.
    masks = {}
    scores = torch.tensor([-.3, .7, -.1, .8, .2, -.4, .9, .4, .5, .3, -.2, .6])
    with torch.no_grad():
        for i, task in enumerate(TASKS):
            rows = torch.stack((scores.roll(i), scores.roll(i + 4)))
            model.base.tr_block_router.logits[task].copy_(rows)
            masks[task] = rows > 0
        for group in model.base.tr_groups.values():
            group.g_out.normal_(std=0.03)
    return masks


class SparseRoutingTests(unittest.TestCase):
    def test_010_sparse_sweep(self):
        tasks = ("cwru-v2", "cmapss-v2", "psm-old")
        for k in (4, 6, 8):
            with self.subTest(k=k):
                torch.manual_seed(67)
                model = model_for_test(top_k=k, tasks=tasks)
                self.assertEqual(model.adapter_report["block_router"]["active_sites"], 16 * k)
                for group in model.base.tr_groups.values():
                    with torch.no_grad():
                        group.g_out.normal_(std=0.03)
                for task in tasks:
                    model.zero_grad(set_to_none=True)
                    model(batch(task))["loss"].backward()
                    router = model.base.tr_block_router
                    self.assertTrue((router.logits[task].grad.abs().sum(dim=1) > 0).all())
                    for stack in STACKS:
                        ids = router.diagnostics()["tasks"][task][stack]["selected_layers"]
                        self.assertEqual(len(set(ids)), k)
        for k in (0, 13):
            with self.assertRaisesRegex(ValueError, "top_k"):
                model_for_test(top_k=k)

    def test_router_preserves_shared_initialization_and_clears_on_error(self):
        torch.manual_seed(59)
        sparse = model_for_test()
        after = torch.get_rng_state()
        torch.manual_seed(59)
        shared = model_for_test(sparse=False)
        self.assertTrue(torch.equal(torch.get_rng_state(), after))
        torch.testing.assert_close(sparse.base.tr_groups.state_dict(), shared.base.tr_groups.state_dict(),
                                   rtol=0, atol=0)
        with self.assertRaises(ValueError):
            sparse(batch("unconfigured"))
        self.assertFalse(sparse.execution.active)
        self.assertFalse(sparse.execution.cache)
        self.assertIsNone(sparse.execution.routes)

    def test_full_011_parameter_budget(self):
        with torch.device("meta"):
            model = model_for_test(full=True)
        self.assertEqual(model.parameter_report()["trainable"], 443208)
        self.assertEqual(model.adapter_report["site_count"], 192)
        self.assertEqual(model.adapter_report["block_router"]["active_sites"], 128)
        self.assertEqual(len(model.base.tr_groups), 14)
        self.assertEqual(sum(p.numel() for p in model.base.tr_block_router.parameters()), 72)
        self.assertFalse(model.base.lm_head.weight.requires_grad)
        self.assertIsNone(model.regression_head)

    def test_grouped_u_only_materializes_selected_rows(self):
        model = model_for_test().eval()
        set_routes(model)
        with torch.no_grad(), model.execution.scope(TASKS[0]):
            for path, module in model.base.named_modules():
                if isinstance(module, TRLinear):
                    module(torch.zeros(2, module.in_features))
            rows = {group: u.shape[0] for (kind, group), u in model.execution.cache.items()
                    if kind == "grouped_u"}
            self.assertEqual(rows, {name: 16 if name.startswith("ffn__") else 8
                                    for name in model.base.tr_groups})
        self.assertIsNone(model.execution.routes)

    def test_block_selection_skips_calls_and_matches_dense_mask(self):
        torch.manual_seed(79)
        model = model_for_test().double()
        masks = set_routes(model)
        # Independently mask the outputs of individual dense adapters at T5 module paths.
        reference = model_for_test(sparse=False).double().eval()
        reference.load_state_dict({k: v for k, v in model.state_dict().items()
                                   if not k.startswith("backbone.tr_block_router.")})
        base_calls, adapter_calls = Counter(), Counter()
        for path, module in model.base.named_modules():
            if isinstance(module, TRLinear):
                for part, calls in ((module.base, base_calls), (module.adapter, adapter_calls)):
                    part.register_forward_hook(lambda *args, c=calls, b=block(path): c.update([b]))
        expected = {(s, i): count for s, count in enumerate((6, 10)) for i in range(12)}
        for task, mask in masks.items():
            for path, module in reference.base.named_modules():
                if isinstance(module, TRLinear):
                    module.adapter.scale = float(mask[block(path)])
            data = batch(task)
            data["series"] = data["series"].double()
            with torch.no_grad():
                target = reference(data)
            for training in (True, False):
                with self.subTest(task=task, training=training):
                    base_calls.clear()
                    adapter_calls.clear()
                    output = model.train(training)(data)
                    self.assertEqual(base_calls, expected)
                    self.assertEqual(adapter_calls, {b: n for b, n in expected.items() if mask[b]})
                    torch.testing.assert_close(output, target, atol=1e-9, rtol=1e-8)
                    self.assertFalse(model.execution.cache)
                    if training:
                        model.zero_grad(set_to_none=True)
                        output["loss"].backward()
                        self.check_gradients(model, task, mask)
            if task != "cmapss-v2":
                torch.testing.assert_close(model.generate(data), reference.generate(data))

    def check_gradients(self, model, task, mask):
        # The derivative w.r.t. a unit block multiplier is the sum of <core, dL/dcore>
        # over its active sites. This also checks both halves of each shared FFN group.
        signal = torch.zeros((2, 12), dtype=torch.double)
        for group in model.adapter_report["groups"]:
            core = model.base.tr_groups[group["name"]].g_layer
            for member in group["members"]:
                b, i = block(member["module"]), member["index"]
                grad = core.grad[:, i, :]
                if not mask[b]:
                    self.assertEqual(grad.count_nonzero().item(), 0)
                signal[b] += (core.detach()[:, i, :] * grad).sum()
        logits = model.base.tr_block_router.logits
        scores = logits[task]
        surrogate = (scores.softmax(-1) * 8 * signal).sum()
        desired, = torch.autograd.grad(surrogate, scores)
        self.assertTrue((desired.abs().sum(dim=1) > 0).all())
        torch.testing.assert_close(scores.grad, desired, atol=1e-10, rtol=1e-8)
        for other in TASKS:
            if other != task:
                self.assertIsNone(logits[other].grad)

    def test_checkpoint_restores_routes_generation_and_rul(self):
        torch.manual_seed(83)
        model = model_for_test().eval()
        masks = set_routes(model)
        state = {k: v.clone() for k, v in model.trainable_state().items()}
        data = {task: batch(task) for task in TASKS}
        model.base.generation_config.min_length = 3

        @torch.no_grad()
        def outputs():
            return [model(d)["predictions"] if t == "cmapss-v2" else model.generate(d)
                    for t, d in data.items()]

        expected = outputs()
        with torch.no_grad():
            for logits in model.base.tr_block_router.logits.values():
                logits.neg_()
        model.load_trainable_state(state)
        torch.testing.assert_close(outputs(), expected, rtol=0, atol=0)
        report = export_routing_diagnostics(model)
        for task, mask in masks.items():
            for s, stack in enumerate(STACKS):
                selected = [i + 1 for i in range(12) if mask[s, i]]
                self.assertEqual(report["tasks"][task][stack]["selected_layers"], selected)


if __name__ == "__main__":
    unittest.main()
