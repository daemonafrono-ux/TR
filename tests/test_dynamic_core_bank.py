"""CPU tests for dynamic_core_bank (Regime-Aware Residual Dynamic Core-Bank Routing)."""

import json
import unittest

import torch
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration

from trcore.adapters import Execution, TRAdapter, TRGroup
from trcore.config import COMPUTE_MODES, Config, parse_config
from trcore.layer_routing import RegimeContextEncoder, export_routing_diagnostics, reset_routing_stats
from trcore.model import TimeSeriesModel
from trcore.teacher import MeanTeacher
from test_adapters import batch, tiny_base


class DynamicCoreBankTests(unittest.TestCase):
    def test_config_validation_and_cli(self):
        cfg, dry = parse_config([
            "--layer-routing", "dynamic_core_bank",
            "--routing-bank-size", "4",
            "--routing-context-dim", "16",
            "--routing-balance-weight", "0.002",
            "--no-routing-use-fft",
            "--dry-run",
        ])
        self.assertTrue(dry)
        self.assertEqual(cfg.layer_routing, "dynamic_core_bank")
        self.assertEqual(cfg.routing_bank_size, 4)
        self.assertEqual(cfg.routing_context_dim, 16)
        self.assertAlmostEqual(cfg.routing_balance_weight, 0.002)
        self.assertFalse(cfg.routing_use_fft)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                Config(layer_routing="dynamic_core_bank", routing_context_dim=bad).validate()
        for bad in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Config(layer_routing="dynamic_core_bank", routing_balance_weight=bad).validate()

    def test_full_t5_base_parameter_count(self):
        with torch.device("meta"):
            model = TimeSeriesModel(
                T5ForConditionalGeneration(T5Config(
                    d_model=768, d_kv=64, num_heads=12, d_ff=3072,
                    num_layers=12, num_decoder_layers=12)),
                Config(layer_routing="dynamic_core_bank", routing_bank_size=4,
                       routing_context_dim=16, routing_use_fft=True),
                28,
            )
        # Base shared TR (443,905) + RegimeContextEncoder(168->16->16 + LN: 3,312)
        # + 14*bank(64)=896 + 192*3*scale(1)=576 + 192*3*logits(4)=2,304
        # + 14*context_proj(64)=896 + 192*layer_context_scale(1)=192 = 452,081.
        self.assertEqual(model.parameter_report()["trainable"], 452081)
        self.assertEqual(model.adapter_report["site_count"], 192)
        self.assertEqual(model.adapter_report["layer_routing"], "dynamic_core_bank")

    def test_step_zero_exact_equivalence_to_shared_tr(self):
        torch.manual_seed(11)
        shared = TimeSeriesModel(tiny_base(), Config(layer_routing="none", adapter_dropout=0), 3)
        torch.manual_seed(11)
        dynamic = TimeSeriesModel(
            tiny_base(),
            Config(layer_routing="dynamic_core_bank", adapter_dropout=0, routing_balance_weight=0.0),
            3,
        )
        for name, group in shared.base.tr_groups.items():
            nn.init.normal_(group.g_out, std=0.02)
            with torch.no_grad():
                dynamic.base.tr_groups[name].g_out.copy_(group.g_out)
        shared.eval()
        dynamic.eval()
        for task in ("cwru", "cmapss", "psm"):
            data = batch(task)
            torch.testing.assert_close(shared(data), dynamic(data), atol=1e-6, rtol=1e-6)

    def test_all_compute_modes_forward_and_backward_equivalence(self):
        torch.manual_seed(23)
        base_group = TRGroup(3, 5, 7, 2, ("cwru", "cmapss"),
                             layer_routing="dynamic_core_bank", routing_bank_size=4, routing_context_dim=6)
        with torch.no_grad():
            nn.init.normal_(base_group.g_out, std=0.1)
            for p in base_group.layer_router.residual_scale.values():
                nn.init.normal_(p, std=0.5)
            for p in base_group.layer_router.route_logits.values():
                nn.init.normal_(p, std=0.3)

        x = torch.randn(4, 3, 5)
        ctx = torch.randn(4, 6)
        outputs, grads = {}, {}
        for mode in COMPUTE_MODES:
            group = TRGroup(3, 5, 7, 2, ("cwru", "cmapss"),
                            layer_routing="dynamic_core_bank", routing_bank_size=4, routing_context_dim=6)
            group.load_state_dict(base_group.state_dict())
            exe = Execution(mode, cross_kv_dropout="shared")
            adapter0 = TRAdapter(group, "g", 0, exe, p=0.0, cross_tag="cross.k")
            adapter1 = TRAdapter(group, "g", 2, exe, p=0.0, cross_tag="cross.k")
            ctx_in = ctx.detach().clone().requires_grad_(True)
            with exe.scope("cwru", context=ctx_in):
                y = adapter0(x) + adapter1(x)
                aux = exe.aux_loss()
            self.assertIsNotNone(aux)
            (y.square().sum() + 0.01 * aux).backward()
            outputs[mode] = y.detach()
            grads[mode] = {
                "context": ctx_in.grad.detach(),
                **{k: p.grad.detach() for k, p in group.named_parameters() if p.grad is not None},
            }
        ref_out, ref_grads = outputs["dense"], grads["dense"]
        for mode in COMPUTE_MODES[1:]:
            with self.subTest(compute=mode):
                torch.testing.assert_close(outputs[mode], ref_out, atol=1e-5, rtol=1e-5)
                self.assertEqual(set(grads[mode]), set(ref_grads))
                for key in ref_grads:
                    torch.testing.assert_close(grads[mode][key], ref_grads[key], atol=1e-5, rtol=1e-5)

    def test_sample_wise_regime_differentiation_and_multistep_gradients(self):
        cfg = Config(layer_routing="dynamic_core_bank", compute="direct", adapter_dropout=0,
                     routing_bank_size=4, routing_context_dim=8, routing_balance_weight=0.001)
        model = TimeSeriesModel(tiny_base(), cfg, 3)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        # Run 3 optimizer steps on cwru (multi-token decoder exercises all 14 groups) so
        # g_out -> residual_scale -> bank/router/regime_encoder all receive non-zero gradients.
        data = batch("cwru")
        data["series"][0].fill_(0.1)
        data["series"][1].fill_(5.0)
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            out = model(data)
            out["loss"].backward()
            if step == 2:
                self.assertIsNotNone(model.regime_encoder.fc1.weight.grad)
                self.assertGreater(model.regime_encoder.fc1.weight.grad.abs().sum().item(), 0.0)
                for group in model.base.tr_groups.values():
                    r = group.layer_router
                    self.assertGreater(r.residual_scale["cwru"].grad.abs().sum().item(), 0.0)
                    self.assertGreater(r.bank.grad.abs().sum().item(), 0.0)
                    self.assertGreater(r.context_proj.grad.abs().sum().item(), 0.0)
                    self.assertIsNone(r.residual_scale["cmapss"].grad)
                    self.assertIsNone(r.route_logits["cmapss"].grad)
            opt.step()

        # Different samples in the same batch must now produce distinct layer cores.
        model.eval()
        with torch.no_grad():
            ctx = model._regime_context(data)
            any_diff = False
            for group in model.base.tr_groups.values():
                core = group.layer_core("cwru", ctx)  # [2, R, L, R]
                if not torch.allclose(core[0], core[1], atol=1e-6):
                    any_diff = True
            self.assertTrue(any_diff)

    def test_eval_excludes_balance_loss_and_records_exact_test_stats(self):
        cfg = Config(layer_routing="dynamic_core_bank", adapter_dropout=0, routing_balance_weight=10.0)
        model = TimeSeriesModel(tiny_base(), cfg, 3)
        for group in model.base.tr_groups.values():
            nn.init.normal_(group.g_out, std=0.05)
            for p in group.layer_router.residual_scale.values():
                nn.init.normal_(p, std=0.2)
            for p in group.layer_router.route_logits.values():
                nn.init.normal_(p, std=2.0)

        data = batch("cwru")
        model.train()
        train_loss = model(data)["loss"].item()
        model.eval()
        eval_loss = model(data)["loss"].item()
        self.assertGreater(train_loss, eval_loss)

        reset_routing_stats(model)
        model.execution.record_routing_stats = True
        try:
            with torch.no_grad():
                model(data)
                model.generate(data)  # Must NOT double-count classification samples.
        finally:
            model.execution.record_routing_stats = False
        diag = export_routing_diagnostics(model)
        self.assertEqual(set(diag), set(model.base.tr_groups))
        for info in diag.values():
            self.assertEqual(info["mode"], "dynamic_core_bank")
            self.assertIn("test_dynamic_stats", info)
            self.assertEqual(info["test_dynamic_stats"]["cwru"]["samples"], data["series"].shape[0])
        json.dumps(diag, allow_nan=False)

    def test_mean_teacher_and_short_sequence_fft_safety(self):
        cfg = Config(layer_routing="dynamic_core_bank", teacher=True, adapter_dropout=0)
        model = TimeSeriesModel(tiny_base(), cfg, 3)
        teacher = MeanTeacher(model, cfg, pad_token_id=0)
        data = batch("cwru")
        loss, sup, cons, _ = teacher.step_loss(model, data, 0)
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(sup) and torch.isfinite(cons))
        loss.backward()
        teacher.update(model)

        # Length-1 time series must not crash rfft band splitting.
        enc = RegimeContextEncoder(input_dim=3, context_dim=8, use_fft=True)
        out = enc(torch.randn(2, 1, 3))
        self.assertEqual(tuple(out.shape), (2, 8))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
