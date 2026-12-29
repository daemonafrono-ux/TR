"""CPU checks for the 016 DPCC update and its three-domain constrained solver."""

import json
import unittest

import torch
from torch import nn

from test_adapters import batch, tiny_base
from trcore.config import Config
from trcore.dpcc import DPCC, _LoadSolver
from trcore.layer_routing import SharedPrivateLayerRouter
from trcore.model import TimeSeriesModel


TASKS = CWRU, RUL, TEP = ("cwru-v4", "cmapss-full", "tep-v4")


class TinySP(nn.Module):
    """Linear reference losses with independently specified sensitivities."""

    def __init__(self):
        super().__init__()
        self.ts_projection = nn.Parameter(torch.zeros(2))
        self.router = SharedPrivateLayerRouter(self.ts_projection, 1, 2, TASKS)
        self.d = self.router.delta_layers
        self.a = self.router.gate_logits

    def probe(self, task, weight, coordinate=0, gate=0.):
        return (weight * self.ts_projection[0] + self.d[task].flatten()[coordinate]
                + gate * self.a[task].sum())

    def populate(self, dpcc, weight=.02, gate=0.):
        for hp in (0, 1, 2):
            dpcc.observe(CWRU, self.probe(CWRU, weight, hp, gate), load_hp=hp)
        dpcc.observe(RUL, self.probe(RUL, .5))
        dpcc.observe(TEP, self.probe(TEP, -.5))


class DPCCTests(unittest.TestCase):
    def test_solver_has_zero_primal_gradient_including_collinear_and_zero_rows(self):
        gen = torch.Generator().manual_seed(123)
        for i in range(20):
            h = nn.functional.normalize(torch.randn(3, 16, generator=gen))
            if i % 2:
                h[1] = -h[0]
            if i % 3 == 0:
                h[2].zero_()
            b = torch.randn(3, generator=gen)
            c = _LoadSolver(h, penalty=1.)(b)
            grad = c + 2 * h.T @ (b + h @ c).relu()
            torch.testing.assert_close(grad, torch.zeros_like(c), atol=2e-6, rtol=0)

    def test_partial_bank_and_zero_motion_do_nothing(self):
        m = TinySP()
        dpcc = DPCC(m, TASKS)
        dpcc.observe(RUL, m.probe(RUL, 1.))
        dpcc.before_step()
        with torch.no_grad():
            m.ts_projection[0] += 1
        dpcc.after_step(CWRU)
        m.populate(dpcc)
        dpcc.before_step()
        dpcc.after_step(CWRU)
        self.assertTrue(all(torch.count_nonzero(p) == 0 for p in m.d.values()))
        stats = dpcc.diagnostics()
        self.assertEqual((stats["steps"], stats["active_steps"]), (2, 1))
        self.assertIsNone(stats["first_correction_step"])

    def test_cross_task_sign_first_step_and_single_domain_cap(self):
        m = TinySP()
        dpcc = DPCC(m, TASKS)
        m.populate(dpcc)
        dpcc.before_step()
        with torch.no_grad():
            m.ts_projection[0] += 1
        dpcc.after_step(RUL)
        # Each independent direction has the closed form -2 b / 3.
        expected = torch.tensor([-0.04 / 3] * 3 + [0.])
        torch.testing.assert_close(m.d[CWRU].flatten(), expected)
        self.assertFalse(torch.count_nonzero(m.d[RUL]))  # current task
        self.assertFalse(torch.count_nonzero(m.d[TEP]))  # beneficial change
        dpcc.before_step()
        with torch.no_grad():
            m.ts_projection[0] += 1
        dpcc.after_step(TEP)
        torch.testing.assert_close(m.ts_projection, torch.tensor([2., 0.]))
        torch.testing.assert_close(m.d[RUL].flatten(), torch.tensor([-.1, 0., 0., 0.]))
        self.assertTrue(all(torch.count_nonzero(p) == 0 for p in m.a.values()))
        stats = dpcc.diagnostics()
        self.assertEqual(stats["corrections"], {CWRU: 2, RUL: 1, TEP: 0})
        self.assertEqual(stats["clipped"], {CWRU: 0, RUL: 1, TEP: 0})
        self.assertEqual(stats["first_correction_step"], 1)

    def test_current_cwru_step_includes_private_and_gate_motion(self):
        m = TinySP()
        dpcc = DPCC(m, TASKS)
        m.populate(dpcc, weight=0., gate=1.)
        dpcc.before_step()
        with torch.no_grad():
            m.ts_projection[1] += 1  # orthogonal to all probe gradients
            m.d[CWRU].flatten()[0] += .015
            m.a[CWRU] += .015
        with torch.autocast("cpu", dtype=torch.bfloat16):
            dpcc.after_step(CWRU)
        torch.testing.assert_close(m.d[CWRU].flatten(), torch.tensor([-.005, -.01, -.01, 0.]))
        torch.testing.assert_close(m.a[CWRU], torch.tensor([.015]))
        self.assertEqual(dpcc.diagnostics()["harmful"], {CWRU: 1, RUL: 0, TEP: 0})

    def test_unit_direction_ema_and_cwru_joint_cap(self):
        m = TinySP()
        dpcc = DPCC(m, TASKS)
        m.populate(dpcc, weight=.5)
        for hp in range(3):
            dpcc.observe(CWRU, -1000 * m.probe(CWRU, .5, hp), load_hp=hp)
        dpcc.before_step()
        with torch.no_grad():
            m.ts_projection[0] += 1
        dpcc.after_step(RUL)
        expected = torch.tensor([-0.1 / (3 ** .5)] * 3 + [0.])
        torch.testing.assert_close(m.d[CWRU].flatten(), expected)
        self.assertEqual(dpcc.diagnostics()["clipped"][CWRU], 1)

    def test_rejects_test_load_unknown_task_and_unpaired_steps(self):
        m = TinySP()
        dpcc = DPCC(m, TASKS)
        for task, hp in ((CWRU, 3), (CWRU, None), (RUL, 0), ("unknown", None)):
            with self.assertRaises(ValueError):
                dpcc.observe(task, m.probe(CWRU, 1.), hp)
        with self.assertRaises(FloatingPointError):
            dpcc.observe(TEP, m.probe(TEP, float("nan")))
        with self.assertRaises(RuntimeError):
            dpcc.after_step(CWRU)
        dpcc.before_step()
        with self.assertRaises(RuntimeError):
            dpcc.before_step()

    def test_tiny_t5_bf16_reference_gradients_are_isolated_from_adamw(self):
        torch.manual_seed(42)
        cfg = Config(tasks=TASKS, output_mode="numeric_expectation", compute="grouped_uv",
                     layer_routing="shared_private", adapter_dropout=0, device="cpu")
        model = TimeSeriesModel(tiny_base(), cfg, 3, range(6, 32)).eval()
        with torch.no_grad():
            for group in model.base.tr_groups.values():
                group.g_out.normal_(std=.02)
        state = model.trainable_state()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        dpcc = DPCC(model, TASKS)
        model(batch(CWRU))["loss"].backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        for task, load in ((CWRU, 0), (CWRU, 1), (CWRU, 2), (RUL, None), (TEP, None)):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = model(batch(task))["loss"]
            dpcc.observe(task, loss, load)
        torch.testing.assert_close(state, model.trainable_state(), atol=0, rtol=0)
        torch.testing.assert_close(grads, {n: p.grad for n, p in model.named_parameters()
                                           if p.grad is not None}, atol=0, rtol=0)
        dpcc.before_step()
        optimizer.step()
        candidate = model.trainable_state()
        dpcc.after_step(CWRU)
        for name, p in model.trainable_state().items():
            self.assertTrue(torch.isfinite(p).all())
            if ".delta_layers." not in name:
                torch.testing.assert_close(p, candidate[name], atol=0, rtol=0)
        self.assertEqual(list(dpcc.diagnostics()["reference_counts"].values()), [1] * 5)
        json.dumps(dpcc.diagnostics(), allow_nan=False)
