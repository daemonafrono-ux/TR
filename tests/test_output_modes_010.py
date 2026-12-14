"""Batch 010 output paths, with a tiny CPU T5 and no pretrained assets."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from test_adapters import tiny_base
from trcore.config import Config, parse_config
from trcore.data import Collator
from trcore.engine import evaluate
from trcore.model import NUMERIC_RUL_VALUES, TimeSeriesModel, numeric_rul_token_ids


class ToyTokenizer:
    pad_token_id = 0
    unk_token_id = 2
    # Reverse order catches accidental sorting by ID instead of numeric value.
    tokens = {str(i * 5): 31 - i for i in range(26)}

    def convert_tokens_to_ids(self, text):
        return self.tokens.get(text, self.unk_token_id)

    def decode(self, ids, **kwargs):
        return str((31 - ids[0]) * 5)

    def __call__(self, texts, *, max_length, **kwargs):
        if isinstance(texts, str):
            encoded = [[3, 1]]
        else:
            self.last_labels = texts
            encoded = [[self.tokens.get(s, 4), 1] for s in texts]
        ids = torch.tensor([row + [0] * (max_length - len(row)) for row in encoded])
        return {"input_ids": ids, "attention_mask": ids.ne(0).long()}


def rows(task, targets):
    return [{"task": task, "series": np.full((4, 3), i + 1, dtype=np.float32),
             "target": y, "index": i} for i, y in enumerate(targets)]


def settings(mode, **kwargs):
    return Config(output_mode=mode, tasks=("cwru-v2", "cmapss-v2", "psm-old"),
                  prompt_length=4, adapter_dropout=0, device="cpu", **kwargs).validate()


class OutputModes010Tests(unittest.TestCase):
    def test_cli_and_token_lookup(self):
        for mode in ("integer_text", "numeric_expectation"):
            cfg, _ = parse_config(["--output-mode", mode, "--device", "cpu"])
            self.assertEqual(cfg.output_mode, mode)
        with self.assertRaises(ValueError):
            Config(output_mode="numeric_expectation", tasks=("xjtu-sy",)).validate()
        self.assertEqual(tuple(NUMERIC_RUL_VALUES), tuple(range(0, 126, 5)))
        tok = ToyTokenizer()
        self.assertEqual(tuple(numeric_rul_token_ids(tok)), tuple(range(31, 5, -1)))
        with patch.dict(tok.tokens, {"125": tok.unk_token_id}), self.assertRaises(ValueError):
            numeric_rul_token_ids(tok)
        with patch.dict(tok.tokens, {"125": tok.tokens["120"]}), self.assertRaises(ValueError):
            numeric_rul_token_ids(tok)

    def test_rul_collation_and_legacy_formats(self):
        tok = ToyTokenizer()
        for task in ("cmapss", "cmapss-full", "cmapss-v2"):
            data = rows(task, [0, 87, 125])
            for mode in ("hybrid", "numeric_expectation", "text", "integer_text"):
                with self.subTest(task=task, mode=mode):
                    cfg = Config(output_mode=mode, tasks=(task,), device="cpu").validate()
                    collate = Collator(tok, cfg)
                    batch = collate(data)
                    self.assertEqual(batch["targets"].tolist(), [0, 87, 125])
                    if mode in ("hybrid", "numeric_expectation"):
                        self.assertNotIn("labels", batch)
                        self.assertNotIn("decoder_input_ids", batch)
                    elif mode == "text":
                        self.assertEqual(tok.last_labels, ["0.0000", "87.0000", "125.0000"])
                    else:
                        self.assertEqual(tok.last_labels, ["0", "87", "125"])
                        self.assertEqual(batch["labels"][0].tolist(), [31, 1, -100, -100, -100, -100])
                        self.assertEqual(batch["decoder_input_ids"][0].tolist(), [0, 31, 1, 0, 0, 0])
                        with self.assertRaises(ValueError):
                            collate(rows(task, [12.5]))
        cfg = Config(output_mode="integer_text", tasks=("xjtu-sy",), device="cpu").validate()
        Collator(tok, cfg)(rows("xjtu-sy", [12.5]))
        self.assertEqual(tok.last_labels, ["12.5000"])

    def test_numeric_one_step_cross_entropy_expectation_and_no_target_leakage(self):
        tok = ToyTokenizer()
        cfg = settings("numeric_expectation")
        ids = numeric_rul_token_ids(tok)
        model = TimeSeriesModel(tiny_base(), cfg, 3, numeric_token_ids=ids).eval()
        data = rows("cmapss-v2", [0, 125, 7, 8, 12.5])
        collate = Collator(tok, cfg)
        batch = collate(data)
        captured = []
        hook = model.base.lm_head.register_forward_hook(lambda m, args, out: captured.append(out))
        try:
            out = model(batch)
        finally:
            hook.remove()
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].shape, (5, 1, 32))
        logits = captured[0][:, 0, list(ids)]
        expected = logits.softmax(-1) @ torch.arange(0., 126., 5.)
        torch.testing.assert_close(out["predictions"], expected)
        torch.testing.assert_close(out["loss"], F.cross_entropy(logits, torch.tensor([0, 25, 1, 2, 2])))
        changed = model(dict(batch, targets=batch["targets"].flip(0)))
        torch.testing.assert_close(changed["predictions"], expected)
        metrics = evaluate(model, {"cmapss-v2": data}, collate, tok, {}, cfg, torch.device("cpu"))
        error = out["predictions"].detach().double() - batch["targets"].double()
        self.assertAlmostEqual(metrics["cmapss-v2"]["rmse"], error.square().mean().sqrt().item(), places=5)

    def test_dynamic_routing_loss_and_integer_generation(self):
        tok = ToyTokenizer()
        for mode in ("numeric_expectation", "integer_text"):
            with self.subTest(mode=mode):
                cfg = settings(mode, layer_routing="dynamic_core_bank", compute="direct")
                ids = numeric_rul_token_ids(tok) if mode == "numeric_expectation" else None
                model = TimeSeriesModel(tiny_base(), cfg, 3, numeric_token_ids=ids)
                with torch.no_grad():
                    for group in model.base.tr_groups.values():
                        group.layer_router.route_logits["cmapss-v2"][:, 0].fill_(3)
                batch = Collator(tok, cfg)(rows("cmapss-v2", [0, 125]))
                train_loss = model.train()(batch)["loss"]
                eval_loss = model.eval()(batch)["loss"]
                self.assertGreater(train_loss.item(), eval_loss.item())
                if mode == "integer_text":
                    generated = model.generate(batch)
                    self.assertEqual(generated.size(0), 2)
                    self.assertLessEqual(generated.size(1), 10)
                    hidden_targets = {key: batch[key] for key in ("task", "series", "input_ids", "attention_mask")}
                    self.assertTrue(torch.equal(generated, model.generate(hidden_targets)))

    def test_no_new_parameters_and_classifier_unchanged_with_tr_and_lora(self):
        tok = ToyTokenizer()
        for method in ("matrix_tr", "lora1"):
            baseline = TimeSeriesModel(tiny_base(), settings("text", method=method), 3)
            for mode in ("numeric_expectation", "integer_text"):
                with self.subTest(method=method, mode=mode):
                    cfg = settings(mode, method=method)
                    ids = numeric_rul_token_ids(tok) if mode == "numeric_expectation" else None
                    model = TimeSeriesModel(tiny_base(), cfg, 3, numeric_token_ids=ids)
                    self.assertIsNone(model.regression_head)
                    self.assertFalse(model.base.lm_head.weight.requires_grad)
                    self.assertEqual(model.parameter_report(), baseline.parameter_report())
                    collate = Collator(tok, cfg)
                    for task in ("cwru-v2", "psm-old", "cmapss-v2"):
                        model.zero_grad(set_to_none=True)
                        rul = task == "cmapss-v2"
                        batch = collate(rows(task, [0, 125] if rul else [0, 1]))
                        out = model(batch)
                        if not rul or mode == "integer_text":
                            self.assertEqual(tok.last_labels, ["0", "125" if rul else "1"])
                            ce = F.cross_entropy(out["logits"].flatten(0, 1), batch["labels"].flatten())
                            torch.testing.assert_close(out["loss"], ce)
                        out["loss"].backward()
                        self.assertIsNone(model.base.lm_head.weight.grad)
                        grad = model.ts_projection.weight.grad
                        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
