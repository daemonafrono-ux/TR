"""Train-only DPCC reference sampling and CPU training-loop integration."""

from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_adapters import tiny_base
from test_teacher import TinyTokenizer
from trcore import engine
from trcore.config import Config, parse_config
from trcore.data import Collator, WindowDataset
from trcore.dpcc_reference import DPCCReferences
from trcore.model import TimeSeriesModel


TASKS = ("cwru-v4", "cmapss-full", "tep-v4")


def fixture(root):
    cfg = Config(dpcc=True, tasks=TASKS, data_root=str(root), device="cpu",
                 layer_routing="shared_private", compute="grouped_uv", train_precision="bf16",
                 prompt_length=24, output_mode="numeric_expectation", cross_kv_dropout="independent",
                 epochs=2, early_stopping=False, warmup_ratio=0.5).validate()
    datasets = {}
    for task in TASKS:
        folder = root / task
        folder.mkdir()
        n = 120 if task == "cwru-v4" else 40
        indices = np.arange(n)
        np.save(folder / "x_train.npy", np.random.default_rng(5).normal(size=(n, 4, 3)).astype("float32"))
        np.save(folder / "y_train.npy", (indices // 4) % 10 if task == "cwru-v4" else indices % 20)
        # Reverse the mapping and exclude one source window per group of four.
        datasets[task] = WindowDataset(folder, task, "train", indices[indices % 4 != 0][::-1])
    metadata = root / TASKS[0] / "windows.csv"
    metadata.write_text("split,index,load_hp,class_id\n" + "".join(
        f"train,{i},{i // 40},{i // 4 % 10}\n" for i in range(120)) + "test,1,3,8\n")
    return cfg, datasets


class ReferenceTests(unittest.TestCase):
    def test_config_opt_in_and_restrictions(self):
        legacy, _ = parse_config([])
        self.assertNotIn("dpcc", legacy.to_dict())
        self.assertEqual(parse_config(["--no-dpcc"])[0].to_dict(), legacy.to_dict())
        cfg, _ = parse_config(["--dpcc", "--compute", "grouped_uv", "--layer-routing", "shared_private",
                               "--tasks", *TASKS, "--output-mode", "numeric_expectation"])
        self.assertTrue(cfg.to_dict()["dpcc"])
        self.assertTrue(Config(**json.loads(json.dumps(cfg.to_dict()))).validate().dpcc)
        for key, value in dict(method="lora1", compute="uv", sharing="separate", layer_routing="none",
                               tr_rank=3, teacher=True, output_mode="text", ffn_closure_code="stack_sign",
                               tasks=TASKS[:2], dpcc=1).items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "dpcc"):
                replace(cfg, **{key: value}).validate()

    def test_balanced_training_indices_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, datasets = fixture(Path(tmp))
            left, right = (DPCCReferences(cfg, datasets) for _ in range(2))
            self.assertEqual(left.refresh_interval, 64)
            batches = list(left.batches())
            self.assertEqual([(t, hp) for t, hp, _ in batches],
                             [(TASKS[0], i) for i in range(3)] + [(t, None) for t in TASKS[1:]])
            for (task, hp, rows), (_, _, other) in zip(batches, right.batches()):
                ids = [r["index"] for r in rows]
                self.assertEqual(ids, [r["index"] for r in other])
                self.assertEqual(len(set(ids)), 20)
                self.assertLessEqual(set(ids), set(datasets[task].indices))
                if hp is not None:
                    self.assertEqual({i // 40 for i in ids}, {hp})
                    self.assertEqual(Counter(row["target"] for row in rows), {y: 2 for y in range(10)})
            metadata = Path(tmp) / TASKS[0] / "windows.csv"
            original = metadata.read_text()
            for row in ("train,1,3,0", "train,1,0,1", "", "train,1,0,0\ntrain,1,0,0"):
                metadata.write_text(original.replace("train,1,0,0", row))
                with self.subTest(row=row), self.assertRaisesRegex(ValueError, "CWRU"):
                    DPCCReferences(cfg, datasets)

    def test_refresh_preserves_rng_mode_and_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, datasets = fixture(Path(tmp))
            refs = DPCCReferences(cfg, datasets)
            model = TimeSeriesModel(tiny_base(), cfg, 3, range(6, 32)).train()
            collate = Collator(TinyTokenizer(), cfg)
            calls = []

            class Observer:
                def observe(self, task, loss, load_hp=None):
                    calls.append((task, load_hp, model.training))
                    torch.autograd.grad(loss, model.ts_projection.weight)
                    random.random()
                    np.random.rand()
                    torch.rand(1)

            py, np_rng, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
            with torch.no_grad():
                refs.refresh(Observer(), model, collate, torch.device("cpu"))
            self.assertEqual(len(calls), 5)
            self.assertEqual([v[1] for v in calls], [0, 1, 2, None, None])
            self.assertFalse(any(v[2] for v in calls))
            self.assertTrue(model.training)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertEqual(random.getstate(), py)
            np.testing.assert_equal(np.random.get_state(), np_rng)
            self.assertTrue(torch.equal(cpu, torch.get_rng_state()))

            def abort(rows):
                raise RuntimeError("abort")

            with self.assertRaisesRegex(RuntimeError, "abort"):
                refs.refresh(Observer(), model, abort, torch.device("cpu"))
            self.assertTrue(model.training)
            self.assertEqual(refs.refreshes, 1)

    def test_cpu_engine_refresh_cadence_and_warmup(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cfg, train = fixture(root)
            # 150 training examples at batch 64, hence three optimizer steps per epoch.
            sets = {"train": train, "validation": {}, "test": {}}
            model = TimeSeriesModel(tiny_base(), cfg, 3, range(6, 32))
            metrics = {"cwru-v4": {"f1": .8}, "cmapss-full": {"rmse": 10.}, "tep-v4": {"f1": .7}}
            with patch.object(engine, "load_data", return_value=(sets, {}, {}, 3)), \
                    patch.object(engine, "load_model", return_value=(model, TinyTokenizer())), \
                    patch.object(engine, "model_fingerprint", return_value={}), \
                    patch.object(engine, "dependency_info", return_value={}), \
                    patch.object(engine, "evaluate", return_value=metrics), \
                    patch.object(DPCCReferences, "refresh_interval", 4):
                engine.train(cfg, root)
            summary = json.loads((root / "experiment_summary.json").read_text())
            self.assertEqual(summary["optimizer_steps"], 6)
            self.assertEqual(sum(summary["task_steps"].values()), 6)
            first, last = (r["dpcc"] for r in summary["epoch_records"])
            self.assertEqual((first["warmup_steps"], first["steps"], first["refreshes"]), (3, 0, 1))
            self.assertEqual((last["steps"], last["active_steps"], last["refreshes"]), (3, 3, 2))
            self.assertEqual(list(last["reference_counts"].values()), [2] * 5)
            self.assertEqual(last, summary["dpcc"])
            self.assertEqual(last, json.loads((root / "dpcc.json").read_text()))
