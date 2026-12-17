"""CPU fixtures for independent per-method warm starts and the handover queue."""

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from run_batch012_extend import dispatch, finished_source, initialization, wait_for_source
from run_batch012_tep import METHODS
from run_data_v2_comparison import read, write
from trcore.config import Config
from trcore import engine
from trcore.data import digest
from trcore.initialization import load_initial_weights
from test_engine import ToyModel, ToyTokenizer, collate


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old, self.new = self.root / "original", self.root / "extended"
        self.folder = self.old / "seed42"
        self.folder.mkdir(parents=True)
        (self.new / "seed42").mkdir(parents=True)
        self.state = dict(seed=42, gpu=3, gpu_uuid="GPU-X", order=list(METHODS),
                          active_jobs={}, completed=[], failed=[])
        self.source_queue = self.folder / "queue_status.json"
        write(self.source_queue, self.state)
        self.plan = dict(extension=dict(source_batch=str(self.old), source_epochs=100, sampler_epoch_offset=100,
                                       optimizer="fresh_AdamW", schedule="linear_to_zero"),
                         batch_dir=str(self.new), concurrency_per_gpu=3, launch_stagger_seconds=25,
                         idle_policy={"min_launch_free_mib": 26000})
        self.gpu = dict(index=3, pids=[91], memory_free_mib=26000)

    def poll(self, seconds=30):
        with patch("run_batch012_extend.initialization", return_value={"source_checkpoint": {"epoch": 91}}):
            return [name for _, name in dispatch({"42": self.state}, {"GPU-X": self.gpu},
                                                 {}, self.plan, {42: seconds})]

    def test_first_completed_is_lora1_not_first_queued(self):
        self.assertEqual(self.poll(), [])
        orig = read(self.source_queue)
        orig["active_jobs"][METHODS[1]] = dict(pid=123)
        write(self.source_queue, orig)
        run = self.folder / "002_A__lora1_seed42_00"
        run.mkdir()
        write(run / "device.json", {"pid": 123})
        write(run / "progress.json", {"status": "running"})
        write(run / "experiment_summary.json", {"status": "completed"})
        self.assertIsNone(finished_source(self.folder, orig, METHODS[1]))
        write(run / "progress.json", {"status": "completed"})
        with patch("run_batch012_extend.time.sleep") as sleep:
            wait_for_source({"42": self.state}, self.plan, 30)
            sleep.assert_called_once_with(1)
        self.gpu["memory_free_mib"] = 25999
        self.assertEqual(self.poll(), [])
        self.gpu.update(memory_free_mib=26000, index=4)
        self.assertEqual(self.poll(), [])
        self.gpu["index"] = 3
        self.assertEqual(self.poll(), [METHODS[1]])
        self.state["active_jobs"][METHODS[1]] = dict(pid=91)
        self.assertEqual(self.poll(), [])
        orig["completed"].append(dict(method=METHODS[2], run_dir=str(self.folder / "lora16")))
        write(self.source_queue, orig)
        self.assertEqual(self.poll(24), [])
        self.assertEqual(self.poll(25), [METHODS[2]])
        self.state["parallel_limit"] = 1
        self.assertEqual(self.poll(), [])

    def test_upstream_failure_does_not_block_other_methods(self):
        orig = read(self.source_queue)
        orig["failed"].append(dict(method=METHODS[0]))
        orig["completed"].append(dict(method=METHODS[2], run_dir=str(self.folder / "lora16")))
        write(self.source_queue, orig)
        self.assertEqual(self.poll(), [METHODS[2]])
        self.assertEqual([f["method"] for f in self.state["failed"]], [METHODS[0]])

    def test_checkpoint_to_fresh_50_epoch_run(self):
        old = self.folder / "001_example"
        old.mkdir()
        new = self.new / "seed42" / "001_example"
        new.mkdir()
        rows = [dict(x=float(i), y=i % 2, index=i) for i in range(4)]
        datasets = {s: {"cwru": rows} for s in ("train", "validation", "test")}
        cfg = Config(tasks=("cwru",), name=METHODS[1], seed=42, output_mode="text",
                     device="cpu", epochs=100, batch_size=4, eval_batch_size=4, early_stopping=False)
        write(old / "config.json", cfg.to_dict())
        write(self.old / "protocol_checks.json", [dict(seed=42, name=cfg.name, config=cfg.to_dict())])
        with redirect_stdout(io.StringIO()), \
                patch.object(engine, "load_data", return_value=(datasets, {}, {"cwru": ["0", "1"]}, 1)), \
                patch.object(engine, "model_fingerprint", return_value={}), \
                patch.object(engine, "load_model", side_effect=lambda *args: (ToyModel(), ToyTokenizer())), \
                patch.object(engine, "Collator", return_value=collate):
            engine.train(cfg, old)
            self.plan.update(seeds={"42": dict(steps_per_epoch=1, split_sha256=digest(old / "validation_manifest.json"))},
                             backbone_sha256={}, library_versions=read(old / "dependencies.json"))
            init = initialization(self.plan, "42", cfg.name, old)
            original_hash = digest(old / "experiment_summary.json")
            cfg.initialization = str(new.parent / "init.json")
            cfg.epochs, cfg.learning_rate, cfg.warmup_ratio = 50, 3e-5, 0
            write(cfg.initialization, init)
            engine.train(cfg, new)
        self.assertEqual(digest(old / "experiment_summary.json"), original_hash)
        self.assertEqual(read(new / "initialization.json"), init)
        summary = read(new / "experiment_summary.json")
        self.assertEqual((summary["optimizer_steps"], summary["epochs_completed"]), (50, 50))
        records = summary["epoch_records"]
        self.assertEqual([e["sampler_epoch"] for e in records], list(range(100, 150)))
        self.assertAlmostEqual(records[24]["lr_after_epoch"], 1.5e-5)
        self.assertEqual(records[-1]["lr_after_epoch"], 0)
        model = ToyModel()
        load_initial_weights(model, cfg, new)
        state = torch.load(old / "checkpoints" / init["source_checkpoint"]["file"], weights_only=True)
        self.assertTrue(all(torch.equal(p, state["parameters"][k]) for k, p in model.named_parameters()))
        write(cfg.initialization, dict(init, sha256="invalid"))
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_initial_weights(model, cfg, new)
        cfg.seed = 7
        with self.assertRaisesRegex(ValueError, "seed"):
            load_initial_weights(model, cfg, new)
