"""No GPU or training data needed for these handoff and protocol checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from run_batch014_v4 import METHODS, GPUS, dispatchable, parent_ready, command
from run_data_v2_comparison import write, read
from trcore.config import Config, V4_TASKS
from trcore.data import digest
from trcore.metrics import task_metrics, selection_score


class Batch014(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / "013"
        (self.ref / "epoch_limits").mkdir(parents=True)
        self.plan = dict(batch_dir=str(self.root), reference_batch=str(self.ref), seeds={},
                         concurrency_per_gpu=3, launch_stagger_seconds=25, idle_policy=dict(min_launch_free_mib=30720))
        self.states, self.snapshot = {}, {}
        for seed, gpu in GPUS.items():
            (self.root / f"seed{seed}").mkdir()
            uuid = "GPU-" + str(gpu)
            self.plan["seeds"][seed] = dict(gpu=gpu, gpu_uuid=uuid, parents={})
            self.states[seed] = dict(seed=int(seed), gpu=gpu, gpu_uuid=uuid, active_jobs={}, completed=[],
                                     failed=[], order=list(METHODS))
            self.snapshot[uuid] = dict(index=gpu, pids=[999], memory_free_mib=64000)

    def test_per_gpu_handoff_and_resource_gate(self):
        with patch("run_batch014_v4.parent_ready", side_effect=lambda ref, seed, lane, gpu: seed == "42"):
            def available(sec):
                return [(st["gpu"], name) for st, name in dispatchable(
                    self.states, self.snapshot, {}, self.plan, {42: sec})]
            self.assertEqual(available(0), [(6, METHODS[0])])
            st = self.states["42"]
            gpu = self.snapshot["GPU-6"]
            st["active_jobs"][METHODS[0]] = dict(pid=321)
            self.assertEqual(available(30), [])  # child process hasn't allocated yet
            gpu["pids"].append(321)
            self.assertEqual(available(20), [])
            gpu["memory_free_mib"] = 29000
            self.assertEqual(available(30), [])
            gpu["memory_free_mib"] = 32000
            self.assertEqual(available(30), [(6, METHODS[1])])
            gpu["index"] = 2
            self.assertEqual(available(30), [])
            self.assertEqual(self.states["7"]["status"], "waiting_for_013")

    def make_parent(self, seed):
        lane = self.plan["seeds"][seed]
        folder = self.ref / f"seed{seed}"
        folder.mkdir()
        old = dict(self.states[seed], active_jobs={}, completed=[], failed=[])
        for pid, method in enumerate(METHODS, 1):
            run = folder / method
            result = run / "at_100"
            (result / "checkpoints").mkdir(parents=True)
            lane["parents"][method] = dict(pid=pid, run=str(run))
            write(run / "device.json", dict(pid=pid))
            for where, epochs in ((result, 100), (run, 150)):
                write(where / "progress.json", dict(status="completed", epochs_completed=epochs,
                                                      best=dict(file="best.pt")))
                write(where / "test_metrics.json", dict(checkpoint=dict(file="best.pt"),
                                                         tasks={"cwru-v2": {}, "cmapss-full": {}, "tep": {}}))
            if seed == "42":
                old["completed"].append(dict(method=method, pid=pid, returncode=0))
            else:
                old["failed"].append(dict(method=method, pid=pid, returncode=-15))
                path = result / "checkpoints/best.pt"
                path.write_bytes(b"ok")
                write(self.ref / f"epoch_limits/{pid}.json", dict(
                    state="stopped_after_test", seed=int(seed), pid=pid, method=method, result=str(result),
                    test_sha256=digest(result / "test_metrics.json"), checkpoint_sha256=digest(path)))
        write(folder / "queue_status.json", old)
        return lane

    def test_intentional_stop_requires_verified_result(self):
        lane = self.make_parent("7")
        self.assertFalse(parent_ready(self.ref, "7", lane, dict(pids=[2])))
        self.assertTrue(parent_ready(self.ref, "7", lane, dict(pids=[])))
        path = Path(lane["parents"][METHODS[0]]["run"]) / "at_100/checkpoints/best.pt"
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            parent_ready(self.ref, "7", lane, dict(pids=[]))

    def test_seed42_requires_final_test(self):
        lane = self.make_parent("42")
        self.assertTrue(parent_ready(self.ref, "42", lane, dict(pids=[])))
        path = Path(lane["parents"][METHODS[1]]["run"]) / "progress.json"
        write(path, dict(read(path), status="running"))
        with self.assertRaises(ValueError):
            parent_ready(self.ref, "42", lane, dict(pids=[]))

    def test_macro_and_regression(self):
        values = {}
        for task, n in (("cwru-v4", 10), ("tep-v4", 21)):
            truth = list(range(n))
            labels = list(map(str, truth))
            metrics = task_metrics(task, truth, labels[:-1] + ["bad"], labels)
            self.assertAlmostEqual(metrics["f1"], (n-1)/n)
            self.assertAlmostEqual(metrics["invalid_rate"], 1/n)
            values[task] = metrics
        values["cmapss-v4"] = task_metrics("cmapss-v4", [17.0], [18.0])
        self.assertAlmostEqual(selection_score(values, rul_references={"cmapss-v4": 40})[0],
                               (1/10 + 1/21 + 1/40)/3)
        with self.assertRaises(ValueError):
            Config(tasks=(*V4_TASKS, "cmapss-full")).validate()

    def test_same_methods_and_100_epoch_commands(self):
        old = ["python", "-u", "train.py", "--tasks", "cwru-v2", "cmapss-full", "tep",
               "--epochs", "150", "--interim-test-epoch", "100", "--method", "matrix_tr", "--gpu", "auto",
               "--data-root", "/old", "--save-root", "/old", "--split-manifest", "/old"]
        new = command(old, self.root, "7", self.root, "GPU-3")
        self.assertEqual(new[4:7], list(V4_TASKS))
        self.assertEqual(new[new.index("--epochs")+1], "100")
        self.assertNotIn("--interim-test-epoch", new)
        self.assertEqual(new[new.index("--gpu")+1], "GPU-3")
        self.assertEqual(new[new.index("--method")+1], "matrix_tr")
