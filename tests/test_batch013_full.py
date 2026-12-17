"""Verify the 006/012 data combination and 013 scheduling without launching GPU jobs."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_batch009_v2_equal_rel import method_flags
from run_batch010_v2_outputs import paired_command, dispatchable
from run_batch012_tep import command as tep_command
from run_batch013_full import METHODS, TASKS, command, check_config, check_manifest, data_links
from trcore.config import parse_config


class Batch013Tests(unittest.TestCase):
    def test_all_12_commands(self):
        for seed in ("42", "3407", "7", "2025"):
            for name in METHODS:
                raw = ["python", "-u", "train.py", *method_flags(Path("/009"), int(seed), "0", name[3:])]
                a = paired_command(raw, Path("/010"), seed, name, "python")
                old = tep_command(a, Path("/012"), seed, "GPU-old")
                cmd = command(old, Path("/013"), seed, Path("/data"))
                ref, cfg = [json.loads(json.dumps(parse_config(c[3:])[0].to_dict())) for c in (old, cmd)]
                check_config(cfg, ref, Path("/013"), seed, Path("/data"), name)
                self.assertEqual((cfg["epochs"], cfg["interim_test_epoch"], cfg["tasks"]), (150, 100, list(TASKS)))
                self.assertEqual((cfg["gpu"], cfg["output_mode"]), ("auto", "numeric_expectation"))
                for key, value in [("learning_rate", 3e-5), ("epochs", 100), ("warmup_ratio", 0),
                                   ("interim_test_epoch", 0), ("output_mode", "hybrid")]:
                    with self.assertRaisesRegex(ValueError, key):
                        check_config(dict(cfg, **{key: value}), ref, Path("/013"), seed, Path("/data"), name)

    def test_data_sources_and_holdouts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in TASKS:
                (root / ("006" if task=="cmapss-full" else "012") / task).mkdir(parents=True)
            sources = data_links(root / "013", {"data_root": root/"006"}, {"data_root": root/"012"})
            for key, value in sources.items():
                self.assertTrue((root/"013"/key).is_symlink())
                self.assertTrue((root/"013"/key).samefile(value))
        common = dict(train_engine_ids=[1], validation_engine_ids=[2], test_size=1,
                      source_sha256={"x_test.npy": "x", "y_test.npy": "y"})
        before = {"tasks": {"cwru-v2": 4, "tep": 8, "cmapss-v2": dict(common, stride=5)}}
        full = {"tasks": {"cmapss-full": dict(common, stride=1)}}
        manifest = {"tasks": {"cwru-v2": 4, "tep": 8, **full["tasks"]}}
        check_manifest(manifest, full, before)
        changed = deepcopy(manifest)
        changed["tasks"]["cmapss-full"]["stride"] = 5
        with self.assertRaisesRegex(ValueError, "cmapss-full"):
            check_manifest(changed, full, before)
        changed = deepcopy(before)
        changed["tasks"]["cmapss-v2"]["source_sha256"]["y_test.npy"] = "bad"
        with self.assertRaisesRegex(ValueError, "test data"):
            check_manifest(manifest, full, changed)

    def test_first_idle_card_then_three_methods_each_on_four_cards(self):
        policy = dict(stable_samples=1, min_free_mib=90000, max_used_mib=1024,
                      max_util_pct=5, min_launch_free_mib=26000)
        plan = dict(max_gpus=4, concurrency_per_gpu=3, launch_stagger_seconds=25, idle_policy=policy)
        states = {str(i): dict(seed=i, order=list(METHODS), active_jobs={}, completed=[], failed=[])
                  for i in [42, 3407, 7, 2025]}
        gpus = {str(i): dict(index=i, uuid=str(i), memory_free_mib=95000, memory_used_mib=1,
                             util_pct=0, pids=[999]) for i in range(8)}
        def launch(seconds):
            calls = list(dispatchable(states, gpus, {}, plan, {st["seed"]: seconds for st in states.values()}))
            for st, name in calls:
                gpu = gpus[st["gpu_uuid"]]
                pid = 100 * st["gpu"] + len(st["active_jobs"]) + 1
                gpu["pids"].append(pid)
                gpu["memory_free_mib"] -= 16000
                st["active_jobs"][name] = {"pid": pid}
            return [(st["gpu"], name) for st, name in calls]
        self.assertFalse(launch(30))
        gpus["6"]["pids"].clear()
        self.assertEqual(launch(30), [(6, METHODS[0])])
        self.assertFalse(launch(24))
        for i in (0, 2, 3, 5):
            gpus[str(i)]["pids"].clear()
        self.assertEqual(len(launch(25)), 4)
        self.assertEqual(len(launch(25)), 4)
        self.assertEqual(len(launch(25)), 3)
        self.assertEqual(len(launch(25)), 0)
        self.assertEqual(len({s["gpu"] for s in states.values()}),4)
        self.assertTrue(all(list(s["active_jobs"])==list(METHODS) for s in states.values()))
