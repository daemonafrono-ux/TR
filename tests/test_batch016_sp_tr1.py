"""CPU-only command and admission checks for the 016 SP-TR1 supplement."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_batch016 as main
import run_batch016_sp_tr1 as launcher
from batch015_report import CODED, R1, SP
from batch016_report import DPCC, METHODS


class SPTR1QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name) / "016"
        lanes = {s: dict(gpu=g, gpu_uuid=f"GPU-{g}") for s, g in main.base.GPUS.items()}
        self.plan = dict(batch_dir=str(self.batch), reference_batch=str(Path(tmp.name) / "015"),
                         seeds=lanes, concurrency_per_gpu=6, launch_stagger_seconds=25,
                         idle_policy=dict(min_launch_free_mib=20480, stable_samples=2,
                                          fifth_slot_guard=main.base.FIFTH_SLOT_GUARD))
        self.live = self.enterContext(patch.object(main.queue, "live_job", return_value=False))
        self.profiled = self.enterContext(patch.object(main.base, "profiled", return_value=True))
        self.enterContext(patch.object(main, "verified_exit"))

    def lane(self, seed="7", parent_count=3):
        lane = self.plan["seeds"][seed]
        gpu = dict(index=lane["gpu"], uuid=lane["gpu_uuid"], memory_free_mib=26500, pids=[])

        def state(methods, count=0):
            active = {}
            for name in methods[:count]:
                pid = 100 + len(gpu["pids"])
                active[name] = dict(pid=pid, started="2020-01-01T00:00:00+08:00")
                gpu["pids"].append(pid)
            return dict(lane, seed=int(seed), order=list(methods), active_jobs=active, failed=[],
                        completed=[dict(method=m) for m in methods[count:]],
                        status="running" if count else "completed")

        st = dict(state([R1]), completed=[], status="prepared")
        return dict(plan=self.plan, seed=seed, st=st, parent=state(METHODS, parent_count),
                    dp=state([DPCC], 1), sign=state([CODED], 1), old=state(METHODS), gpu=gpu)

    def test_command_changes_only_runtime_name_and_rank(self):
        sp = ["python", "-u", str(self.batch / "runtime/train.py"), "--name", SP,
              "--seed", "7", "--gpu", "GPU-3", "--method", "matrix_tr", "--sharing", "ffn_cross",
              "--compute", "grouped_uv", "--layer-routing", "shared_private", "--tr-rank", "4",
              "--epochs", "100", "--prompt-length", "24", "--train-precision", "bf16"]
        original = sp.copy()
        expected = sp.copy()
        expected[2] = str(self.batch / "runtime_sp_tr1/train.py")
        expected[expected.index("--name") + 1] = "A__shared_private_grouped_uv_r1"
        expected[expected.index("--tr-rank") + 1] = "1"
        self.assertEqual(launcher.command(self.batch, sp), expected)
        self.assertEqual(sp, original)
        rank = sp.index("--tr-rank")
        for invalid in ([*sp, "--dpcc"], [*sp, "--ffn-closure-code", "stack_sign"],
                        [*sp[:4], DPCC, *sp[5:]], [*sp[:4], CODED, *sp[5:]],
                        [*sp, "--tr-rank", "4"], [*sp[:rank], *sp[rank + 2:]],
                        [*sp[:rank + 1], "3", *sp[rank + 2:]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                launcher.command(self.batch, invalid)

    def test_sixth_slot_counts_all_three_016_queues_without_mutating_them(self):
        for seed in ("7", "2025", "3407"):
            with self.subTest(seed=seed):
                args = self.lane(seed)
                before = deepcopy(args)
                self.assertEqual(len(args["gpu"]["pids"]), 5)
                self.assertIsNone(launcher.wait_reason(**args))
                self.assertEqual(args, before)
                full = self.lane(seed, parent_count=4)
                self.assertEqual(len(full["gpu"]["pids"]), 6)
                self.assertEqual(launcher.wait_reason(**full), "waiting_for_slot")

    def test_memory_and_startup_guards(self):
        args = self.lane()
        gpu = args["gpu"]
        gpu["memory_free_mib"] = 20479
        self.assertEqual(launcher.wait_reason(**args), "waiting_for_free_memory")
        gpu["memory_free_mib"] = 20480
        self.profiled.return_value = False
        self.assertEqual(launcher.wait_reason(**args), "waiting_for_startup")
        self.profiled.return_value = True
        self.assertIsNone(launcher.wait_reason(**args))

    def test_untracked_sp_tr1_and_missing_process_block_launch(self):
        args = self.lane()
        gpu = args["gpu"]
        trainer = self.batch / "runtime_sp_tr1/train.py"
        self.live.side_effect = lambda root, pid, script=None: pid == 901 and script == trainer
        gpu["pids"].append(901)
        self.assertEqual(launcher.wait_reason(**args), "waiting_for_untracked_process")
        gpu["pids"].remove(901)
        self.assertIsNone(launcher.wait_reason(**args))
        gpu["pids"].pop()
        self.assertEqual(launcher.wait_reason(**args), "waiting_for_gpu_processes")

    def test_pending_older_jobs_and_reduced_limits_take_priority(self):
        for name in ("parent", "dp", "sign"):
            with self.subTest(queue=name):
                args = self.lane()
                state = args[name]
                state["parallel_limit"] = 5
                self.assertEqual(launcher.wait_reason(**args), "waiting_for_slot")
                del state["parallel_limit"]
                _, job = state["active_jobs"].popitem()
                args["gpu"]["pids"].remove(job["pid"])
                self.assertEqual(launcher.wait_reason(**args), "waiting_for_016_dispatch")
