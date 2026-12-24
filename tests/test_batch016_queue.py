"""CPU-only checks for the five-method 015 queue handing a fixed GPU to 016."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_batch016 as launcher
from batch015_report import CODED, LEGACY_METHODS as METHODS, SP
from run_data_v2_comparison import read, write


class Batch016QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "015"
        self.batch = Path(tmp.name) / "016"
        self.make_lane("7", 3)
        self.live = self.enterContext(patch.object(launcher.queue, "live_job", return_value=False))
        self.profiled = self.enterContext(patch.object(launcher.base, "profiled", return_value=True))
        self.verified = self.enterContext(patch.object(launcher.batch015_report, "_row"))

    def make_lane(self, seed, gpu):
        self.seed = seed
        self.uuid = f"GPU-{gpu}"
        self.folder = f"seed{seed}"
        for root in (self.batch, self.ref):
            (root / self.folder).mkdir(parents=True)
        lane = dict(gpu=gpu, gpu_uuid=self.uuid, order=list(METHODS))
        self.plan = dict(batch_dir=str(self.batch), reference_batch=str(self.ref), seeds={seed: lane},
                         concurrency_per_gpu=5, launch_stagger_seconds=25, epochs=100,
                         idle_policy=dict(min_launch_free_mib=20480, stable_samples=2,
                                          fifth_slot_guard=launcher.base.FIFTH_SLOT_GUARD))
        self.gpu = dict(index=gpu, memory_free_mib=26500, pids=[])
        self.streaks = {}
        self.old, self.new = [
            dict(seed=int(seed), gpu=gpu, gpu_uuid=self.uuid, order=list(METHODS), active_jobs={},
                 completed=[], failed=[], status="prepared")
            for _ in range(2)
        ]
        for method in METHODS:
            self.start(self.old, method)

    def start(self, state, method):
        pid = (100 if state is self.new else 10) + METHODS.index(method)
        state["active_jobs"][method] = dict(pid=pid, gpu=state["gpu"], gpu_uuid=state["gpu_uuid"],
                                            started="2020-01-01T00:00:00+08:00")
        self.gpu["pids"].append(pid)

    def finish(self, state, method):
        job = state["active_jobs"].pop(method)
        self.gpu["pids"].remove(job["pid"])
        root = self.batch if state is self.new else self.ref
        run = root / self.folder / f"001_{method}_{self.folder}_test"
        run.mkdir()
        write(run / "device.json", dict(pid=job["pid"]))
        state["completed"].append(dict(job, method=method, run_dir=str(run), returncode=0))

    def overlap(self):
        self.finish(self.old, METHODS[1])

    def poll(self, elapsed=35):
        write(self.ref / self.folder / "queue_status.json", self.old)
        ready = list(launcher.dispatchable({self.seed: self.new}, {self.uuid: self.gpu}, self.streaks,
                                           self.plan, {int(self.seed): elapsed}))
        self.assertEqual(read(self.ref / self.folder / "queue_status.json"), self.old)
        self.assertFalse((self.ref / "coded").exists())
        self.assertTrue(all(state is self.new for state, _ in ready))
        return [method for _, method in ready]

    def blocked(self, elapsed=35):
        for _ in range(2):
            self.assertEqual(self.poll(elapsed), [])

    def launch(self, method):
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [method])
        self.start(self.new, method)

    def test_first_015_exit_starts_016_and_same_method_counts_twice(self):
        self.blocked()
        self.overlap()
        self.launch(SP)
        self.assertIn(SP, self.old["active_jobs"])
        self.assertEqual(len(self.gpu["pids"]), 5)
        self.blocked()
        self.finish(self.old, SP)
        self.blocked(elapsed=24)
        self.launch(METHODS[1])
        self.blocked()

    def test_all_015_done_then_no_sixth_run(self):
        for name in METHODS:
            self.finish(self.old, name)
        for method in METHODS[:4]:
            self.start(self.new, method)
        self.launch(METHODS[4])
        self.blocked()
        self.finish(self.new, SP)
        self.assertNotIn(CODED, self.new["order"])
        self.assertFalse(launcher.queue.unfinished(self.new))
        self.blocked()
        self.finish(self.new, METHODS[1])
        self.blocked()  # Queue exhausted.

    def test_015_verification_identity_and_process_visibility(self):
        self.overlap()
        self.old["gpu_uuid"] = "wrong"
        self.blocked()
        self.old["gpu_uuid"] = self.uuid
        self.old["order"].append(CODED)
        self.blocked()
        self.old["order"].pop()
        self.gpu["index"] = 4
        self.blocked()
        self.gpu["index"] = 3
        self.gpu["uuid"] = "wrong"
        self.blocked()
        self.gpu["uuid"] = self.uuid
        pid = self.gpu["pids"].pop()
        self.blocked()
        self.gpu["pids"].append(pid)
        self.verified.side_effect = ValueError("invalid 015 checkpoint")
        self.blocked()
        self.assertTrue(self.verified.called)
        self.verified.side_effect = None
        self.launch(SP)

    def test_untracked_process_or_incomplete_exit_blocks_reuse(self):
        self.overlap()
        self.gpu["pids"].append(901)
        self.live.side_effect = lambda root, pid, trainer=None: pid == 901 and root == self.batch
        self.blocked()
        self.gpu["pids"].remove(901)
        done = self.old["completed"][0]
        self.gpu["pids"].append(done["pid"])
        self.blocked()
        self.gpu["pids"].remove(done["pid"])
        self.live.side_effect = lambda root, pid, trainer=None: pid == done["pid"]
        self.blocked()
        self.live.side_effect = None
        device = Path(done["run_dir"]) / "device.json"
        write(device, dict(pid=999))
        self.blocked()
        write(device, dict(pid=done["pid"]))
        self.launch(SP)

    def test_015_automatic_retry_reserves_slot_even_with_extra_capacity(self):
        self.overlap()
        retry = self.old["active_jobs"].pop(SP)
        self.gpu["pids"].remove(retry["pid"])
        self.old.update(parallel_limit=4, retries=[dict(retry, method=SP)])
        self.blocked()
        self.start(self.old, SP)
        self.blocked()
        self.finish(self.old, SP)
        self.launch(SP)

    def test_memory_and_profile_checks_reset_stability(self):
        self.overlap()
        self.assertEqual(self.poll(), [])
        self.gpu["memory_free_mib"] = 20479
        self.blocked()
        self.gpu["memory_free_mib"] = 20480
        self.assertEqual(self.poll(), [])
        self.profiled.return_value = False
        self.blocked()
        self.profiled.return_value = True
        self.launch(SP)

    def test_oom_backoff_applies_to_both_batches(self):
        self.overlap()
        self.old["parallel_limit"] = 4
        self.blocked()
        self.old["parallel_limit"] = 5
        self.launch(SP)
        run = self.batch / self.folder / f"001_{SP}_{self.folder}_test"
        run.mkdir()
        write(run / "failure.json", dict(message="CUDA out of memory"))
        self.gpu["pids"].remove(self.new["active_jobs"][SP]["pid"])
        launcher.queue.finish(self.batch, self.plan, self.new, SP, 1)
        self.assertEqual(self.new["parallel_limit"], 4)
        self.blocked()
        self.finish(self.old, SP)
        self.launch(SP)
        self.blocked()

    @patch("run_batch015_full.gpu_owner", return_value="czt")
    def test_gpu6_fifth_slot_waits_for_czt(self, owner):
        self.make_lane("42", 6)
        self.overlap()
        self.gpu["pids"].append(900)
        self.blocked()
        owner.assert_called_with(900)
        self.finish(self.old, SP)
        self.launch(SP)  # Fourth slot still allowed.
        self.blocked()
        self.gpu["pids"].remove(900)
        self.launch(METHODS[1])
