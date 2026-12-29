"""CPU-only admission tests for the supplemental DPCC queue."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_batch016_dpcc as launcher
from batch016_report import DPCC, METHODS
from run_data_v2_comparison import read, write


class DPCCQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "015"
        self.batch = Path(tmp.name) / "016"
        seeds = {s: dict(gpu=i, gpu_uuid=f"GPU-{i}", order=list(METHODS))
                 for i, s in enumerate(("7", "2025", "3407", "42"), 3)}
        self.plan = dict(batch_dir=str(self.batch), reference_batch=str(self.ref), seeds=seeds,
                         concurrency_per_gpu=5, concurrency_after_015=6, launch_stagger_seconds=25,
                         idle_policy=dict(min_launch_free_mib=20480, stable_samples=2,
                                          fifth_slot_guard=launcher.main.base.FIFTH_SLOT_GUARD))
        for seed, lane in seeds.items():
            folder = self.ref / f"seed{seed}"
            folder.mkdir(parents=True)
            write(folder / "queue_status.json", dict(lane, seed=int(seed), active_jobs={}, failed=[],
                  completed=[dict(method=m) for m in METHODS], status="completed"))
        for root in (self.batch, self.batch / "dpcc"):
            (root / "seed7").mkdir(parents=True)
        self.old = read(self.ref / "seed7/queue_status.json")
        self.parent = dict(seeds["7"], seed=7, active_jobs={}, completed=[], failed=[], status="running")
        self.st = dict(self.parent, order=[DPCC], active_jobs={}, completed=[], failed=[], status="prepared")
        self.gpu = dict(index=3, uuid="GPU-3", memory_free_mib=26500, pids=[])
        self.streaks = {}
        for i, name in enumerate(METHODS):
            self.start(self.parent, name, 100 + i)
        self.report = self.ref / "summary.json"
        self.done = dict(complete=True, completed_runs=20, failed_runs=0)
        write(self.report, self.done)
        self.live = self.enterContext(patch.object(launcher.queue, "live_job", return_value=False))
        self.profiled = self.enterContext(patch.object(launcher.main.base, "profiled", return_value=True))
        self.verified = self.enterContext(patch.object(launcher.main, "verified_exit"))

    def start(self, state, name, pid):
        state["active_jobs"][name] = dict(pid=pid, started="2020-01-01T00:00:00+08:00")
        self.gpu["pids"].append(pid)

    def remove(self, state, name):
        job = state["active_jobs"].pop(name)
        self.gpu["pids"].remove(job["pid"])
        return dict(job, method=name)

    def poll(self):
        files = [(self.ref / "seed7/queue_status.json", self.old),
                 (self.batch / "seed7/queue_status.json", self.parent)]
        for file, state in files:
            write(file, state)
        ready = list(launcher.dispatchable({"7": self.st}, {"GPU-3": self.gpu},
                                           self.streaks, self.plan, {}))
        for file, state in files:
            self.assertEqual(read(file), state)
        self.assertTrue(all(st is self.st for st, _ in ready))
        return [method for _, method in ready]

    def blocked(self, reason=None):
        for _ in range(2):
            self.assertEqual(self.poll(), [])
            if reason:
                self.assertEqual(self.st["wait_reason"], reason)

    def admit(self, cap):
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [DPCC])
        self.assertEqual(self.st["slot_verified"]["limit"], cap)

    def test_sixth_requires_global_success_and_closed_queues(self):
        self.report.unlink()
        self.blocked()
        for update in (dict(complete=False), dict(completed_runs=19), dict(failed_runs=1)):
            write(self.report, dict(self.done, **update))
            self.blocked()
            self.assertEqual(self.st["combined_limit"], 5)
        write(self.report, self.done)
        remote = self.ref / "seed42/queue_status.json"
        other = read(remote)
        job = other["completed"].pop()
        for update in ({}, dict(active_jobs={job["method"]: dict(pid=501)}), dict(failed=[job])):
            write(remote, dict(other, **update))
            self.blocked()
            self.assertEqual(self.st["combined_limit"], 5)
        other["completed"].append(job)
        write(remote, other)
        self.admit(6)
        self.start(self.st, DPCC, 777)
        self.blocked()
        self.st["completed"].append(self.remove(self.st, DPCC))
        self.blocked()

    def test_original_jobs_first_and_same_method_counts_twice(self):
        first = self.remove(self.parent, METHODS[-1])
        self.blocked("waiting_for_016_dispatch")
        self.parent["completed"].append(first)
        old_job = self.old["completed"].pop(0)
        self.blocked("waiting_for_015_dispatch")
        self.start(self.old, old_job["method"], 201)
        self.blocked("waiting_for_slot")
        self.parent["completed"].append(self.remove(self.parent, METHODS[-2]))
        self.admit(5)
        self.assertIn(old_job["method"], self.st["slot_verified"]["active_016"])
        self.assertIn(old_job["method"], self.st["slot_verified"]["active_015"])

    def test_memory_dip_resets_samples_and_unprofiled_job_blocks(self):
        self.assertEqual(self.poll(), [])
        self.gpu["memory_free_mib"] = 20479
        self.blocked("waiting_for_free_memory")
        self.gpu["memory_free_mib"] = 20480
        self.assertEqual(self.poll(), [])
        self.profiled.return_value = False
        self.blocked("waiting_for_startup")
        self.profiled.return_value = True
        self.admit(6)

    def test_missing_duplicate_and_untracked_pids(self):
        pid = self.gpu["pids"].pop()
        self.blocked("waiting_for_gpu_processes")
        self.gpu["pids"].append(pid)
        job = self.parent["active_jobs"][METHODS[-1]]
        job["pid"] = self.gpu["pids"][0]
        self.blocked("waiting_for_gpu_processes")
        job["pid"] = pid
        self.gpu["pids"].append(901)
        self.live.side_effect = lambda root, pid, script=None: pid == 901 and script == self.batch / "runtime_dpcc/train.py"
        self.blocked("waiting_for_untracked_dpcc")
        self.live.side_effect = lambda root, pid, script=None: pid == 901 and root == self.batch
        self.blocked("waiting_for_untracked_process")
        self.gpu["pids"].remove(901)
        self.admit(6)

    def test_reduced_limits_failed_retries_and_exit_verification(self):
        for state in (self.st, self.parent):
            state["parallel_limit"] = 5
            self.blocked("waiting_for_slot")
            del state["parallel_limit"]
        write(self.report, dict(self.done, complete=False))
        self.parent["failed"].append(self.remove(self.parent, METHODS[0]))
        self.blocked("waiting_for_slot")
        self.parent["completed"].append(self.parent["failed"].pop())

        def verify(root, *args):
            if root == self.batch:
                raise ValueError("unverified 016 exit")

        self.verified.side_effect = verify
        self.blocked("waiting_for_verification: unverified 016 exit")
        self.verified.side_effect = None
        self.admit(5)
