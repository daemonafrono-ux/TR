"""Exercise the live 015 add-on without starting GPU processes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_batch015_coded as coded
from run_batch015_coded import CODED, SP, LEGACY_METHODS, queue
from run_data_v2_comparison import write, read


class CodedQueue(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name)
        self.extra = self.batch / "coded"
        self.folder = self.batch / "seed42"
        self.folder.mkdir()
        (self.extra / "seed42").mkdir(parents=True)
        self.plan = dict(batch_dir=str(self.batch), result_root=str(self.batch), epochs=100,
                         seeds={"42": dict(gpu=6, gpu_uuid="GPU6")}, concurrency_per_gpu=5,
                         launch_stagger_seconds=25, idle_policy=dict(stable_samples=2,
                         min_launch_free_mib=20480, fifth_slot_guard=coded.base.FIFTH_SLOT_GUARD))
        self.state = dict(seed=42, gpu=6, gpu_uuid="GPU6", order=[CODED], active_jobs={}, completed=[], failed=[])
        self.old = dict(self.state, order=list(LEGACY_METHODS), completed=[], active_jobs={})
        for i, name in enumerate(LEGACY_METHODS, 1):
            run = self.folder / f"{i:03d}_{name}_seed42_test"
            run.mkdir()
            write(run / "device.json", dict(pid=i))
            write(run / "compute_profile.json", {})
            self.old["active_jobs"][name] = dict(pid=i, started="2020-01-01T00:00:00+08:00")
        self.gpu = dict(index=6, memory_free_mib=26500, pids=[1, 2, 3, 4, 5])
        self.streaks = {}
        self.row = self.enterContext(patch.object(coded.report, "_row"))
        self.live = self.enterContext(patch.object(queue, "live_job", return_value=False))

    def poll(self):
        write(self.folder / "queue_status.json", self.old)
        ready = list(coded.dispatchable({"42": self.state}, {"GPU6": self.gpu}, self.streaks, self.plan, {}))
        self.assertEqual(read(self.folder / "queue_status.json"), self.old)
        return [name for st, name in ready]

    def finish(self, i=1):
        name = LEGACY_METHODS[i-1]
        job = self.old["active_jobs"].pop(name)
        self.old["completed"].append(dict(job, method=name, run_dir=str(self.folder / f"{i:03d}_{name}_seed42_test")))
        self.gpu["pids"].remove(i)

    def blocked(self):
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [])

    def test_exit_validation_and_stable_polls_required(self):
        self.blocked()
        self.gpu["pids"].remove(1)
        self.blocked()  # A missing GPU PID is not a completed test.
        self.gpu["pids"].append(1)
        self.finish()
        self.live.return_value = True
        self.blocked()
        self.live.return_value = False
        self.row.side_effect = ValueError("incomplete result")
        self.blocked()
        self.row.side_effect = None
        self.assertEqual(self.poll(), [])
        self.gpu["memory_free_mib"] = 20479
        self.blocked()
        self.gpu["memory_free_mib"] = 20480
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [CODED])
        self.state["active_jobs"][CODED] = dict(pid=6)
        self.blocked()
        self.assertEqual(len(self.state["slot_verified"]["active"]), 4)

    @patch("run_batch015_full.gpu_owner", return_value="czt")
    def test_gpu6_guard_and_retry_reservations(self, owner):
        self.finish()
        self.gpu["pids"].append(900)
        self.blocked()
        self.assertEqual(self.state["wait_reason"], "waiting_for_czt_on_gpu6")
        self.gpu["pids"].remove(900)
        self.old["parallel_limit"] = 4
        self.blocked()
        prev = self.old["active_jobs"].pop(LEGACY_METHODS[1])
        self.blocked()
        self.old["active_jobs"][LEGACY_METHODS[1]] = prev
        self.finish(2)
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [CODED])

    def test_oom_retry_uses_original_result_dir_and_reduced_limit(self):
        self.finish()
        self.state["active_jobs"][CODED] = dict(pid=6, gpu=6)
        run = self.folder / f"006_{CODED}_seed42_test"
        run.mkdir()
        write(run / "failure.json", dict(message="CUDA out of memory"))
        queue.finish(self.extra, self.plan, self.state, CODED, 1)
        self.assertEqual(self.state["parallel_limit"], 4)
        self.blocked()
        self.finish(2)
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [CODED])
        self.state["active_jobs"][CODED] = dict(pid=7, gpu=6)
        retry = self.folder / f"007_{CODED}_seed42_test"
        retry.mkdir()
        write(retry / "experiment_summary.json", dict(status="completed", epochs_completed=100))
        with patch.object(queue, "result_row"):
            queue.finish(self.extra, self.plan, self.state, CODED, 0)
        self.assertEqual(self.state["completed"][0]["run_dir"], str(retry))
        self.blocked()

    def test_terminal_failure_reserves_slot_without_blocking_a_different_exit(self):
        failed = self.old["active_jobs"].pop(SP)
        self.old["failed"].append(dict(failed, method=SP))
        self.gpu["pids"].remove(failed["pid"])
        self.blocked()
        self.finish(2)
        self.old["parallel_limit"] = 4
        self.blocked()
        self.old["parallel_limit"] = 5
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [CODED])

    def test_coded_command_preserves_template(self):
        old = ["py", "-u", "train.py", "--name", SP, "--gpu", "GPU6", "--tr-rank", "4"]
        cmd = coded.command(self.batch, old)
        self.assertEqual(cmd[2], str(self.batch / "runtime_coded/train.py"))
        self.assertEqual(cmd[3:], ["--name", CODED, *old[5:], "--ffn-closure-code", "stack_sign"])
        self.assertEqual(old[4], SP)
        with self.assertRaises(ValueError):
            coded.command(self.batch, cmd)
