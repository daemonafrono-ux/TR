"""CPU-only checks for the stack-sign SP-TR4 queue alongside 016 and DPCC."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_batch016 as main
import run_batch016_coded as coded
from batch015_report import CODED, SP
from batch016_report import DPCC, METHODS
from run_data_v2_comparison import read, write


class CodedQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name) / "016"
        self.ref = Path(tmp.name) / "015"
        self.lane = dict(gpu=3, gpu_uuid="GPU-3")
        self.plan = dict(batch_dir=str(self.batch), reference_batch=str(self.ref),
                         seeds={"7": self.lane}, concurrency_per_gpu=5, launch_stagger_seconds=25,
                         idle_policy=dict(min_launch_free_mib=20480, stable_samples=2,
                                          fifth_slot_guard=main.base.FIFTH_SLOT_GUARD))
        self.gpu = dict(index=3, uuid="GPU-3", memory_free_mib=26500, pids=[])
        self.old = self.state(METHODS)
        self.parent = self.state(METHODS)
        self.dp = self.state([DPCC])
        self.st = self.state([CODED])
        self.st.update(status="prepared", completed=[])
        for i, name in enumerate(METHODS[:3]):
            self.start(self.parent, name, 100 + i)
        self.start(self.dp, DPCC, 200)
        self.live = self.enterContext(patch.object(main.queue, "live_job", return_value=False))
        self.profiled = self.enterContext(patch.object(main.base, "profiled", return_value=True))
        self.verified = self.enterContext(patch.object(main, "verified_exit"))

    def state(self, methods):
        return dict(self.lane, seed=7, order=list(methods), active_jobs={}, failed=[],
                    completed=[dict(method=m) for m in methods], status="completed")

    def start(self, state, name, pid):
        state["completed"].remove(dict(method=name))
        state["status"] = "running"
        state["active_jobs"][name] = dict(pid=pid, started="2020-01-01T00:00:00+08:00")
        self.gpu["pids"].append(pid)

    def reason(self):
        return coded.wait_reason(self.plan, "7", self.st, self.parent, self.dp, self.old, self.gpu)

    def test_command_preserves_original_protocol_and_input(self):
        sp = ["python", "-u", str(self.batch / "runtime/train.py"), "--name", SP, "--seed", "7",
              "--prompt-length", "24", "--gpu", "GPU-3", "--train-precision", "bf16"]
        original = list(sp)
        cmd = coded.command(self.batch, sp)
        self.assertEqual(sp, original)
        self.assertEqual(cmd, ["python", "-u", str(self.batch / "runtime_stack_sign/train.py"),
                               "--name", CODED, *sp[5:], "--ffn-closure-code", "stack_sign"])
        for invalid in ([*sp[:4], DPCC, *sp[5:]], [*sp, "--dpcc"],
                        [*sp, "--ffn-closure-code", "stack_sign"]):
            with self.assertRaises(ValueError):
                coded.command(self.batch, invalid)

    def test_snapshot_queries_only_four_assigned_cards_and_groups_processes(self):
        rows = [[str(i), f"GPU-{i}", "A100", "50000", "30000", "80000", "96"] for i in range(2, 7)]
        apps = [["GPU-6", "999"], ["GPU-3", "100"], ["GPU-2", "888"], ["GPU-3", "101"]]
        with patch.object(coded, "smi", side_effect=[rows, apps]) as smi:
            cards = coded.snapshot()
        self.assertEqual([call.args[0] for call in smi.call_args_list], ["3,4,5,6"] * 2)
        self.assertEqual(set(cards), {f"GPU-{i}" for i in range(3, 7)})
        for i in range(3, 7):
            gpu = cards[f"GPU-{i}"]
            self.assertEqual(gpu["index"], i)
            self.assertEqual(gpu["memory_free_mib"], 30000)
        self.assertEqual(cards["GPU-3"]["pids"], [100, 101])
        self.assertEqual(cards["GPU-4"]["pids"], [])
        self.assertEqual(cards["GPU-6"]["pids"], [999])

    def test_fifth_slot_counts_running_dpcc(self):
        self.assertIsNone(self.reason())
        self.start(self.parent, METHODS[3], 103)
        self.assertEqual(self.reason(), "waiting_for_slot")

    def test_memory_and_profile_guards(self):
        self.gpu["memory_free_mib"] = 20479
        self.assertEqual(self.reason(), "waiting_for_free_memory")
        self.gpu["memory_free_mib"] = 20480
        self.profiled.return_value = False
        self.assertEqual(self.reason(), "waiting_for_startup")
        self.profiled.return_value = True
        self.assertIsNone(self.reason())

    def test_missing_and_untracked_training_processes(self):
        self.gpu["pids"].remove(200)
        self.assertEqual(self.reason(), "waiting_for_gpu_processes")
        self.gpu["pids"].extend([200, 901])
        for runtime, suffix in (("runtime_dpcc", "dpcc"), ("runtime_stack_sign", "coded")):
            with self.subTest(runtime=runtime):
                trainer = self.batch / runtime / "train.py"
                self.live.side_effect = lambda root, pid, script=None: pid == 901 and script == trainer
                self.assertEqual(self.reason(), f"waiting_for_untracked_{suffix}")
        self.gpu["pids"].remove(901)
        self.assertIsNone(self.reason())

    def test_prior_queues_have_priority(self):
        self.parent["completed"].pop()
        self.assertEqual(self.reason(), "waiting_for_016_dispatch")
        self.parent["completed"].append(dict(method=METHODS[-1]))
        self.dp["active_jobs"].clear()
        self.gpu["pids"].remove(200)
        self.assertEqual(self.reason(), "waiting_for_016_dispatch")

    def test_stable_samples_required_and_active_job_not_repeated(self):
        sources = {self.ref: self.old, self.batch: self.parent, self.batch / "dpcc": self.dp}
        for root, state in sources.items():
            (root / "seed7").mkdir(parents=True)
            write(root / "seed7/queue_status.json", state)
        (self.batch / "stack_sign/seed7").mkdir(parents=True)
        streaks = {}

        def poll():
            return list(coded.dispatchable({"7": self.st}, {"GPU-3": self.gpu}, streaks, self.plan, {}))

        self.assertEqual(poll(), [])
        self.gpu["memory_free_mib"] = 1000
        self.assertEqual(poll(), [])
        self.gpu["memory_free_mib"] = 26500
        self.assertEqual(poll(), [])
        self.assertEqual(poll(), [(self.st, CODED)])
        self.assertCountEqual(self.st["slot_verified"]["active_016"], [*METHODS[:3], DPCC])
        self.st["active_jobs"][CODED] = dict(pid=301)
        self.assertEqual(poll(), [])
        self.assertEqual(poll(), [])
        for root, state in sources.items():
            self.assertEqual(read(root / "seed7/queue_status.json"), state)
