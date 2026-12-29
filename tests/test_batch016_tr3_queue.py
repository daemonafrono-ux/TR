"""CPU-only tests for the 016 pure TR3 supplement."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_batch016_tr3 as tr
from run_data_v2_comparison import write


class PureTR3QueueTests(unittest.TestCase):
    def setUp(self):
        self.batch = Path(self.enterContext(TemporaryDirectory())) / "016"
        self.batch.mkdir()

    def test_command_only_changes_routing_name_and_launcher(self):
        sp = ["python", "-u", str(self.batch / "runtime/train.py"), "--name", tr.R3,
              "--tr-rank", "3", "--layer-routing", "shared_private",
              "--prompt-length", "24", "--train-precision", "bf16", "--epochs", "100"]
        original = list(sp)
        cmd = tr.command(self.batch, sp)
        self.assertEqual(sp, original)
        self.assertEqual({i: b for i, (a, b) in enumerate(zip(sp, cmd)) if a != b},
                         {2: str(self.batch / "runtime_tr3/train.py"), 4: tr.SHARED_R3, 8: "none"})
        for invalid in ([*sp, "--dpcc"], [*sp, "--ffn-closure-code", "stack_sign"],
                        [*sp[:6], "4", *sp[7:]], [*sp, "--layer-routing", "none"]):
            with self.assertRaises(ValueError):
                tr.command(self.batch, invalid)

    def test_protocol_must_match_both_controls(self):
        sp = dict(name=tr.R3, tr_rank=3, layer_routing="shared_private", prompt_length=24)
        shared = dict(sp, name=tr.SHARED, tr_rank=4, layer_routing="none")
        path = self.batch / "protocol_checks.json"
        rows = [dict(seed=7, name=cfg["name"], config=cfg) for cfg in (sp, shared)]
        write(path, rows)
        self.assertEqual(tr.checks(self.batch)[0]["config"], dict(shared, tr_rank=3, name=tr.SHARED_R3))
        shared["prompt_length"] = 0
        write(path, rows)
        with self.assertRaises(ValueError):
            tr.checks(self.batch)

    def test_017_load_and_memory_checks(self):
        lane = dict(gpu=3, gpu_uuid="GPU-3")
        policy = dict(min_launch_free_mib=20480, stable_samples=2, fifth_slot_guard=tr.main.base.FIFTH_SLOT_GUARD)
        plan = dict(batch_dir=str(self.batch), seeds={"7": lane}, idle_policy=policy,
                    launch_stagger_seconds=25, concurrency_per_gpu=6)
        st = dict(lane, seed=7, active_jobs={}, completed=[], failed=[], order=[tr.SHARED_R3])
        peer = self.batch.parent / tr.PEER / "seed7"
        peer.mkdir(parents=True)
        active = {tr.CODED_METHODS[-1]: dict(pid=123, started="2020-01-01T00:00:00+08:00")}
        write(peer / "queue_status.json", dict(st, order=list(tr.CODED_METHODS), active_jobs=active))
        gpu = dict(lane, index=3, uuid="GPU-3", memory_free_mib=25000, pids=[])
        with patch.object(tr.main.base, "profiled", return_value=True), \
                patch.object(tr.queue, "live_job", return_value=False), patch.object(tr.queue, "sync_state"):
            self.assertEqual(tr.wait_reason(plan, "7", st, gpu, {}), "waiting_for_gpu_processes")
            gpu["pids"] = [123]
            streaks = {}
            def dispatch():
                return list(tr.dispatchable({"7": st}, {"GPU-3": gpu}, streaks, plan, {}))
            self.assertFalse(dispatch())
            gpu["memory_free_mib"] = 20479
            self.assertFalse(dispatch())
            self.assertEqual(st["wait_reason"], "waiting_for_free_memory")
            gpu["memory_free_mib"] = 20480
            self.assertFalse(dispatch())
            self.assertEqual(dispatch(), [(st, tr.SHARED_R3)])
            st["active_jobs"][tr.SHARED_R3] = dict(pid=124)
            self.assertFalse(dispatch())
