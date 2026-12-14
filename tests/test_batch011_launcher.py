"""CPU-only checks for 011 cli parity and the handover from 010."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from run_batch009_v2_equal_rel import method_flags
from run_batch010_v2_outputs import paired_command
from run_batch011_v2_adapters import (GPU_BY_SEED, METHODS, PRIOR_RANKS, TASKS, check_config,
                                     command, dispatch, parse_config, write)


class Launcher011Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.previous = self.root / "previous.json"
        self.plan = dict(batch_dir=str(self.root), gpu6_predecessor=str(self.previous),
                         idle_policy=dict(min_launch_free_mib=26000), concurrency_per_gpu=3,
                         launch_stagger_seconds=25)
        self.states, self.snapshot = {}, {}
        for seed, gpu in GPU_BY_SEED.items():
            (self.root / f"seed{seed}").mkdir()
            self.states[seed] = dict(seed=int(seed), gpu=gpu, gpu_uuid=str(gpu), order=list(METHODS),
                                     active_jobs={}, completed=[], failed=[])
            self.snapshot[str(gpu)] = dict(index=gpu, pids=[], memory_free_mib=90000)
        self.ended = [dict(method=m) for m in PRIOR_RANKS]
        write(self.previous, dict(status="running", completed=self.ended[:1], failed=[],
                                  active_jobs={self.ended[1]["method"]: dict(pid=222)}))

    def poll(self, seconds=30):
        return [(st["gpu"], name) for st, name in dispatch(self.states, self.snapshot, {}, self.plan,
                                                          {int(k): seconds for k in GPU_BY_SEED})]

    def test_commands_only_change_psm_and_paths(self):
        for seed, gpu in GPU_BY_SEED.items():
            for name in METHODS:
                old = method_flags(Path("/009"), int(seed), "0", name.split("__")[1])
                ref = paired_command(["python", "-u", "train.py", *old], Path("/010"), seed, name, "python")
                ref[ref.index("--gpu") + 1] = str(gpu)
                cmd = command(ref, self.root, seed, str(gpu))
                cfg, baseline = [json.loads(json.dumps(parse_config(c[3:])[0].to_dict())) for c in (cmd, ref)]
                self.assertEqual(cfg["tasks"], list(TASKS))
                check_config(cfg, baseline, self.root, seed, name)
                with self.assertRaisesRegex(ValueError, "learning_rate"):
                    check_config(dict(cfg, learning_rate=1e-6), baseline, self.root, seed, name)

    def test_wait_for_both_010_ranks_and_keep_other_gpus_independent(self):
        self.snapshot["4"].update(pids=[987], memory_free_mib=40000)
        self.snapshot["5"].update(memory_free_mib=25999)
        self.assertEqual(self.poll(), [(3, METHODS[0]), (4, METHODS[0])])
        self.assertEqual(self.states["2025"]["status"], "waiting_for_010")
        write(self.previous, dict(status="completed", completed=self.ended, failed=[], active_jobs={}))
        self.assertEqual(self.poll(), [(3, METHODS[0]), (4, METHODS[0]), (6, METHODS[0])])

    def test_stagger_pid_presence_limit_and_gpu_pin(self):
        self.states = {"7": self.states["7"]}
        state = self.states["7"]
        state["active_jobs"][METHODS[0]] = dict(pid=55)
        self.assertFalse(self.poll())
        self.snapshot["5"]["pids"] = [55, 98]
        self.assertFalse(self.poll(24))
        self.assertEqual(self.poll(), [(5, METHODS[1])])
        self.snapshot["5"]["index"] = 1
        self.assertFalse(self.poll())
        self.snapshot["5"]["index"] = 5
        state["parallel_limit"] = 1
        self.assertFalse(self.poll())
