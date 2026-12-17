"""CPU-only tests of the 010 A parity checks and the sparse queue handover."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_batch009_v2_equal_rel import method_flags
from run_batch010_v2_outputs import paired_command
from run_batch012_tep import GPU_BY_SEED, METHODS, SPARSE, TASKS, check_config, command, dispatch
from run_data_v2_comparison import read, write
from trcore.config import parse_config


class Launcher012Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name) / "012"
        self.predecessor = Path(tmp.name) / "010/A_TR_sparse"
        self.plan = dict(batch_dir=str(self.batch), predecessor_batch=str(self.predecessor),
                         idle_policy=dict(min_launch_free_mib=26000), concurrency_per_gpu=3,
                         launch_stagger_seconds=25)
        self.states, self.snapshot = {}, {}
        for seed, gpu in GPU_BY_SEED.items():
            for root in (self.batch, self.predecessor):
                (root / f"seed{seed}").mkdir(parents=True)
            pinned = dict(seed=int(seed), gpu=gpu, gpu_uuid=str(gpu))
            self.states[seed] = dict(**pinned, order=list(METHODS), active_jobs={}, completed=[], failed=[])
            self.snapshot[str(gpu)] = dict(index=gpu, pids=[], memory_free_mib=95000)
            write(self.previous(seed), dict(**pinned, order=list(SPARSE), status="running",
                  active_jobs={SPARSE[2]: dict(pid=122)}, completed=[dict(method=m) for m in SPARSE[:2]], failed=[]))

    def previous(self, seed):
        return self.predecessor / f"seed{seed}/queue_status.json"

    def finish(self, seed, **overrides):
        prev = read(self.previous(seed))
        prev.update(status="completed", active_jobs={}, completed=[dict(method=m) for m in SPARSE], failed=[])
        prev.update(overrides)
        write(self.previous(seed), prev)

    def poll(self, seconds=30):
        elapsed = {int(k): seconds for k in GPU_BY_SEED}
        return [(st["gpu"], name) for st, name in dispatch(self.states, self.snapshot, {}, self.plan, elapsed)]

    def test_all_12_commands_only_change_third_task_and_output_paths(self):
        for seed, gpu in GPU_BY_SEED.items():
            for name in METHODS:
                old = method_flags(Path("/009"), int(seed), "0", name.split("__")[1])
                ref = paired_command(["python", "-u", "train.py", *old], Path("/010"), seed, name, "python")
                ref[ref.index("--gpu") + 1] = str(gpu)
                cmd = command(ref, self.batch, seed, str(gpu))
                cfg, baseline = [json.loads(json.dumps(parse_config(c[3:])[0].to_dict())) for c in (cmd, ref)]
                self.assertEqual(cfg["tasks"], list(TASKS))
                self.assertEqual(cfg["tasks"], ["cwru-v2", "cmapss-v2", "tep"])
                self.assertEqual(cfg["output_mode"], "numeric_expectation")
                check_config(cfg, baseline, self.batch, seed, name)
                for k, v in (("gpu", "wrong"), ("learning_rate", 1e-6), ("split_manifest", "/wrong"),
                             ("epochs", 99), ("layer_routing", "sparse_routing")):
                    with self.assertRaisesRegex(ValueError, k):
                        check_config(dict(cfg, **{k: v}), baseline, self.batch, seed, name)

    def test_each_card_waits_for_all_three_runs_and_releases_independently(self):
        self.assertEqual(self.poll(), [])
        self.assertTrue(all(s["status"] == "waiting_for_010_sparse" for s in self.states.values()))
        self.finish("3407")
        self.finish("42", active_jobs={SPARSE[2]: dict(pid=999)})
        self.finish("2025", completed=[dict(method=m) for m in SPARSE[:2]])
        self.finish("7", completed=[dict(method=m) for m in SPARSE[:2]],
                    retries=[dict(method=SPARSE[2])], status="waiting_for_idle_gpu")
        self.assertEqual(self.poll(), [(4, METHODS[0])])
        self.finish("42", retries=[dict(method=SPARSE[2])])
        self.finish("2025")
        self.finish("7")
        self.assertEqual(self.poll(), [(gpu, METHODS[0]) for gpu in GPU_BY_SEED.values()])

    def test_terminal_failure_releases_card_only_when_every_run_is_accounted_for(self):
        failed = [dict(method=SPARSE[2])]
        self.finish("7", completed=[dict(method=SPARSE[0])], failed=failed, status="completed_with_failures")
        self.assertFalse(self.poll())
        self.finish("7", completed=[dict(method=m) for m in SPARSE[:2]], failed=failed,
                    status="completed_with_failures", retries=failed)
        self.assertEqual(self.poll(), [(5, METHODS[0])])

    def test_memory_stagger_pid_parallel_limit_and_no_duplicate(self):
        self.finish("7")
        st, gpu = self.states["7"], self.snapshot["5"]
        gpu["memory_free_mib"] = 25999
        self.assertFalse(self.poll())
        self.assertEqual(st["status"], "waiting_for_free_memory")
        gpu["memory_free_mib"] = 26000
        self.assertEqual(self.poll(), [(5, METHODS[0])])
        st["active_jobs"][METHODS[0]] = dict(pid=55)
        self.assertFalse(self.poll())
        gpu["pids"] = [55, 98]
        self.assertFalse(self.poll(24))
        self.assertEqual(self.poll(25), [(5, METHODS[1])])
        st["active_jobs"][METHODS[1]] = dict(pid=98)
        self.assertEqual(self.poll(), [(5, METHODS[2])])
        st["parallel_limit"] = 2
        self.assertFalse(self.poll())
        st["active_jobs"].pop(METHODS[0])
        st["completed"].append(dict(method=METHODS[0]))
        self.assertEqual(self.poll(), [(5, METHODS[2])])
        st["active_jobs"][METHODS[2]] = dict(pid=111)
        self.assertFalse(self.poll())

    def test_pinned_gpu_and_wrong_predecessor(self):
        self.finish("42")
        self.snapshot["3"]["index"] = 0
        self.assertFalse(self.poll())
        self.assertEqual(self.states["42"]["status"], "waiting_for_pinned_gpu")
        self.finish("42", gpu_uuid="swapped")
        with self.assertRaisesRegex(ValueError, "predecessor"):
            self.poll()
