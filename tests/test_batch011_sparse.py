"""CPU-only tests for adding sparse-routing runs to four already active 011 lanes."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_batch009_v2_equal_rel import method_flags
from run_batch010_v2_outputs import paired_command
from run_batch011_sparse import BASE, METHOD, check_config, eligible, sparse_command
from run_batch011_v2_adapters import GPU_BY_SEED, METHODS, command, parse_config


def job(pid, started=0):
    return dict(pid=pid, started=datetime.fromtimestamp(started, tz=timezone.utc).isoformat())


class SparseQueueTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.batch = Path(temp.name) / "A_TR_sparse"
        self.plan = dict(batch_dir=str(self.batch), concurrency_per_gpu=3, launch_stagger_seconds=25,
                         idle_policy=dict(min_launch_free_mib=26000), seeds={})
        self.parents, self.states, self.snapshot = {}, {}, {}
        for seed, gpu in GPU_BY_SEED.items():
            (self.batch / f"seed{seed}").mkdir(parents=True)
            uuid = f"card-{gpu}"
            common = dict(seed=int(seed), gpu=gpu, gpu_uuid=uuid)
            self.plan["seeds"][seed] = dict(**common, after=list(METHODS))
            self.states[seed] = dict(**common, order=[METHOD], active_jobs={}, completed=[], failed=[])
            jobs = {m: job(i + 1) for i, m in enumerate(METHODS)}
            self.parents[seed] = dict(**common, order=list(METHODS), active_jobs=jobs, completed=[], failed=[])
            self.snapshot[uuid] = dict(index=gpu, memory_free_mib=36000, pids=[1, 2, 3])

    def poll(self, ages=None):
        return [(st["gpu"], name) for st, name in
                eligible(self.states, self.parents, self.snapshot, self.plan, ages or {}, 100)]

    def finish_parent(self, seed, method):
        old = self.parents[seed]
        pid = old["active_jobs"].pop(method)["pid"]
        self.snapshot[old["gpu_uuid"]]["pids"].remove(pid)
        old["completed"].append(dict(method=method))

    def test_all_seeds_keep_their_actual_split_gpu_and_protocol(self):
        for seed, gpu in GPU_BY_SEED.items():
            flags = method_flags(Path("/009"), int(seed), "0", BASE.split("__")[1])
            old = paired_command(["python", "-u", "train.py", *flags], Path("/010"), seed, BASE, "python")
            baseline = command(old, self.batch.parent, seed, str(gpu))
            sparse = sparse_command(baseline, self.batch, seed)
            self.assertEqual(sparse[2], str(self.batch / "runtime/train.py"))
            self.assertEqual([i for i, (a, b) in enumerate(zip(baseline, sparse)) if a != b],
                             [2, *(baseline.index(k) + 1 for k in ("--save-root", "--layer-routing", "--name"))])
            ref, cfg = [json.loads(json.dumps(parse_config(cmd[3:])[0].to_dict())) for cmd in (baseline, sparse)]
            check_config(cfg, ref, self.batch, seed)
            for k, v in (("gpu", "wrong"), ("learning_rate", 0.1), ("split_manifest", "/wrong"),
                         ("layer_routing", "shared_private"), ("tr_rank", 2), ("epochs", 1)):
                with self.assertRaisesRegex(ValueError, k):
                    check_config(dict(cfg, **{k: v}), ref, self.batch, seed)

    def test_gpus_dispatch_independently_without_touching_parent_or_double_starting(self):
        self.assertEqual(self.poll(), [])
        self.assertTrue(all(s["status"] == "waiting_for_011_slot" for s in self.states.values()))
        self.finish_parent("2025", METHODS[1])
        before = json.dumps(self.parents)
        self.assertEqual(self.poll(), [(6, METHOD)])
        self.assertEqual(json.dumps(self.parents), before)
        self.states["2025"]["active_jobs"][METHOD] = job(11)
        self.assertEqual(self.poll(), [])
        for seed in ("42", "3407", "7"):
            self.finish_parent(seed, BASE)
        self.assertEqual(self.poll(), [(3, METHOD), (4, METHOD), (5, METHOD)])
        self.states["2025"].update(active_jobs={}, completed=[dict(method=METHOD)])
        self.assertEqual(self.poll(), [(3, METHOD), (4, METHOD), (5, METHOD)])

    def test_retries_and_parallel_limit_are_shared(self):
        self.finish_parent("7", BASE)
        old, new = self.parents["7"], self.states["7"]
        old["completed"].clear()  # e.g. an OOM retry in the parent
        self.assertFalse(self.poll())
        old["completed"].append(dict(method=BASE))
        for state in (old, new):
            state["parallel_limit"] = 2
            self.assertFalse(self.poll())
            del state["parallel_limit"]
        self.assertEqual(self.poll(), [(5, METHOD)])

    def test_memory_pid_stagger_and_gpu_binding(self):
        self.finish_parent("42", BASE)
        gpu = self.snapshot["card-3"]
        gpu.update(memory_free_mib=25999)
        self.assertFalse(self.poll())
        gpu.update(memory_free_mib=26000, pids=[2])
        self.assertFalse(self.poll())
        gpu.update(pids=[2, 3, 555])  # 011 permits other processes if there is enough free memory
        self.assertFalse(self.poll({42: 24}))
        self.parents["42"]["active_jobs"][METHODS[2]] = job(3, 90)
        self.assertFalse(self.poll())
        self.parents["42"]["active_jobs"][METHODS[2]] = job(3, 75)
        self.assertEqual(self.poll(), [(3, METHOD)])
        self.finish_parent("42", METHODS[1])
        self.finish_parent("42", METHODS[2])
        self.assertEqual(self.poll(), [(3, METHOD)])
        gpu["index"] = 7
        self.assertFalse(self.poll())
        self.parents["42"]["gpu_uuid"] = "card-7"
        with self.assertRaisesRegex(ValueError, "GPU"):
            self.poll()
