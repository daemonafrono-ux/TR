"""Test the supplemental scheduler without touching CUDA or the real queues."""

from datetime import datetime, timezone
from pathlib import Path
import unittest

from run_batch009_v2_equal_rel import SEEDS, method_flags
from run_batch010_tr_ranks import BASE, RANKS, check_config, eligible, rank_command
from run_batch010_v2_outputs import paired_command
from trcore.config import parse_config


def job(pid, start=0):
    return dict(pid=pid, started=datetime.fromtimestamp(start, tz=timezone.utc).isoformat())


class RankQueueTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(max_gpus=4, concurrency_per_gpu=3, launch_stagger_seconds=25,
                         idle_policy=dict(stable_samples=3, min_free_mib=90000, max_used_mib=1024,
                                          max_util_pct=5, min_launch_free_mib=26000),
                         seeds={"7": dict(gpu_uuid="card5", after=["old1", "old2", "old3"])})
        self.st = dict(seed=7, gpu=5, gpu_uuid="card5", active_jobs={}, completed=[], failed=[], order=list(RANKS))
        self.old = dict(self.st, order=self.plan["seeds"]["7"]["after"],
                        active_jobs={"old1": job(1), "old2": job(2)}, completed=[])
        self.streaks = {}

    def poll(self, pids=(), free=94000, elapsed=30):
        card = dict(index=5, uuid="card5", memory_used_mib=0, util_pct=0,
                    pids=list(pids), memory_free_mib=free)
        return list(eligible({"7": self.st}, {"7": self.old}, {"card5": card}, self.streaks,
                             self.plan, {7: elapsed}, 100))

    def test_single_rank_flag_same_protocol_all_seeds(self):
        batch = Path("/010/A_TR_ranks")
        for seed in SEEDS:
            flags = method_flags(Path("/009"), seed, "gpu-uuid", BASE.split("__")[1])
            template = paired_command(["python", "-u", "train.py", *flags], batch.parent, seed, BASE, "python")
            template[template.index("--gpu") + 1] = "gpu-uuid"
            cfg4 = parse_config(template[3:])[0].to_dict()
            for name, rank in RANKS.items():
                cmd = rank_command(template, batch, seed, name, "gpu-uuid")
                self.assertEqual(cmd.count("--tr-rank"), 1)
                cfg = parse_config(cmd[3:])[0].to_dict()
                self.assertEqual((cfg["tr_rank"], cfg["output_mode"]), (rank, "numeric_expectation"))
                check_config(cfg, cfg4, batch, seed, name)
                with self.assertRaisesRegex(ValueError, "learning_rate"):
                    check_config(dict(cfg, learning_rate=0.1), cfg4, batch, seed, name)

    def test_old_queue_priority_and_shared_limit(self):
        self.assertEqual(self.poll([1, 2]), [])  # old3 is pending despite an open slot
        self.old["active_jobs"]["old3"] = job(3)
        self.assertEqual(self.poll([1, 2, 3]), [])
        self.old["active_jobs"].pop("old1")
        self.old["completed"].append(dict(method="old1"))
        self.assertEqual(self.poll([2, 3, 4]), [])  # outside process
        self.assertEqual(self.poll([2, 3], free=25000), [])
        self.old["parallel_limit"] = 2
        self.assertEqual(self.poll([2, 3]), [])
        del self.old["parallel_limit"]
        self.assertEqual(self.poll([2, 3]), [(self.st, BASE + "_r2")])
        self.assertEqual(self.st["active_jobs"], {})
        self.st["active_jobs"][BASE + "_r2"] = job(4)
        self.assertEqual(self.poll([2, 3, 4]), [])
        self.old["active_jobs"].pop("old2")
        self.assertEqual(self.poll([3, 4]), [])  # old2 OOM retry
        self.old["completed"].append(dict(method="old2"))
        self.assertEqual(self.poll([3, 4], elapsed=20), [])
        self.old["active_jobs"]["old3"] = job(3, start=90)
        self.assertEqual(self.poll([3, 4]), [])
        self.old["active_jobs"]["old3"] = job(3)
        self.assertEqual(self.poll([3, 4]), [(self.st, BASE + "_r1")])

    def test_idle_gate_and_gpu_pin(self):
        self.old["active_jobs"].clear()
        self.old["completed"] = [dict(method=m) for m in self.old["order"]]
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [(self.st, BASE + "_r2")])
        self.old["gpu_uuid"] = "other-card"
        with self.assertRaises(ValueError):
            self.poll()
