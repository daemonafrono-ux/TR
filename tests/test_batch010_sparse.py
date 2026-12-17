"""Check 010 sparse commands and dispatch without touching the actual queues."""

from pathlib import Path
import unittest

from run_batch009_v2_equal_rel import method_flags
from run_batch010_v2_outputs import paired_command
from run_batch010_sparse import BASE, GPUS, TOP_K, command, pinned
from trcore.config import parse_config


class Sparse010Tests(unittest.TestCase):
    def test_reference_protocol(self):
        batch = Path("/010/A_TR_sparse")
        self.assertEqual(list(TOP_K.values()), [4, 6, 8])
        for seed, gpu in GPUS.items():
            flags = method_flags(Path("/009"), int(seed), "0", BASE.split("__")[1])
            original = paired_command(["python", "-u", "train.py", *flags], batch.parent, seed, BASE, "python")
            baseline = parse_config(original[3:])[0].to_dict()
            self.assertEqual(tuple(baseline["tasks"]), ("cwru-v2", "cmapss-v2", "psm-old"))
            for name, k in TOP_K.items():
                cmd = command(original, batch, seed, str(gpu), name)
                actual = parse_config(cmd[3:])[0].to_dict()
                self.assertEqual(actual, dict(baseline, gpu=str(gpu), save_root=str(batch / f"seed{seed}"),
                                               layer_routing="sparse_routing", sparse_top_k=k, name=name))

    def test_pinned_dispatch(self):
        names = list(TOP_K)
        state = dict(seed=42, gpu=3, gpu_uuid="card3", order=names, active_jobs={}, completed=[], failed=[])
        card = dict(index=3, memory_free_mib=65536, pids=[])
        plan = dict(concurrency_per_gpu=3, launch_stagger_seconds=25, idle_policy=dict(min_launch_free_mib=26000))

        def poll(seconds):
            return [n for st, n in pinned({"42": state}, {"card3": card}, {}, plan, {42: seconds})]

        self.assertEqual(poll(30), [names[0]])
        state["active_jobs"][names[0]] = dict(pid=97)
        self.assertFalse(poll(30))
        card["pids"].append(97)
        self.assertFalse(poll(20))
        self.assertEqual(poll(30), [names[1]])
        state["active_jobs"][names[1]] = dict(pid=98)
        card["pids"].append(98)
        self.assertEqual(poll(30), [names[2]])
        card["memory_free_mib"] = 25999
        self.assertFalse(poll(30))
        card.update(memory_free_mib=65536, index=4)
        self.assertFalse(poll(30))
