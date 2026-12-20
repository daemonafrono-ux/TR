"""Pinned supplemental queues and archive updates, without training on GPUs."""

import csv
from pathlib import Path
import tempfile
import unittest

from refresh_batch010 import merge_runs
from run_batch009_v2_equal_rel import SEEDS, method_flags
from run_batch010_v2_outputs import paired_command
from run_batch010_extras import BASE, CARDS, EXTRAS, command, check_config, dispatch
from trcore.config import parse_config


class ExtraQueueTests(unittest.TestCase):
    def test_reference_settings(self):
        parent = Path("/010")
        for kind, (folder, name, _, _) in EXTRAS.items():
            batch = parent / folder
            for seed in SEEDS:
                flags = method_flags(Path("/009"), seed, "0", BASE.split("__")[1])
                template = paired_command(["python", "-u", "train.py", *flags], parent, seed, BASE, "python")
                ref = parse_config(template[3:])[0].to_dict()
                cmd = command(template, batch, seed, kind, "uuid")
                cfg = parse_config(cmd[3:])[0].to_dict()
                check_config(cfg, ref, batch, seed, kind, "uuid")
                self.assertEqual(cfg["name"], name)
                self.assertEqual(cfg["split_manifest"], ref["split_manifest"])
                self.assertEqual(cfg["gpu"], "uuid")
                if kind == "r3":
                    self.assertEqual(cmd.count("--tr-rank"), 1)
                    self.assertEqual(cfg["tr_rank"], 3)
                elif kind == "shared_only":
                    self.assertEqual(cmd.count("--tr-rank"), 1)
                    self.assertEqual(cfg, dict(ref, name=name, layer_routing="none", gpu="uuid",
                                               save_root=str(batch / f"seed{seed}")))
                    self.assertFalse(cfg["task_layer_cores"])
                else:
                    self.assertEqual((cfg["method"], cfg["layer_routing"]), ("lstm", "none"))
                with self.assertRaisesRegex(ValueError, "epochs"):
                    check_config(dict(cfg, epochs=150), ref, batch, seed, kind, "uuid")

    def test_one_added_job_per_assigned_card(self):
        for _, name, index, threshold in EXTRAS.values():
            plan = dict(gpu=index, gpu_uuid="uuid", idle_policy={"min_launch_free_mib": threshold})
            states = {s: dict(seed=s, active_jobs={}, completed=[], failed=[], order=[name]) for s in SEEDS}
            card = dict(pids=[30, 31, 32, 100], index=index, memory_free_mib=threshold, util_pct=100)

            def poll(**updates):
                snap = {"uuid": dict(card, **updates), "other": dict(card, memory_free_mib=95000)}
                return list(dispatch(states, snap, {}, plan, {}))

            self.assertEqual(poll(index=6), [])
            self.assertEqual(poll(memory_free_mib=threshold-1), [])
            first, second = list(states.values())[:2]
            self.assertEqual(poll(), [(first, name)])
            first["active_jobs"][name] = dict(pid=300)
            self.assertEqual(poll(), [])
            first["active_jobs"].clear()
            first["completed"].append(dict(method=name))
            self.assertEqual(poll(), [(second, name)])

    def test_parallel_adoption_does_not_repeat_seed7_or_move_a_busy_lane(self):
        for kind, (_, name, initial, threshold) in EXTRAS.items():
            lanes = CARDS[kind]
            self.assertEqual(lanes["7"], initial)
            self.assertEqual(set(lanes.values()), {3, 4, 5, 6})
            plan = dict(idle_policy={"min_launch_free_mib": threshold})
            states = {s: dict(seed=int(s), gpu=g, gpu_uuid=f"card{g}", active_jobs={},
                              completed=[], failed=[], order=[name]) for s, g in lanes.items()}
            snapshot = {f"card{g}": dict(index=g, pids=[10, 20, 30], memory_free_mib=40000)
                        for g in (3, 4, 5, 6)}
            states["7"]["active_jobs"][name] = dict(pid=300)
            snapshot["card6"]["memory_free_mib"] = threshold-1
            ready = list(dispatch(states, snapshot, {}, plan, {}))
            self.assertEqual([s["seed"] for s, _ in ready],
                             [int(s) for s, card in lanes.items() if s != "7" and card != 6])
            for st, method in ready:
                st["active_jobs"][method] = dict(pid=301)
            snapshot["card6"]["memory_free_mib"] = threshold
            held = next(s for s, card in lanes.items() if card == 6)
            self.assertEqual(list(dispatch(states, snapshot, {}, plan, {})), [(states[held], name)])
            states[held]["completed"].append(dict(method=name))
            self.assertEqual(list(dispatch(states, snapshot, {}, plan, {})), [])

    def test_shared_only_stagger_and_memory_check(self):
        _, name, _, threshold = EXTRAS["shared_only"]
        plan = dict(launch_order=[6, 4, 3, 5], launch_stagger_seconds=25,
                    idle_policy=dict(min_launch_free_mib=threshold, stable_samples=2))
        lanes = CARDS["shared_only"]
        states = {s: dict(seed=int(s), gpu=g, gpu_uuid=f"card{g}", active_jobs={}, completed=[],
                          failed=[], order=[name]) for s, g in lanes.items()}
        snapshot = {f"card{g}": dict(index=g, memory_free_mib=threshold) for g in lanes.values()}
        streaks = {}

        def poll(seconds):
            return list(dispatch(states, snapshot, streaks, plan, {42: seconds}))

        self.assertFalse(poll(30))
        for seed in ("42", "2025", "7"):
            self.assertFalse(poll(24))
            self.assertEqual(poll(25), [(states[seed], name)])
            states[seed]["active_jobs"][name] = dict(pid=123)
        snapshot["card5"]["memory_free_mib"] -= 1
        self.assertFalse(poll(30))
        snapshot["card5"]["memory_free_mib"] += 1
        self.assertFalse(poll(30))
        self.assertEqual(poll(40), [(states["3407"], name)])

    def test_archive_preserves_original_and_only_appends_new_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "all_runs.csv"
            original = b"seed,method,run_dir\n7,C__lora1,/ref\n"
            path.write_bytes(original)
            row = dict(seed=7, method="A__lstm", run_dir="/new")
            for _ in range(2):
                self.assertEqual(merge_runs(path, [row]), 2)
                self.assertTrue(path.read_bytes().startswith(original))
            with path.open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                merge_runs(path, [dict(row, run_dir="/unexpected")])
