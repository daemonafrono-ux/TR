"""Exercise paired commands and dynamic dispatch without GPU access."""

from pathlib import Path
import unittest

from run_batch009_v2_equal_rel import SEEDS, method_flags
from run_batch010_v2_outputs import METHODS_010, MODES, check_config, dispatchable, paired_command
from trcore.config import parse_config


def gpu(i, pids=(), free=94000):
    return dict(index=i, uuid=str(i), pids=list(pids), memory_used_mib=0,
                memory_free_mib=free, util_pct=0)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(max_gpus=4, concurrency_per_gpu=3, launch_stagger_seconds=25,
                         idle_policy=dict(stable_samples=3, min_free_mib=90000, max_used_mib=1024,
                                          max_util_pct=5, min_launch_free_mib=26000))
        self.states = {str(i): dict(seed=i, completed=[], failed=[], active_jobs={},
                                   order=["A__x", "C__x", "A__y", "C__y"]) for i in SEEDS}
        self.streaks = {}

    def poll(self, *cards, elapsed=30):
        return list(dispatchable(self.states, {g["uuid"]: g for g in cards}, self.streaks,
                                 self.plan, {s: elapsed for s in SEEDS}))

    def test_24_paired_commands_only_change_output_and_metadata(self):
        self.assertEqual(METHODS_010, ("shared_private_grouped_uv", "lora1", "lora16"))
        self.assertEqual(set(MODES), {"A", "C"})
        commands = set()
        for seed in SEEDS:
            for method in METHODS_010:
                ref = ["python", "-u", "train.py", *method_flags(Path("/009"), seed, "0", method)]
                settings = parse_config(ref[3:])[0].to_dict()
                for key, mode in MODES.items():
                    name = f"{key}__{method}"
                    cmd = paired_command(ref, Path("/010"), seed, name, "python")
                    cfg = parse_config(cmd[3:])[0].to_dict()
                    commands.add((cfg["seed"], cfg["name"]))
                    self.assertEqual(cfg["output_mode"], mode)
                    self.assertEqual(cfg["save_root"], f"/010/seed{seed}")
                    check_config(cfg, settings, name, seed)
                    with self.assertRaisesRegex(ValueError, "learning_rate"):
                        check_config(dict(cfg, learning_rate=1e-6), settings, name, seed)
            self.assertEqual(sum(s == seed for s, _ in commands), 6)
        self.assertEqual(len(commands), 24)

    def test_one_free_card_starts_independently_even_if_others_are_busy(self):
        for _ in range(2):
            self.assertEqual(self.poll(gpu(0, [66]), gpu(4)), [])
        [(st, name)] = self.poll(gpu(0, [66]), gpu(4))
        self.assertEqual((st["seed"], st["gpu"], name), (7, 4, "A__x"))
        st["active_jobs"][name] = {"pid": 81}
        self.assertEqual(self.poll(gpu(4, [81]), elapsed=24), [])
        self.assertEqual(self.poll(gpu(4, [81], free=25000)), [])
        self.assertEqual(self.poll(gpu(4, [81, 1000])), [])
        [(same, name)] = self.poll(gpu(4, [81], free=60000))
        self.assertIs(st, same)
        self.assertEqual(name, "C__x")
        st["active_jobs"].update({"C__x": {"pid": 82}, "A__y": {"pid": 83}})
        self.assertEqual(self.poll(gpu(4, [81, 82, 83])), [])

    def test_multiple_cards_streak_reset_and_cap(self):
        cards = [gpu(i) for i in range(8)]
        self.poll(*cards)
        self.poll(gpu(0, [1]), *cards[1:])
        launches = self.poll(*cards)
        self.assertEqual([st["seed"] for st, _ in launches], list(SEEDS))
        self.assertEqual([st["gpu"] for st, _ in launches], [1, 2, 3, 4])
        self.assertEqual(self.streaks["0"], 1)

    def test_seed_stays_bound_to_uuid_and_completed_job_is_not_relaunched(self):
        st = self.states["7"]
        st.update(gpu=4, gpu_uuid="4", completed=[{"method": "A__x"}])
        self.states = {"7": st}
        for _ in range(3):
            self.assertEqual(self.poll(gpu(2)), [])
        for _ in range(2):
            self.assertEqual(self.poll(gpu(2), gpu(4)), [])
        self.assertEqual(self.poll(gpu(2), gpu(4)), [(st, "C__x")])
