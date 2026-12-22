"""CPU tests for the 014-to-015 handoff and two additional TR runs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_batch015_full as launcher
from run_batch015_full import METHODS, ORIGINALS, SP, SHARED, R3, MIN_FREE_MIB
from run_data_v2_comparison import write
from trcore.config import V4_TASKS


class Batch015(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / "014"
        self.make_lane(6)

    def make_lane(self, gpu):
        self.seed = next(seed for seed, number in launcher.GPUS.items() if number == gpu)
        self.uuid = f"GPU-{gpu}"
        self.old = self.ref / f"seed{self.seed}"
        self.old.mkdir(parents=True)
        self.folder = self.root / f"seed{self.seed}"
        self.folder.mkdir()
        self.lane = dict(gpu=gpu, gpu_uuid=self.uuid, parents={})
        self.plan = dict(batch_dir=str(self.root), reference_batch=str(self.ref), seeds={self.seed: self.lane},
                         concurrency_per_gpu=5, launch_stagger_seconds=25,
                         idle_policy=dict(min_launch_free_mib=MIN_FREE_MIB, stable_samples=2,
                                          rolling_gpus=launcher.ROLLING_GPUS,
                                          fifth_slot_guard=launcher.FIFTH_SLOT_GUARD))
        self.st = dict(seed=int(self.seed), gpu=gpu, gpu_uuid=self.uuid, order=list(METHODS),
                       active_jobs={}, completed=[], failed=[])
        self.gpu = dict(index=gpu, memory_free_mib=34845 if gpu == 6 else 46500, pids=[1, 2, 3, 999])
        self.streaks = {}
        self.previous = dict(self.st, order=list(ORIGINALS), active_jobs={}, completed=[], failed=[])
        write(self.ref / "group_config.json", {"seeds": {self.seed: {"steps_per_epoch": 1815}}})
        for pid, name in enumerate(ORIGINALS, 1):
            run = self.old / name
            (run / "checkpoints").mkdir(parents=True)
            self.lane["parents"][name] = dict(pid=pid, run=str(run))
            self.previous["active_jobs"][name] = dict(pid=pid, gpu=gpu, gpu_uuid=self.uuid)
            write(run / "device.json", dict(pid=pid, CUDA_VISIBLE_DEVICES=self.uuid))
            write(run / "checkpoints/index.json", dict(best=dict(epoch=55)))
            self.epoch(name, 100 if gpu == 6 else (70, 74, 71)[pid-1])
        write(self.old / "queue_status.json", self.previous)

    def epoch(self, name, n):
        run = Path(self.lane["parents"][name]["run"])
        write(run / "progress.json", dict(status="running", last_epoch=dict(epoch=n, step=n*1815),
                                          best=dict(epoch=55)))

    def poll(self, elapsed=40):
        return [m for st, m in launcher.dispatchable({self.seed: self.st}, {self.uuid: self.gpu},
                                                    self.streaks, self.plan, {int(self.seed): elapsed})]

    def start(self, index):
        name = METHODS[index]
        pid = 100 + index
        self.st["active_jobs"][name] = dict(pid=pid)
        self.gpu["pids"].append(pid)
        run = self.folder / f"00{index+1}_{name}_seed{self.seed}_mock"
        run.mkdir()
        write(run / "device.json", dict(pid=pid))
        write(run / "compute_profile.json", dict(tasks={}))
        return run

    def finish_parent(self, name):
        job = self.previous["active_jobs"].pop(name)
        run = Path(self.lane["parents"][name]["run"])
        self.gpu["pids"].remove(job["pid"])
        self.gpu["memory_free_mib"] += 13910
        self.previous["completed"].append(dict(job, method=name, run_dir=str(run), returncode=0))
        write(run / "progress.json", dict(status="completed", epochs_completed=100, optimizer_steps=181500,
                                           best=dict(epoch=55)))
        write(self.old / "queue_status.json", self.previous)

    def start_rolling(self, index):
        if index:
            self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [METHODS[index]])
        run = self.start(index)
        self.gpu["memory_free_mib"] -= 13910
        return run

    def assert_blocked(self):
        # A single empty poll may just be the first of two VRAM observations.
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [])

    @patch("batch014_report._row")
    def test_rolling_lanes_replace_one_validated_parent_at_a_time(self, row):
        for number in (3, 4, 5):
            with self.subTest(gpu=number):
                self.make_lane(number)
                row.reset_mock()
                self.start_rolling(0)
                self.assertEqual(self.st["handoff_started"]["stage_014"], "training")
                self.assertFalse(self.st["handoff_started"]["during_014_test"])
                self.assertEqual(self.poll(10), [])
                self.start_rolling(1)
                self.assert_blocked()
                self.assertEqual(self.st["wait_reason"], "waiting_for_014_slot")
                row.assert_not_called()
                for index, name in enumerate((ORIGINALS[1], ORIGINALS[2], SP), 2):
                    self.epoch(name, 100)
                    self.assert_blocked()  # Still using the slot during the final 014 test.
                    self.finish_parent(name)
                    self.start_rolling(index)
                    self.assertIn(name, {call.args[2] for call in row.call_args_list})
                    self.assertEqual(len(self.st["active_jobs"]) + len(self.previous["active_jobs"]), 5)
                    self.assert_blocked()
                self.assertIn("handoff_verified", self.st)

    def test_rolling_lanes_require_live_matching_parent_jobs(self):
        self.make_lane(4)
        self.gpu["pids"].remove(3)
        self.assert_blocked()
        self.gpu["pids"].append(3)
        # Swapping PIDs preserves the set visible on this GPU but changes the method identity.
        for pid, name in enumerate(reversed(ORIGINALS), 1):
            self.previous["active_jobs"][name]["pid"] = pid
        write(self.old / "queue_status.json", self.previous)
        self.assert_blocked()
        for pid, name in enumerate(ORIGINALS, 1):
            self.previous["active_jobs"][name]["pid"] = pid
        write(self.old / "queue_status.json", self.previous)
        self.epoch(ORIGINALS[2], 0)
        self.assert_blocked()
        self.epoch(ORIGINALS[2], 72)
        self.start_rolling(0)

    @patch("batch014_report._row")
    def test_rolling_lanes_wait_for_verified_014_results(self, row):
        self.make_lane(3)
        self.start_rolling(0)
        self.start_rolling(1)
        self.finish_parent(ORIGINALS[1])
        row.side_effect = ValueError("invalid 014 test")
        self.assert_blocked()
        self.assertTrue(row.called)
        self.assertNotIn("handoff_verified", self.st)
        row.side_effect = None
        self.start_rolling(2)

    @patch("batch014_report._row")
    def test_rolling_oom_limit_counts_both_batches(self, row):
        self.make_lane(5)
        self.start_rolling(0)
        failed = self.start_rolling(1)
        write(failed / "failure.json", dict(message="CUDA out of memory"))
        self.gpu["pids"].remove(101)
        self.gpu["memory_free_mib"] += 13910
        launcher.queue.finish(self.root, self.plan, self.st, METHODS[1], 1)
        self.assertEqual(self.st["parallel_limit"], 4)
        self.assert_blocked()  # Three 014 jobs and one 015 job remain.
        self.finish_parent(ORIGINALS[1])
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [METHODS[1]])
        self.assertTrue(row.called)

    def test_first_launch_during_test_only_after_all_final_validations(self):
        self.epoch(ORIGINALS[2], 99)
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.st["wait_reason"], "waiting_for_014_final_validation")
        self.epoch(ORIGINALS[2], 100)
        self.assertEqual(self.poll(), [SP])
        self.assertTrue(self.st["handoff_started"]["during_014_test"])
        self.start(0)
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.st["overlap"]["pids_014"], [1, 2, 3])
        self.assertEqual(self.st["overlap"]["pids_015"], [100])
        self.assertEqual(self.st["wait_reason"], "waiting_for_014_final_tests")
        for name in ORIGINALS:
            job = self.previous["active_jobs"].pop(name)
            run = Path(self.lane["parents"][name]["run"])
            self.previous["completed"].append(dict(job, method=name, run_dir=str(run)))
            write(run / "progress.json", dict(status="completed", epochs_completed=100, optimizer_steps=181500,
                                               best=dict(epoch=55)))
        write(self.ref / "seed42/queue_status.json", self.previous)
        with patch("batch014_report._row", side_effect=ValueError("test missing")):
            self.assertEqual(self.poll(), [])
            self.assertNotIn("handoff_verified", self.st)
        with patch("batch014_report._row") as row:
            self.assertEqual(self.poll(), [])
            self.assertEqual(self.poll(), [METHODS[1]])
            self.assertEqual(row.call_count, 3)

    def test_identity_timing_and_oom_fallback(self):
        self.gpu["index"] = 5
        self.assertEqual(self.poll(), [])
        self.gpu["index"] = 6
        self.previous["active_jobs"][SP]["pid"] = 8888
        write(self.ref / "seed42/queue_status.json", self.previous)
        self.assertEqual(self.poll(), [])
        self.assertTrue(self.st["wait_reason"].startswith("waiting_for_014_verification"))
        self.st["handoff_verified"] = "ok"
        for index in range(4):
            self.start(index)
        self.st["parallel_limit"] = 4
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [])

    @patch("run_batch015_full.gpu_owner", return_value="czt")
    def test_only_gpu6_holds_fifth_slot_until_czt_leaves(self, owner):
        self.st["handoff_verified"] = "ok"
        for index in range(3):
            self.start(index)
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [SHARED])
        owner.assert_not_called()
        self.start(3)
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.st["wait_reason"], "waiting_for_czt_on_gpu6")
        self.assertEqual(self.poll(), [])
        owner.return_value = "other"
        self.assertEqual(self.poll(), [])
        owner.return_value = "czt"
        self.assertEqual(self.poll(), [])
        owner.side_effect = FileNotFoundError()
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.st["wait_reason"], "waiting_for_gpu_owner_check")
        owner.side_effect = None
        self.gpu["pids"] = [100, 101, 102, 103]
        self.assertEqual(self.poll(), [])
        self.assertEqual(self.poll(), [R3])

    @patch("run_batch015_full.gpu_owner", return_value="czt")
    def test_other_cards_can_start_fifth_while_czt_runs(self, owner):
        self.st["handoff_verified"] = "ok"
        for index in range(4):
            self.start(index)
        for number in (3, 4, 5):
            self.gpu["index"] = self.lane["gpu"] = self.st["gpu"] = number
            self.assertEqual(self.poll(), [])
            self.assertEqual(self.poll(), [R3])
        owner.assert_not_called()

    @patch("run_batch015_full.gpu_owner", return_value="other")
    def test_ramp_to_five_with_external_process_and_free_memory_checks(self, owner):
        self.st["handoff_verified"] = "ok"
        self.gpu.update(pids=[999], memory_free_mib=76567)
        self.assertEqual(self.poll(), [SP])
        for index in range(4):
            run = self.start(index)
            self.gpu["memory_free_mib"] -= 13910
            self.assertEqual(self.poll(10), [])
            profile = run / "compute_profile.json"
            profile.unlink()
            self.assertEqual(self.poll(), [])
            write(profile, {})
            self.assertEqual(self.poll(), [])
            if index == 3:
                self.gpu["memory_free_mib"] = MIN_FREE_MIB - 1
                self.assertEqual(self.poll(), [])
                self.assertEqual(self.st["wait_reason"], "waiting_for_free_memory")
                self.gpu["memory_free_mib"] = 20927
                self.assertEqual(self.poll(), [])
            self.assertEqual(self.poll(), [METHODS[index + 1]])
        self.start(4)
        self.assertEqual(self.poll(), [])

    def test_command_and_config_drift(self):
        old = ["python", "-u", "train.py", "--tasks", *V4_TASKS, "--name", SP,
               "--tr-rank", "4", "--layer-routing", "shared_private", "--tr-rank", "4",
               "--seed", "42", "--split-seed", "42", "--gpu", "GPU-six", "--compute", "grouped_uv",
               "--method", "matrix_tr", "--sharing", "ffn_cross", "--no-early-stopping",
               "--output-mode", "numeric_expectation", "--selection-mode", "equal_relative",
               "--save-root", "/tmp", "--data-root", "/tmp", "--split-manifest", "/tmp/fold"]
        def config(cmd):
            data = launcher.parse_config(cmd[3:])[0].to_dict()
            data["tasks"] = list(data["tasks"])
            return data
        for method in (SP, SHARED, R3):
            cmd = launcher.command(old, self.root, "42", self.root, method)
            self.assertEqual(cmd.count("--tr-rank"), 1)
            self.assertEqual(config(cmd)["tr_rank"], 3 if method == R3 else 4)
            self.assertEqual(config(cmd)["layer_routing"], "none" if method == SHARED else "shared_private")
            launcher.check_config(config(cmd), config(old), self.root, "42", self.root, method, "GPU-six")
            with self.assertRaises(ValueError):
                launcher.check_config(dict(config(cmd), batch_size=16), config(old),
                                      self.root, "42", self.root, method, "GPU-six")
