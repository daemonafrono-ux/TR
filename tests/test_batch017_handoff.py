"""CPU-only tests for the global 016 DPCC gate and per-GPU handoff to 017."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_batch017 as launcher
from batch015_report import CODED, LEGACY_METHODS, R1, SP
from batch016_report import DPCC
from run_data_v2_comparison import read, write


class Batch017HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "016"
        self.dpcc = self.ref / "dpcc"
        self.r1 = self.ref / "sp_tr1"
        self.summary = self.dpcc / "summary.json"
        self.lanes = {s: dict(gpu=g, gpu_uuid=f"GPU-{g}") for s, g in launcher.previous.base.GPUS.items()}
        self.plan = dict(reference_batch=str(self.ref), batch_dir=str(Path(tmp.name) / "017"),
                         seeds=self.lanes, concurrency_per_gpu=5, epochs=100, expected_runs=28,
                         idle_policy=dict(poll_seconds=15))
        self.runs = []
        for seed, lane in self.lanes.items():
            run = self.ref / f"seed{seed}/006_{DPCC}_seed{seed}_test"
            run.mkdir(parents=True)
            job = dict(lane, pid=100 + lane["gpu"], method=DPCC, returncode=0, run_dir=str(run))
            self.save_queue(self.dpcc, seed, [DPCC], completed=[job])
            self.runs.append(dict(method=DPCC, seed=int(seed), gpu=lane["gpu"], epochs=100, run_dir=str(run)))
        self.report(self.runs)

    def report(self, rows):
        # The DPCC report also tracks the original 016 methods, which can still be running.
        write(self.summary, dict(complete=False, finished=False, expected_runs=24,
                                 completed_runs=len(rows), failed_runs=0, runs=rows, failed=[]))

    def save_queue(self, root, seed, order, *, active=None, completed=None):
        path = root / f"seed{seed}/queue_status.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, dict(self.lanes[seed], seed=int(seed), order=list(order), failed=[],
                         active_jobs=active or {}, completed=completed or [],
                         status="running" if active else "completed"))

    def test_all_four_dpcc_rows_required_independently_of_other_methods(self):
        self.assertTrue(launcher.dpcc_finished(self.plan))
        for row in self.runs:
            with self.subTest(seed=row["seed"]):
                other = [r for r in self.runs if r is not row]
                self.report([*other, dict(row, method=SP)])
                self.assertFalse(launcher.dpcc_finished(self.plan))
        self.report([*self.runs, self.runs[0]])
        self.assertFalse(launcher.dpcc_finished(self.plan))
        self.report([*self.runs, dict(self.runs[0], method=SP)])
        self.assertTrue(launcher.dpcc_finished(self.plan))
        self.summary.unlink()
        self.assertFalse(launcher.dpcc_finished(self.plan))

    def test_stale_summary_cannot_promote_running_failed_or_pending_queue(self):
        path = self.dpcc / "seed42/queue_status.json"
        original = read(path)
        job = original["completed"][0]
        for update in (dict(status="running", completed=[], active_jobs={DPCC: job}),
                       dict(status="completed_with_failures", completed=[], failed=[dict(job, returncode=1)]),
                       dict(status="prepared", completed=[]), dict(status="running"),
                       dict(completed=[dict(job, returncode=1)]), dict(gpu=3), dict(gpu_uuid="GPU-3")):
            with self.subTest(update=update):
                write(path, dict(original, **update))
                self.assertFalse(launcher.dpcc_finished(self.plan))
        write(path, original)
        self.assertTrue(launcher.dpcc_finished(self.plan))

    def test_rows_must_match_gpu_epoch_and_completed_run(self):
        for update in (dict(gpu=99), dict(epochs=99), dict(run_dir="other-run"), dict(seed=999)):
            with self.subTest(update=update):
                self.report([dict(self.runs[0], **update), *self.runs[1:]])
                self.assertFalse(launcher.dpcc_finished(self.plan))

    def test_wait_records_handoff_and_stops_on_fourth_completed_seed(self):
        batch = Path(self.plan["batch_dir"])
        batch.mkdir()
        self.report(self.runs[:-1])

        def finish_last_seed(seconds):
            self.assertEqual(sleep.call_count, 1, "Should stop once the fourth seed appears")
            self.assertEqual(seconds, self.plan["idle_policy"]["poll_seconds"])
            status = read(batch / "scheduler.json")
            self.assertEqual(status, read(batch / "handoff.json"))
            self.assertEqual(status["status"], "waiting_for_016_dpcc")
            self.assertEqual(status["queued_runs"], 28)
            self.assertEqual(status["active"], {})
            self.report(self.runs)

        with patch.object(launcher.time, "sleep", side_effect=finish_last_seed) as sleep:
            launcher.wait_for_dpcc(batch, self.plan)
        sleep.assert_called_once()
        ready = read(batch / "handoff.json")
        self.assertEqual(ready, read(batch / "scheduler.json"))
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["trigger_seeds"], dict.fromkeys(self.lanes, "completed"))
        self.assertEqual({p.name for p in batch.iterdir()}, {"scheduler.json", "handoff.json"})

    def prepare_overlap(self):
        self.save_queue(self.ref, "7", LEGACY_METHODS, active={SP: dict(pid=201)},
                        completed=[dict(method=m) for m in LEGACY_METHODS if m != SP])
        self.save_queue(self.ref / "stack_sign", "7", [CODED], active={CODED: dict(pid=202)})
        self.current = dict(self.lanes["7"], seed=7, order=list(launcher.METHODS),
                            active_jobs={SP: dict(pid=301)}, completed=[], failed=[])
        self.gpu = dict(index=3, uuid="GPU-3", memory_free_mib=26500, pids=[201, 202, 301])
        self.live = self.enterContext(patch.object(launcher.queue, "live_job", return_value=False))
        self.check = self.enterContext(patch.object(launcher.previous, "wait_reason", return_value=None))

    def reason(self):
        return launcher.wait_reason(self.plan, "7", self.current, self.gpu, {})

    def test_sp_tr1_occupies_a_slot_only_in_016(self):
        self.prepare_overlap()
        self.assertEqual(len(self.current["order"]), 7)
        self.assertNotIn(R1, self.current["order"])
        self.assertIsNone(self.reason())
        self.assertEqual(set(self.check.call_args.args[3]["active_jobs"]), {SP, CODED})
        self.save_queue(self.r1, "7", [R1], active={R1: dict(pid=203)})
        write(self.r1 / "group_config.json", self.plan)
        self.gpu["pids"].append(203)
        self.assertIsNone(self.reason())
        plan, _, current, old, _, _ = self.check.call_args.args
        self.assertEqual(plan["concurrency_per_gpu"], 5)
        self.assertEqual(current["active_jobs"], {SP: dict(pid=301)})
        self.assertEqual(old["active_jobs"], {SP: dict(pid=201), CODED: dict(pid=202), R1: dict(pid=203)})
        self.current["active_jobs"][DPCC] = dict(pid=302)
        self.gpu["pids"].append(302)
        self.check.reset_mock()
        self.assertEqual(self.reason(), "waiting_for_slot")
        self.check.assert_not_called()

    def test_pending_or_untracked_sp_tr1_blocks_017(self):
        self.prepare_overlap()
        self.save_queue(self.r1, "7", [R1])
        write(self.r1 / "group_config.json", self.plan)
        self.assertEqual(self.reason(), "waiting_for_016_dispatch")
        self.save_queue(self.r1, "7", [R1], completed=[dict(method=R1)])
        self.gpu["pids"].append(203)
        trainer = self.ref / "runtime_sp_tr1/train.py"
        self.live.side_effect = lambda root, pid, script=None: pid == 203 and script == trainer
        self.assertEqual(self.reason(), "waiting_for_untracked_016")
        self.check.assert_not_called()
