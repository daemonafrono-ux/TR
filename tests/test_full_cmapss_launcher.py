"""Batch 006 commands, frozen preparation, reporting and fault tolerance on CPU."""

from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_four_seed_comparison as original
import run_full_cmapss_comparison as launcher
from trcore.config import parse_config


class FullCMAPSSLauncherTests(unittest.TestCase):
    def summary(self, value=0):
        return {"status": "completed", "early_stopped": True, "best_checkpoint": {"epoch": 2, "step": 4},
                "epochs_completed": 3, "optimizer_steps": 6, "trainable_parameters": 450000,
                "peak_allocated_gib": 1.0, "training_seconds": 12 + value,
                "mean_training_seconds_per_epoch": 4, "mean_training_seconds_per_step": 2,
                "training_loop_including_eval_save_seconds": 20, "test_seconds": 2,
                "total_experiment_seconds": 24, "task_steps": dict.fromkeys(launcher.TASKS, 2),
                "test_metrics": {"cwru-12k-4": {"f1": value, "acc": 90}, "psm-old": {"f1": value},
                                 "cmapss-full": {"rmse": 30 - value}}}

    def test_exact_protocol_flags_and_counterbalanced_orders(self):
        self.assertEqual(launcher.LANES, {
            7: (3, ("ffn_cross_grouped_uv", "ffn_cross_grouped_uv_teacher", "lora16", "lora1", "shared_private_uv")),
            42: (4, ("lora16", "shared_private_uv", "ffn_cross_grouped_uv", "ffn_cross_grouped_uv_teacher", "lora1")),
            3407: (5, ("lora1", "ffn_cross_grouped_uv", "shared_private_uv", "lora16", "ffn_cross_grouped_uv_teacher")),
            2025: (6, ("shared_private_uv", "lora1", "ffn_cross_grouped_uv_teacher", "ffn_cross_grouped_uv", "lora16")),
        })
        previous, _ = parse_config(original.COMMON)
        baseline, _ = parse_config(launcher.COMMON)
        old = previous.to_dict()
        new = baseline.to_dict()
        self.assertEqual(set(launcher.TASKS), set(new.pop("tasks")))
        old.pop("tasks")
        self.assertEqual(old, new)
        for method, flags in launcher.METHODS.items():
            config, _ = parse_config([*launcher.COMMON, *flags])
            self.assertEqual(config.teacher, method == launcher.TEACHER)
            self.assertEqual(config.tr_rank, 4)
            self.assertEqual(config.layer_routing, "shared_private" if method == "shared_private_uv" else "none")
            if method.startswith("lora"):
                self.assertEqual(config.method, method)
                self.assertEqual(config.lora_alpha, {"lora16": 32, "lora1": 2}[method])
            else:
                self.assertEqual(config.method, "matrix_tr")
                self.assertEqual(config.sharing, "ffn_cross")
                self.assertEqual(config.compute, "uv" if method == "shared_private_uv" else "grouped_uv")

    def test_prepare_freezes_modules_and_one_manifest_per_seed_without_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            batch = root / "save/006_fixture"
            (root / "trcore").mkdir()
            for filename in ("teacher.py", "layer_routing.py", "config.py", "data.py", "engine.py"):
                (root / "trcore" / filename).write_text(f"# {filename}\n")
            for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt",
                             "run_four_seed_comparison.py", "run_full_cmapss_comparison.py"):
                (root / filename).write_text(f"# {filename}\n")
            manifest = {"seed": 7, "tasks": {task: {} for task in launcher.TASKS}}

            def data(config):
                return {"train": dict.fromkeys(launcher.TASKS, [0, 1])}, {**manifest, "seed": config.seed}, {}, 28

            with patch.object(launcher, "ROOT", root), patch.object(launcher, "DATA_ROOT", root / "data/full-cmapss"), \
                    patch.object(launcher, "smi", side_effect=lambda gpu, _: [(f"GPU-{gpu}",)]), \
                    patch("trcore.data.load_data", side_effect=data) as load, \
                    patch("trcore.model.dependency_info", return_value={}), \
                    patch.object(launcher.subprocess, "Popen", side_effect=AssertionError("Preparation must not launch")):
                plan = launcher.prepare(batch)
            self.assertEqual(load.call_count, 4)
            self.assertTrue(plan["ignore_gpu_idle"])
            self.assertEqual(plan["gpu_sample_seconds"], 30)
            self.assertIn("trcore/teacher.py", plan["runtime_sha256"])
            self.assertIn("trcore/layer_routing.py", plan["runtime_sha256"])
            for seed, lane in plan["seeds"].items():
                manifest_path = batch / f"seed{seed}/validation_manifest.json"
                self.assertEqual(launcher.digest(manifest_path), lane["split_sha256"])
                for command in lane["commands"].values():
                    self.assertEqual(command[0], str(root / ".venv/bin/python"))
                    self.assertEqual(command[command.index("--split-manifest") + 1], str(manifest_path))
                self.assertEqual(launcher.read(batch / f"seed{seed}/queue_status.json")["status"], "prepared")
            self.assertFalse(launcher.read(batch / "summary.json")["finished"])
            self.assertTrue((batch / "per_seed.csv").exists())

    def test_incremental_and_concurrent_summary_aggregation(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary)
            plan = {"seeds": {}}
            for seed, (gpu, order) in launcher.LANES.items():
                plan["seeds"][str(seed)] = {"order": order}
                folder = batch / f"seed{seed}"
                folder.mkdir()
                launcher.write(folder / "queue_status.json", {"gpu": gpu, "completed": [], "failed": []})
            empty = launcher.summarize(plan, batch)
            self.assertFalse(empty["complete"])
            self.assertEqual(empty["aggregate"], {})
            for index, (seed, (gpu, order)) in enumerate(launcher.LANES.items()):
                completed = []
                for method in order:
                    run = batch / f"seed{seed}" / method
                    run.mkdir()
                    launcher.write(run / "experiment_summary.json", self.summary(index))
                    if index == 0:
                        launcher.write(run / "compute_profile.json", {"tasks": {
                            task: {"supported_forward_backward_flops": 1e9} for task in launcher.TASKS}})
                    completed.append({"method": method, "run_dir": str(run),
                                      "external_gpu_samples": 0, "gpu_query_errors": 0})
                    launcher.write(batch / f"seed{seed}/queue_status.json", {"gpu": gpu, "completed": completed})
                    result = launcher.summarize(plan, batch)
                    self.assertEqual(result["completed_runs"], index * 5 + len(completed))
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: launcher.summarize(plan, batch), range(12)))
            self.assertTrue(all(item["complete"] for item in results))
            final = launcher.read(batch / "summary.json")
            self.assertTrue(final["finished"])
            for method in launcher.METHODS:
                value = final["aggregate"][method]
                self.assertEqual(value["n_seeds"], 4)
                self.assertEqual(value["cwru-12k-4_f1"]["mean"], 1.5)
                self.assertAlmostEqual(value["cwru-12k-4_f1"]["sample_sd"], (5 / 3)**0.5)
            with (batch / "per_seed.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 20)

    def test_nonzero_exit_continues_all_methods_and_monitor_errors_do_not_block(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary)
            folder = batch / "seed7"
            folder.mkdir()
            order = launcher.LANES[7][1]
            lane = {"gpu": 3, "gpu_uuid": "GPU-3", "order": order, "commands": {m: [m] for m in order}}
            plan = {"ignore_gpu_idle": True, "gpu_sample_seconds": 30, "launch_cwd": str(batch), "seeds": {"7": lane}}
            launcher.write(folder / "queue_status.json", {"status": "prepared", "gpu": 3, "completed": [], "failed": []})
            events, waits = [], []

            class Process:
                pid = 123

                def __init__(self, method):
                    self.method, self.calls = method, 0

                def wait(self, timeout):
                    waits.append(timeout)
                    self.calls += 1
                    if self.calls <= 2:
                        raise subprocess.TimeoutExpired(self.method, timeout)
                    return 17 if self.method == order[0] else 0

            def start(command, **kwargs):
                method = command[0]
                events.append(("start", method))
                if method != order[0]:
                    run = folder / f"001_{method}_seed7_fixture"
                    run.mkdir()
                    launcher.write(run / "experiment_summary.json", self.summary())
                return Process(method)

            def observe(lane, log, phase, method, pid):
                events.append(("sample", method))
                count = sum(event == ("sample", method) for event in events)
                return {"external_pids": [999]} if count == 1 else {"error": "nvidia-smi unavailable"}

            with patch.object(launcher.subprocess, "Popen", side_effect=start), \
                    patch.object(launcher, "sample", side_effect=observe), \
                    patch.object(launcher, "summarize", wraps=launcher.summarize) as summaries:
                state = launcher.worker(batch, 7, plan)
            self.assertEqual([method for event, method in events if event == "start"], list(order))
            self.assertEqual(events[0], ("start", order[0]))
            self.assertEqual(set(waits), {30})
            self.assertEqual(summaries.call_count, 5)
            self.assertEqual(state["status"], "completed_with_failures")
            self.assertEqual(len(state["completed"]), 4)
            self.assertEqual(len(state["failed"]), 1)
            self.assertEqual(state["failed"][0]["returncode"], 17)
            self.assertTrue(Path(state["failed"][0]["log_path"]).is_file())
            for job in state["failed"] + state["completed"]:
                self.assertEqual(job["external_gpu_samples"], 1)
                self.assertEqual(job["gpu_query_errors"], 1)
            result = launcher.read(batch / "summary.json")
            self.assertTrue(result["finished"])
            self.assertFalse(result["complete"])
            self.assertEqual(result["failed_runs"], 1)

    def test_monitor_exception_reaps_child_before_starting_next_method(self):
        for needs_kill in (False, True):
            with self.subTest(needs_kill=needs_kill), tempfile.TemporaryDirectory() as temporary:
                batch = Path(temporary)
                folder = batch / "seed7"
                folder.mkdir()
                order = (launcher.BASELINE, "lora1")
                lane = {"gpu": 3, "gpu_uuid": "GPU-3", "order": order, "commands": {m: [m] for m in order}}
                plan = {"ignore_gpu_idle": True, "gpu_sample_seconds": 30, "launch_cwd": str(batch), "seeds": {"7": lane}}
                launcher.write(folder / "queue_status.json", {"status": "prepared", "gpu": 3,
                                                              "completed": [], "failed": []})
                events, children = [], []

                class Process:
                    pid = 123

                    def __init__(self, method):
                        self.method, self.alive, self.reaped = method, True, False
                        self.code = None

                    def poll(self):
                        return None if self.alive else self.code

                    def terminate(self):
                        events.append(("terminate", self.method))
                        if not needs_kill:
                            self.alive, self.code = False, -15

                    def kill(self):
                        events.append(("kill", self.method))
                        self.alive, self.code = False, -9

                    def wait(self, timeout):
                        if self.method == order[1]:
                            self.alive, self.code = False, 0
                        if self.alive:
                            raise subprocess.TimeoutExpired(self.method, timeout)
                        events.append(("reaped", self.method))
                        self.reaped = True
                        return self.code

                def start(command, **kwargs):
                    method = command[0]
                    self.assertTrue(all(child.reaped and not child.alive for child in children))
                    events.append(("start", method))
                    if method == order[1]:
                        run = folder / f"001_{method}_seed7_fixture"
                        run.mkdir()
                        launcher.write(run / "experiment_summary.json", self.summary())
                    child = Process(method)
                    children.append(child)
                    return child

                with patch.object(launcher.subprocess, "Popen", side_effect=start), \
                        patch.object(launcher, "sample", side_effect=RuntimeError("monitor failed")):
                    state = launcher.worker(batch, 7, plan)
                self.assertLess(events.index(("reaped", order[0])), events.index(("start", order[1])))
                self.assertIn(("terminate", order[0]), events)
                self.assertEqual(("kill", order[0]) in events, needs_kill)
                self.assertEqual(state["failed"][0]["returncode"], -9 if needs_kill else -15)
                self.assertIn("monitor failed", state["failed"][0]["error"])
                self.assertEqual([job["method"] for job in state["completed"]], [order[1]])


if __name__ == "__main__":
    unittest.main()
