"""Prepare and supervise the first full clean-TR comparison (one lane per GPU)."""

import argparse
import csv
from datetime import datetime
import io
import json
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BATCH = ROOT / "save/001_LoRA16_FFNcross_UV_GroupedUV_4seeds"
REFERENCE = ROOT.parent / "TensorRing/save/043_Multimethod_train_val_test"
ORDERS = {
    7: (4, 7, ("lora16", "ffn_cross_uv", "ffn_cross_grouped_uv")),
    42: (5, 42, ("ffn_cross_uv", "ffn_cross_grouped_uv", "lora16")),
    3407: (6, 123, ("ffn_cross_grouped_uv", "lora16", "ffn_cross_uv")),
    2025: (7, 202, ("ffn_cross_grouped_uv", "ffn_cross_uv", "lora16")),
}
METHODS = {
    "lora16": ("--method", "lora16", "--lora-alpha", "32"),
    "ffn_cross_uv": ("--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv"),
    "ffn_cross_grouped_uv": ("--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv"),
}
COMMON = (
    "--tasks", "cwru", "cmapss", "psm", "--output-mode", "hybrid", "--epochs", "100",
    "--early-stopping", "--patience", "10", "--min-epochs", "20", "--min-delta", "0.001",
    "--balance-weight", "0.1", "--batch-size", "64", "--eval-batch-size", "128",
    "--learning-rate", "0.0003", "--warmup-ratio", "0.1", "--weight-decay", "0.01",
    "--adapter-dropout", "0.1", "--cross-kv-dropout", "independent", "--tr-rank", "4",
    "--tr-scale", "1", "--sampling", "softmax_size", "--validation-ratio", "0.2",
    "--prompt-length", "128", "--target-length", "6", "--keep-checkpoints", "3", "--profile-flops",
)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def smi(uuid, query):
    result = subprocess.check_output(["nvidia-smi", "-i", str(uuid), query, "--format=csv,noheader,nounits"],
                                     text=True, timeout=15)
    return [row for row in csv.reader(io.StringIO(result), skipinitialspace=True) if row]


def observe(uuid):
    [(index, name, memory, util)] = smi(uuid, "--query-gpu=index,name,memory.used,utilization.gpu")
    pids = [int(row[0]) for row in smi(uuid, "--query-compute-apps=pid")]
    return {"index": int(index), "name": name, "memory_mib": int(memory), "util_pct": int(util), "pids": sorted(pids)}


def proc_start(pid):
    try:
        # Linux /proc/stat field 22, ignoring spaces in the process name.
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def prepare(batch, ttt_batch, ttt_launcher_pid):
    from trcore.config import parse_config
    from trcore.data import load_data
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(f"Refusing to replace {batch}")
    runtime = batch / "runtime"
    launcher_start = proc_start(ttt_launcher_pid)
    plan = {"protocol": "tr-clean-v1", "created": now(), "launch_cwd": str(ROOT),
            "full_training_reference": "TensorRing 043 (LoRA16 and UV), 048 (grouped UV); not the fixed-step 049/053 timing probes",
            "historical_split_root": str(REFERENCE), "library_versions": dependency_info(),
            "ttt_batch": str(ttt_batch), "predecessor_launcher": {"pid": ttt_launcher_pid, "start": launcher_start},
            "idle_policy": {"stable_samples": 3, "poll_seconds": 20, "max_used_mib": 128, "util_pct": 0},
            "seeds": {}}
    for seed, (gpu, ttt_seed, order) in ORDERS.items():
        [(uuid,)] = smi(gpu, "--query-gpu=uuid")
        manifest = REFERENCE / f"seed{seed}/validation_manifest.json"
        ttt_job = ttt_batch / f"ncmapss_ds02_006_ttt_multiscale_moe_seed_{ttt_seed}"
        if not ttt_job.is_dir():
            raise FileNotFoundError(f"Missing predecessor job directory: {ttt_job}")
        seed_dir = batch / f"seed{seed}"
        args = [*COMMON, "--seed", str(seed), "--split-seed", str(seed),
                "--split-manifest", str(seed_dir / "validation_manifest.json"),
                "--data-root", str(ROOT / "data"), "--model-path", str(ROOT / "models/t5-base"),
                "--save-root", str(seed_dir), "--gpu", uuid]
        commands = {}
        for method in order:
            flags = [*args, *METHODS[method], "--name", method]
            config, _ = parse_config(flags)
            if method == order[0]:
                sets, _, _, _ = load_data(config, manifest)
                print(f"seed{seed} GPU{gpu}: verified historical split "
                      f"{ {task: len(ds) for task, ds in sets['train'].items()} }", flush=True)
            commands[method] = [sys.executable, "-u", str(runtime / "train.py"), *flags]
        plan["seeds"][str(seed)] = {"gpu": gpu, "gpu_uuid": uuid, "order": order, "ttt_seed": ttt_seed,
                                   "ttt_done_marker": str(ttt_job / "run_timing.json"),
                                   "source_split": str(manifest), "commands": commands}
    batch.mkdir(parents=True)
    runtime.mkdir()
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        folder.mkdir()
        shutil.copy2(lane["source_split"], folder / "validation_manifest.json")
        write(folder / "queue_status.json", {"seed": int(seed), "gpu": lane["gpu"], "status": "prepared",
                                              "order": lane["order"], "completed": [], "updated": now()})
    write(batch / "group_config.json", plan)
    print(f"Prepared {batch}; no training started by prepare.")


def predecessor_pending(plan, lane):
    if "predecessor_launcher" not in plan:
        return False
    parent = plan["predecessor_launcher"]
    return (not Path(lane["ttt_done_marker"]).is_file() and parent["start"] is not None
            and proc_start(parent["pid"]) == parent["start"])


def sample(lane, log, phase, method, pid=None):
    try:
        result = observe(lane["gpu_uuid"])
        if result["index"] != lane["gpu"]:
            raise RuntimeError("GPU index/UUID mapping changed")
        result["external_pids"] = [p for p in result["pids"] if p != pid] if pid else []
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
        result = {"error": str(error)}
    log.write(json.dumps({"time": now(), "phase": phase, "method": method, "training_pid": pid, **result}) + "\n")
    log.flush()
    return result


def report(batch, plan):
    results = []
    for seed in plan["seeds"]:
        folder = batch / f"seed{seed}"
        status = read(folder / "queue_status.json")
        for job in status["completed"]:
            summary = read(Path(job["run_dir"]) / "experiment_summary.json")
            row = {"seed": int(seed), "method": job["method"], "gpu": status["gpu"],
                   "early_stopped": summary["early_stopped"], "epochs": summary["epochs_completed"],
                   "steps": summary["optimizer_steps"], "best_epoch": summary["best_checkpoint"]["epoch"],
                   "external_gpu_samples": job["external_gpu_samples"], "gpu_query_errors": job["gpu_query_errors"]}
            for key in ("trainable_parameters", "training_seconds", "mean_training_seconds_per_epoch",
                        "mean_training_seconds_per_step", "peak_allocated_gib"):
                row[key] = summary[key]
            for task, metrics in summary["test_metrics"].items():
                for key, value in metrics.items():
                    row[f"{task}_{key}"] = value
            path = Path(job["run_dir"]) / "compute_profile.json"
            if path.is_file():
                profile = read(path)["tasks"]
                row["supported_fwd_bwd_gflops_per_step"] = sum(
                    profile[task]["supported_forward_backward_flops"] * count
                    for task, count in summary["task_steps"].items()) / row["steps"] / 1e9
            results.append(row)
    # Until all lanes finish, status files remain the authoritative live record.
    if len(results) != len(plan["seeds"]) * len(METHODS):
        return
    aggregate = {}
    for method in METHODS:
        rows = [r for r in results if r["method"] == method]
        keys = sorted(set.intersection(*(set(r) for r in rows)) - {"seed", "gpu", "method", "early_stopped"})
        aggregate[method] = {"n_seeds": len(rows), **{
            key: {"mean": mean(r[key] for r in rows), "sample_sd": stdev(r[key] for r in rows)}
            for key in keys if all(isinstance(r[key], (int, float)) for r in rows)}}
    write(batch / "summary.json", {"runs": results, "aggregate": aggregate,
                                  "timing_note": "Within-seed comparisons share a GPU. Check external_gpu_samples/gpu_query_errors before interpreting timing."})


def worker(batch, seed, finalize=report, *, plan_filename="group_config.json",
           status_filename="queue_status.json", gpu_log_filename="gpu_samples.jsonl"):
    plan = read(batch / plan_filename)
    lane = plan["seeds"][str(seed)]
    folder = batch / f"seed{seed}"
    path = folder / status_filename
    state = read(path)
    if state["status"] != "prepared":
        raise RuntimeError(f"Refusing to relaunch lane in state {state['status']}")
    policy = plan["idle_policy"]

    def update(status, **values):
        state.update(status=status, updated=now(), **values)
        write(path, state)

    with (folder / gpu_log_filename).open("a", encoding="utf-8") as log:
        try:
            for method in lane["order"]:
                streak = 0
                while streak < policy["stable_samples"]:
                    observation = sample(lane, log, "wait", method)
                    predecessor_done = not predecessor_pending(plan, lane)
                    idle = (predecessor_done and "error" not in observation and not observation["pids"]
                            and observation["memory_mib"] <= policy["max_used_mib"] and observation["util_pct"] == 0)
                    streak = streak + 1 if idle else 0
                    update("waiting", method=method, training_pid=None, run_dir=None, idle_streak=streak,
                           predecessor_done=predecessor_done, gpu_observation=observation)
                    if streak < policy["stable_samples"]:
                        time.sleep(policy["poll_seconds"])
                print(f"{now()} seed{seed} GPU{lane['gpu']}: starting {method}", flush=True)
                monitor = {"external_gpu_samples": 0, "gpu_query_errors": 0}
                run_dir = None
                with (folder / f"{method}.launch.log").open("x", encoding="utf-8") as stream:
                    process = subprocess.Popen(lane["commands"][method], cwd=plan["launch_cwd"], stdout=stream,
                                               stderr=subprocess.STDOUT)
                    update("running", training_pid=process.pid, started_method=now())
                    while True:
                        try:
                            returncode = process.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            observation = sample(lane, log, "run", method, process.pid)
                            monitor["external_gpu_samples"] += bool(observation.get("external_pids"))
                            monitor["gpu_query_errors"] += "error" in observation
                            runs = sorted(folder.glob(f"[0-9]*_{method}_seed{seed}_*"))
                            run_dir = str(runs[0]) if len(runs) == 1 else None
                            update("running", run_dir=run_dir, gpu_observation=observation, **monitor)
                runs = sorted(folder.glob(f"[0-9]*_{method}_seed{seed}_*"))
                if returncode or len(runs) != 1 or not (runs[0] / "experiment_summary.json").is_file():
                    raise RuntimeError(f"{method} did not complete (exit={returncode}); see {method}.launch.log")
                state["completed"].append({"method": method, "run_dir": str(runs[0]), "ended": now(), **monitor})
                update("between_methods", training_pid=None, run_dir=str(runs[0]), **monitor)
            update("completed", method=None, training_pid=None)
        except BaseException as error:
            update("failed", error=str(error))
            raise
    if finalize is not None:
        finalize(batch, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--ttt-batch", required=True, type=Path)
    setup.add_argument("--ttt-launcher-pid", required=True, type=int)
    for action in ("worker", "status"):
        command = commands.add_parser(action)
        command.add_argument("--batch", type=Path, default=BATCH)
        if action == "worker":
            command.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(BATCH, args.ttt_batch.resolve(), args.ttt_launcher_pid)
    elif args.action == "worker":
        worker(args.batch, args.seed)
    else:
        plan = read(args.batch / "group_config.json")
        for seed in plan["seeds"]:
            state = read(args.batch / f"seed{seed}/queue_status.json")
            print(f"seed{seed} GPU{state['gpu']} | {state['status']} | {state.get('method') or '-'} | "
                  f"{len(state['completed'])}/3 done | {state['updated']} | "
                  f"GPU: {state.get('gpu_observation', {})}")
        report(args.batch, plan)


if __name__ == "__main__":
    main()
