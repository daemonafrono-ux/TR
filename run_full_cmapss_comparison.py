"""006: full C-MAPSS, five methods and four immediately running GPU lanes.

Preparation freezes the runtime and four shared validation manifests; it never
starts training. Only the explicit ``run`` subcommand starts the GPU batch.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
from threading import Lock

from run_four_seed_comparison import ROOT, now, read, sample, smi, write
from trcore.config import parse_config
from trcore.data import digest

BATCH = ROOT / "save/006_FullCMAPSS_5methods_4seeds"
DATA_ROOT = ROOT / "data/full-cmapss"
TASKS = ("cwru-12k-4", "cmapss-full", "psm-old")
BASELINE = "ffn_cross_grouped_uv"
TEACHER = "ffn_cross_grouped_uv_teacher"
METHODS = {
    BASELINE: ("--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv", "--tr-rank", "4"),
    TEACHER: ("--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv", "--tr-rank", "4", "--teacher"),
    "lora16": ("--method", "lora16", "--lora-alpha", "32"),
    "lora1": ("--method", "lora1", "--lora-alpha", "2"),
    "shared_private_uv": ("--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv", "--tr-rank", "4",
                          "--layer-routing", "shared_private"),
}
LANES = {
    7: (3, (BASELINE, TEACHER, "lora16", "lora1", "shared_private_uv")),
    42: (4, ("lora16", "shared_private_uv", BASELINE, TEACHER, "lora1")),
    3407: (5, ("lora1", BASELINE, "shared_private_uv", "lora16", TEACHER)),
    2025: (6, ("shared_private_uv", "lora1", TEACHER, BASELINE, "lora16")),
}
COMMON = (
    "--tasks", *TASKS, "--output-mode", "hybrid", "--epochs", "100",
    "--early-stopping", "--patience", "10", "--min-epochs", "20", "--min-delta", "0.001",
    "--balance-weight", "0.1", "--batch-size", "64", "--eval-batch-size", "128",
    "--learning-rate", "0.0003", "--warmup-ratio", "0.1", "--weight-decay", "0.01",
    "--adapter-dropout", "0.1", "--cross-kv-dropout", "independent", "--tr-rank", "4",
    "--tr-scale", "1", "--sampling", "softmax_size", "--validation-ratio", "0.2",
    "--prompt-length", "128", "--target-length", "6", "--keep-checkpoints", "3", "--profile-flops",
)
SUMMARY_LOCK = Lock()


def method_flags(batch, seed, gpu, method):
    return [*COMMON, "--seed", str(seed), "--split-seed", str(seed),
            "--split-manifest", str(batch / f"seed{seed}/validation_manifest.json"),
            "--data-root", str(DATA_ROOT), "--model-path", str(ROOT / "models/t5-base"),
            "--save-root", str(batch / f"seed{seed}"), "--gpu", str(gpu),
            *METHODS[method], "--name", method]


def prepare(batch=BATCH, gpus=(3, 4, 5, 6)):
    from trcore.data import load_data
    from trcore.model import dependency_info

    batch = Path(batch).absolute()
    if batch.exists():
        raise FileExistsError(f"Refusing to replace {batch}")
    if len(gpus) != len(LANES) or len(set(gpus)) != len(gpus) or any(gpu < 0 for gpu in gpus):
        raise ValueError("Specify four distinct nonnegative GPU indices")
    runtime = batch / "runtime"
    plan = {"protocol": "tr-clean-v1", "created": now(), "launch_cwd": str(ROOT),
            "data_root": str(DATA_ROOT), "tasks": list(TASKS), "library_versions": dependency_info(),
            "ignore_gpu_idle": True, "gpu_sample_seconds": 30,
            "failure_policy": "Record each failed method and immediately continue the lane.", "seeds": {}}
    manifests = {}
    for (seed, (_, order)), gpu in zip(LANES.items(), gpus, strict=True):
        [(uuid,)] = smi(gpu, "--query-gpu=uuid")
        commands = {}
        for method in order:
            flags = method_flags(batch, seed, uuid, method)
            config, _ = parse_config(flags)
            if method == order[0]:
                # The prepared manifest does not exist yet; build it once per seed.
                config.split_manifest = None
                datasets, manifests[seed], _, width = load_data(config)
                if width != 28:
                    raise ValueError(f"Batch 006 requires input_dim=28, got {width}")
                print(f"seed{seed}: verified train sizes "
                      f"{ {task: len(ds) for task, ds in datasets['train'].items()} }", flush=True)
            commands[method] = [str(ROOT / ".venv/bin/python"), "-u", str(runtime / "train.py"), *flags]
        plan["seeds"][str(seed)] = {"gpu": gpu, "gpu_uuid": uuid, "order": list(order), "commands": commands}
    if len({lane["gpu_uuid"] for lane in plan["seeds"].values()}) != len(LANES):
        raise ValueError("GPU lanes must resolve to four distinct UUIDs")
    batch.mkdir(parents=True)
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt",
                     "run_four_seed_comparison.py", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)
    for required in ("teacher.py", "layer_routing.py"):
        if not (runtime / "trcore" / required).is_file():
            raise FileNotFoundError(f"Missing required frozen module: {required}")
    plan["runtime_sha256"] = {str(path.relative_to(runtime)): digest(path)
                              for path in sorted(runtime.rglob("*")) if path.is_file()}
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        folder.mkdir()
        manifest = folder / "validation_manifest.json"
        write(manifest, manifests[int(seed)])
        lane["split_sha256"] = digest(manifest)
        write(folder / "queue_status.json", {"status": "prepared", "seed": int(seed), "gpu": lane["gpu"],
                                             "order": lane["order"], "completed": [], "failed": [], "updated": now()})
    write(batch / "group_config.json", plan)
    summarize(plan, batch)
    print(f"Prepared {batch}; no training started by prepare.", flush=True)
    return plan


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    keys = list(dict.fromkeys(key for row in rows for key in row)) or ["seed", "gpu", "method", "run_dir"]
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def result_row(run, seed, method, gpu, **monitor):
    summary = read(run / "experiment_summary.json")
    row = {"seed": int(seed), "gpu": gpu, "method": method, "run_dir": str(run),
           "early_stopped": summary["early_stopped"], "best_epoch": summary["best_checkpoint"]["epoch"],
           "best_step": summary["best_checkpoint"]["step"], "epochs": summary["epochs_completed"],
           "steps": summary["optimizer_steps"], **monitor}
    for key in ("trainable_parameters", "peak_allocated_gib", "training_seconds",
                "mean_training_seconds_per_epoch", "mean_training_seconds_per_step",
                "training_loop_including_eval_save_seconds", "test_seconds", "total_experiment_seconds"):
        row[key] = summary[key]
    profile_path = run / "compute_profile.json"
    if profile_path.is_file():
        profile = read(profile_path)["tasks"]
        row["supported_fwd_bwd_gflops_per_step"] = sum(
            profile[task]["supported_forward_backward_flops"] * count
            for task, count in summary["task_steps"].items()) / row["steps"] / 1e9
    for task, metrics in summary["test_metrics"].items():
        row.update({f"{task}_{key}": value for key, value in metrics.items()})
    return row


def aggregate(rows):
    if not rows:
        return {"n_seeds": 0}
    keys = sorted(set.intersection(*(set(row) for row in rows)) - {"seed", "gpu"})
    return {"n_seeds": len(rows), **{
        key: {"mean": mean(row[key] for row in rows),
              "sample_sd": stdev(row[key] for row in rows) if len(rows) > 1 else None}
        for key in keys if all(type(row[key]) in (int, float) for row in rows)}}


def summarize(plan, batch=BATCH):
    # Every worker calls this after every method; protect the shared temp files.
    with SUMMARY_LOCK:
        rows, failed = [], []
        for seed in plan["seeds"]:
            state = read(batch / f"seed{seed}/queue_status.json")
            for job in state["completed"]:
                rows.append(result_row(Path(job["run_dir"]), seed, job["method"], state["gpu"],
                                       external_gpu_samples=job["external_gpu_samples"],
                                       gpu_query_errors=job["gpu_query_errors"]))
            failed.extend({"seed": int(seed), "gpu": state["gpu"], **job} for job in state.get("failed", []))
        expected = sum(len(lane["order"]) for lane in plan["seeds"].values())
        summary = {"complete": len(rows) == expected, "finished": len(rows) + len(failed) == expected,
                   "expected_runs": expected, "completed_runs": len(rows), "failed_runs": len(failed),
                   "runs": rows, "failed": failed,
                   "aggregate": {method: aggregate(values) for method in METHODS
                                 if (values := [row for row in rows if row["method"] == method])},
                   "ignore_gpu_idle": True,
                   "timing_note": "Within-seed methods share a GPU and never wait for idle. Check external_gpu_samples and gpu_query_errors; total time also depends on early stopping."}
        write_csv(batch / "per_seed.csv", rows)
        write(batch / "summary.json", summary)
        return summary


def reap_child(process):
    """Stop only this lane's child and reap it before another method can start."""
    if process.poll() is None:
        process.terminate()
        try:
            return process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    return process.wait(timeout=10)


def worker(batch, seed, plan=None):
    plan = read(batch / "group_config.json") if plan is None else plan
    if plan.get("ignore_gpu_idle") is not True:
        raise ValueError("Batch 006 requires ignore_gpu_idle=True")
    lane = plan["seeds"][str(seed)]
    folder = batch / f"seed{seed}"
    path = folder / "queue_status.json"
    state = read(path)
    if state["status"] != "prepared":
        raise RuntimeError(f"Refusing to relaunch lane in state {state['status']}")
    state.setdefault("failed", [])

    def update(status, **values):
        state.update(status=status, updated=now(), **values)
        write(path, state)

    with (folder / "gpu_samples.jsonl").open("a", encoding="utf-8") as log:
        for method in lane["order"]:
            print(f"{now()} seed{seed} GPU{lane['gpu']}: starting {method}", flush=True)
            monitor = {"external_gpu_samples": 0, "gpu_query_errors": 0}
            returncode, failure = None, None
            process = None
            launch_log = folder / f"{method}.launch.log"
            update("starting", method=method, training_pid=None, run_dir=None, **monitor)
            try:
                # There is deliberately no GPU observation or idle gate before Popen.
                with launch_log.open("x", encoding="utf-8") as stream:
                    process = subprocess.Popen(lane["commands"][method], cwd=plan["launch_cwd"], stdout=stream,
                                               stderr=subprocess.STDOUT)
                    update("running", training_pid=process.pid, started_method=now())
                    while True:
                        try:
                            returncode = process.wait(timeout=plan["gpu_sample_seconds"])
                            break
                        except subprocess.TimeoutExpired:
                            observation = sample(lane, log, "run", method, process.pid)
                            monitor["external_gpu_samples"] += bool(observation.get("external_pids"))
                            monitor["gpu_query_errors"] += "error" in observation
                            update("running", gpu_observation=observation, **monitor)
                runs = sorted(folder.glob(f"[0-9]*_{method}_seed{seed}_*"))
                if returncode != 0 or len(runs) != 1 or not (runs[0] / "experiment_summary.json").is_file():
                    failure = f"{method} did not complete (exit={returncode}, run directories={len(runs)})"
                elif read(runs[0] / "experiment_summary.json").get("status") != "completed":
                    failure = f"{method} experiment summary does not mark completion"
                else:
                    # Validate report fields before adding to the successful-job list.
                    result_row(runs[0], seed, method, lane["gpu"], **monitor)
                    state["completed"].append({"method": method, "run_dir": str(runs[0]), "returncode": returncode,
                                               "log_path": str(launch_log), "ended": now(), **monitor})
            except Exception as error:
                failure = f"{type(error).__name__}: {error}"
                if process is not None:
                    # A monitor/state-write error can happen while training is
                    # alive. Never overlap the next method with that child.
                    returncode = reap_child(process)
            if failure is not None:
                state["failed"].append({"method": method, "returncode": returncode, "log_path": str(launch_log),
                                        "error": failure, "ended": now(), **monitor})
                print(f"seed{seed}: {failure}; continuing to the next method.", flush=True)
            update("between_methods", training_pid=None, **monitor)
            summarize(plan, batch)
        update("completed_with_failures" if state["failed"] else "completed", method=None, training_pid=None)
    return state


def run(batch=BATCH):
    batch = Path(batch).absolute()
    plan = read(batch / "group_config.json")
    if plan.get("ignore_gpu_idle") is not True or plan.get("gpu_sample_seconds") != 30:
        raise ValueError("Batch 006 requires immediate launch and 30-second GPU sampling")
    for relative, expected in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / relative) != expected:
            raise ValueError(f"Frozen runtime changed: {relative}")
    for seed, lane in plan["seeds"].items():
        if read(batch / f"seed{seed}/queue_status.json")["status"] != "prepared":
            raise RuntimeError(f"Refusing to relaunch seed{seed}; all lanes must be prepared")
        if digest(batch / f"seed{seed}/validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"Prepared manifest changed: seed{seed}")
        for method, command in lane["commands"].items():
            expected = [str(ROOT / ".venv/bin/python"), "-u", str(batch / "runtime/train.py"),
                        *method_flags(batch, int(seed), lane["gpu_uuid"], method)]
            if command != expected:
                raise ValueError(f"Prepared command changed: seed{seed}/{method}")
            parse_config(command[3:])
    failures = []
    with ThreadPoolExecutor(max_workers=len(plan["seeds"])) as pool:
        jobs = {pool.submit(worker, batch, int(seed), plan): seed for seed in plan["seeds"]}
        for job in as_completed(jobs):
            try:
                state = job.result()
                failures.extend((jobs[job], item["method"], item["error"]) for item in state["failed"])
            except Exception as error:
                failures.append((jobs[job], str(error)))
    summarize(plan, batch)
    if failures:
        raise RuntimeError(f"Batch finished with failures: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run", "status", "summarize"):
        command = commands.add_parser(action)
        command.add_argument("--batch", type=Path, default=BATCH)
        if action == "prepare":
            command.add_argument("--gpus", type=int, nargs=4, default=[3, 4, 5, 6])
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, args.gpus)
    elif args.action == "run":
        run(batch)
    else:
        plan = read(batch / "group_config.json")
        if args.action == "summarize":
            summarize(plan, batch)
        else:
            for seed in plan["seeds"]:
                state = read(batch / f"seed{seed}/queue_status.json")
                print(f"seed{seed} GPU{state['gpu']} | {state['status']} | {state.get('method') or '-'} | "
                      f"{len(state['completed'])}/5 completed, {len(state.get('failed', []))} failed | "
                      f"{state['updated']} | GPU: {state.get('gpu_observation', {})}")


if __name__ == "__main__":
    main()
