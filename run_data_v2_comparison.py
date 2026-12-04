"""007: data_processed_v2 (cmapss-v2 + cwru-v2 + psm-old), five methods, four seeds.

Protocol matches Batch 006 (tr-clean-v1) identically except for the upgraded v2 dataset.
Supports both multi-GPU parallel lanes (--gpus 0 1 2 3) and single-GPU serial execution
(--gpus 0, required on 24 GiB cards because peak FP32 allocation is ~18.9 GiB per job).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from threading import Lock

from trcore.config import parse_config
from trcore.data import digest

ROOT = Path(__file__).resolve().parent
BATCH = ROOT / "save/007_DataV2_5methods_4seeds"
DATA_ROOT = ROOT / "data/data_processed_v2"
TASKS = ("cwru-v2", "cmapss-v2", "psm-old")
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
SEED_ORDERS = {
    7: (BASELINE, TEACHER, "lora16", "lora1", "shared_private_uv"),
    42: ("lora16", "shared_private_uv", BASELINE, TEACHER, "lora1"),
    3407: ("lora1", BASELINE, "shared_private_uv", "lora16", TEACHER),
    2025: ("shared_private_uv", "lora1", TEACHER, BASELINE, "lora16"),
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


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def smi(gpu_id, query):
    result = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_id), query, "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    return [row for row in csv.reader(io.StringIO(result), skipinitialspace=True) if row]


def observe_gpu(gpu_id):
    [(index, name, mem_used, mem_total, util)] = smi(
        gpu_id, "--query-gpu=index,name,memory.used,memory.total,utilization.gpu")
    return {
        "index": int(index),
        "name": name,
        "memory_used_mib": int(mem_used),
        "memory_total_mib": int(mem_total),
        "util_pct": int(util),
    }


def method_flags(batch, seed, gpu_selector, method):
    return [
        *COMMON, "--seed", str(seed), "--split-seed", str(seed),
        "--split-manifest", str(batch / f"seed{seed}/validation_manifest.json"),
        "--data-root", str(DATA_ROOT), "--model-path", str(ROOT / "models/t5-base"),
        "--save-root", str(batch / f"seed{seed}"), "--gpu", str(gpu_selector),
        *METHODS[method], "--name", method,
    ]


def prepare(batch=BATCH, gpus=(0,), python_exe=None):
    from trcore.data import load_data
    from trcore.model import dependency_info

    batch = Path(batch).absolute()
    if batch.exists():
        raise FileExistsError(f"Refusing to replace existing batch: {batch}")
    python_exe = str(Path(python_exe or sys.executable).resolve())
    if not gpus or any(g < 0 for g in gpus):
        raise ValueError("Provide at least one nonnegative GPU index")
    unique_gpus = list(dict.fromkeys(gpus))
    gpu_meta = {}
    for g in unique_gpus:
        [(uuid,)] = smi(g, "--query-gpu=uuid")
        gpu_meta[g] = {"uuid": uuid, **observe_gpu(g)}

    # Assign seeds round-robin across provided GPUs (e.g. [0] -> all 4 seeds serial on GPU 0).
    seed_list = list(SEED_ORDERS.keys())
    runtime = batch / "runtime"
    plan = {
        "protocol": "tr-clean-v1",
        "batch_name": batch.name,
        "created": now(),
        "launch_cwd": str(ROOT),
        "python_executable": python_exe,
        "data_root": str(DATA_ROOT),
        "tasks": list(TASKS),
        "library_versions": dependency_info(),
        "gpus": {str(g): gpu_meta[g] for g in unique_gpus},
        "concurrency_per_gpu": 1,
        "concurrency_rationale": "Peak FP32 allocation is ~18.9-19.1 GiB per job; on a 24 GiB GPU, concurrency=1 avoids OOM and timing contention.",
        "child_env": ({"TR_CUDA_MEMORY_FRACTION": "0.92", "PYTORCH_CUDA_ALLOC_CONF": "garbage_collection_threshold:0.8"}
                      if os.name == "nt" else {}),
        "gpu_sample_seconds": 30,
        "failure_policy": "Record each failed method and immediately continue the lane.",
        "seeds": {},
    }
    manifests = {}
    for i, seed in enumerate(seed_list):
        gpu = unique_gpus[i % len(unique_gpus)]
        order = SEED_ORDERS[seed]
        commands = {}
        for method in order:
            flags = method_flags(batch, seed, str(gpu), method)
            config, _ = parse_config(flags)
            if method == order[0]:
                config.split_manifest = None
                datasets, manifests[seed], _, width = load_data(config)
                if width != 28:
                    raise ValueError(f"Batch 007 requires input_dim=28, got {width}")
                print(f"seed{seed} (GPU {gpu}): verified train sizes "
                      f"{ {t: len(ds) for t, ds in datasets['train'].items()} }", flush=True)
            commands[method] = [python_exe, "-u", str(runtime / "train.py"), *flags]
        plan["seeds"][str(seed)] = {
            "gpu": gpu,
            "gpu_uuid": gpu_meta[gpu]["uuid"],
            "order": list(order),
            "commands": commands,
        }

    batch.mkdir(parents=True)
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)
    plan["runtime_sha256"] = {
        path.relative_to(runtime).as_posix(): digest(path)
        for path in sorted(runtime.rglob("*")) if path.is_file()
    }
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        folder.mkdir()
        manifest = folder / "validation_manifest.json"
        write(manifest, manifests[int(seed)])
        lane["split_sha256"] = digest(manifest)
        write(folder / "queue_status.json", {
            "status": "prepared",
            "seed": int(seed),
            "gpu": lane["gpu"],
            "order": lane["order"],
            "completed": [],
            "failed": [],
            "updated": now(),
        })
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
    row = {
        "seed": int(seed), "gpu": gpu, "method": method, "run_dir": str(run),
        "early_stopped": summary["early_stopped"],
        "best_epoch": summary["best_checkpoint"]["epoch"],
        "best_step": summary["best_checkpoint"]["step"],
        "epochs": summary["epochs_completed"],
        "steps": summary["optimizer_steps"],
        **monitor,
    }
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
    return {
        "n_seeds": len(rows),
        **{
            key: {
                "mean": mean(row[key] for row in rows),
                "sample_sd": stdev(row[key] for row in rows) if len(rows) > 1 else None,
            }
            for key in keys if all(type(row[key]) in (int, float) for row in rows)
        },
    }


def summarize(plan, batch=BATCH):
    with SUMMARY_LOCK:
        rows, failed = [], []
        for seed in plan["seeds"]:
            state = read(batch / f"seed{seed}/queue_status.json")
            for job in state["completed"]:
                rows.append(result_row(
                    Path(job["run_dir"]), seed, job["method"], state["gpu"],
                    gpu_query_errors=job.get("gpu_query_errors", 0)))
            failed.extend({"seed": int(seed), "gpu": state["gpu"], **job} for job in state.get("failed", []))
        expected = sum(len(lane["order"]) for lane in plan["seeds"].values())
        summary = {
            "complete": len(rows) == expected,
            "finished": len(rows) + len(failed) == expected,
            "expected_runs": expected,
            "completed_runs": len(rows),
            "failed_runs": len(failed),
            "runs": rows,
            "failed": failed,
            "aggregate": {
                method: aggregate(values) for method in METHODS
                if (values := [row for row in rows if row["method"] == method])
            },
        }
        write_csv(batch / "per_seed.csv", rows)
        write(batch / "summary.json", summary)
        return summary


def reap_child(process):
    if process.poll() is None:
        process.terminate()
        try:
            return process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    return process.wait(timeout=10)


def run_seed_lane(batch, seed, plan, resume=False):
    lane = plan["seeds"][str(seed)]
    folder = batch / f"seed{seed}"
    path = folder / "queue_status.json"
    state = read(path)
    if state["status"] != "prepared" and not resume:
        raise RuntimeError(f"Refusing to relaunch seed{seed} in state {state['status']} without --resume")
    state.setdefault("completed", [])
    state.setdefault("failed", [])
    done_methods = {j["method"] for j in state["completed"]}

    def update(status, **values):
        state.update(status=status, updated=now(), **values)
        write(path, state)

    with (folder / "gpu_samples.jsonl").open("a", encoding="utf-8") as log:
        for method in lane["order"]:
            if method in done_methods:
                print(f"{now()} seed{seed} GPU{lane['gpu']}: skipping already completed {method}", flush=True)
                continue
            print(f"{now()} seed{seed} GPU{lane['gpu']}: starting {method}", flush=True)
            monitor = {"gpu_query_errors": 0}
            returncode, failure = None, None
            process = None
            launch_log = folder / f"{method}.launch.log"
            mode = "a" if resume and launch_log.exists() else "w"
            update("starting", method=method, training_pid=None, run_dir=None, **monitor)
            try:
                with launch_log.open(mode, encoding="utf-8") as stream:
                    env = dict(os.environ)
                    env.update(plan.get("child_env", {}))
                    process = subprocess.Popen(
                        lane["commands"][method], cwd=plan["launch_cwd"], env=env,
                        stdout=stream, stderr=subprocess.STDOUT)
                    update("running", training_pid=process.pid, started_method=now())
                    while True:
                        try:
                            returncode = process.wait(timeout=plan["gpu_sample_seconds"])
                            break
                        except subprocess.TimeoutExpired:
                            try:
                                obs = {"ts": now(), "method": method, "pid": process.pid, **observe_gpu(lane["gpu"])}
                            except Exception as err:
                                obs = {"ts": now(), "method": method, "pid": process.pid, "error": str(err)}
                                monitor["gpu_query_errors"] += 1
                            log.write(json.dumps(obs) + "\n")
                            log.flush()
                            update("running", gpu_observation=obs, **monitor)
                runs = sorted(folder.glob(f"[0-9]*_{method}_seed{seed}_*"))
                completed_runs = [r for r in runs if (r / "experiment_summary.json").is_file()
                                  and read(r / "experiment_summary.json").get("status") == "completed"]
                if returncode != 0 or not completed_runs:
                    failure = f"{method} did not complete (exit={returncode}, run directories={len(runs)})"
                else:
                    chosen = completed_runs[-1]
                    result_row(chosen, seed, method, lane["gpu"], **monitor)
                    state["completed"].append({
                        "method": method, "run_dir": str(chosen), "returncode": returncode,
                        "log_path": str(launch_log), "ended": now(), **monitor,
                    })
                    done_methods.add(method)
                    # Remove any prior failed entry for this method on successful resume.
                    state["failed"] = [f for f in state["failed"] if f["method"] != method]
            except Exception as error:
                failure = f"{type(error).__name__}: {error}"
                if process is not None:
                    returncode = reap_child(process)
            if failure is not None:
                state["failed"].append({
                    "method": method, "returncode": returncode, "log_path": str(launch_log),
                    "error": failure, "ended": now(), **monitor,
                })
                print(f"seed{seed}: {failure}; continuing to the next method.", flush=True)
            update("between_methods", training_pid=None, **monitor)
            summarize(plan, batch)
        update("completed_with_failures" if state["failed"] else "completed", method=None, training_pid=None)
    return state


def run_gpu_group(batch, seeds, plan, resume=False):
    states = []
    for seed in seeds:
        states.append(run_seed_lane(batch, seed, plan, resume=resume))
    return states


def run(batch=BATCH, resume=False):
    batch = Path(batch).absolute()
    plan = read(batch / "group_config.json")
    for relative, expected in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / relative) != expected:
            raise ValueError(f"Frozen runtime changed: {relative}")
    for seed, lane in plan["seeds"].items():
        if digest(batch / f"seed{seed}/validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"Prepared manifest changed: seed{seed}")
        for method, command in lane["commands"].items():
            parse_config(command[3:])

    # Group seeds by GPU so different GPUs run in parallel while same GPU runs strictly serially.
    by_gpu = {}
    for seed, lane in plan["seeds"].items():
        by_gpu.setdefault(lane["gpu"], []).append(int(seed))

    failures = []
    with ThreadPoolExecutor(max_workers=len(by_gpu)) as pool:
        jobs = {pool.submit(run_gpu_group, batch, seeds, plan, resume): gpu for gpu, seeds in by_gpu.items()}
        for job in as_completed(jobs):
            try:
                for state in job.result():
                    failures.extend((state["seed"], item["method"], item["error"]) for item in state["failed"])
            except Exception as error:
                failures.append((f"GPU{jobs[job]}", str(error)))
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
            command.add_argument("--gpus", type=int, nargs="+", default=[0])
        if action == "run":
            command.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, args.gpus)
    elif args.action == "run":
        run(batch, resume=args.resume)
    else:
        plan = read(batch / "group_config.json")
        if args.action == "summarize":
            s = summarize(plan, batch)
            print(json.dumps({k: v for k, v in s.items() if k != "runs"}, indent=2))
        else:
            for seed in plan["seeds"]:
                state = read(batch / f"seed{seed}/queue_status.json")
                print(f"seed{seed} GPU{state['gpu']} | {state['status']} | {state.get('method') or '-'} | "
                      f"{len(state['completed'])}/5 completed, {len(state.get('failed', []))} failed | "
                      f"{state['updated']} | GPU: {state.get('gpu_observation', {})}")


if __name__ == "__main__":
    main()
