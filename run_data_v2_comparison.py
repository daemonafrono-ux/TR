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
import threading
from threading import Lock
import time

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
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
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


def prepare(batch=BATCH, gpus=(0,), python_exe=None, max_parallel_per_gpu=1, stagger_seconds=25):
    from trcore.data import load_data
    from trcore.model import dependency_info

    batch = Path(batch).absolute()
    if batch.exists():
        raise FileExistsError(f"Refusing to replace existing batch: {batch}")
    if max_parallel_per_gpu < 1:
        raise ValueError("max_parallel_per_gpu must be >= 1")
    if stagger_seconds < 0:
        raise ValueError("stagger_seconds must be >= 0")
    python_exe = str(Path(python_exe or sys.executable).absolute())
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
        "concurrency_per_gpu": int(max_parallel_per_gpu),
        "launch_stagger_seconds": int(stagger_seconds),
        "concurrency_rationale": (
            f"Up to {max_parallel_per_gpu} concurrent job(s) per GPU (~20.4 GiB/job FP32) with "
            f"{stagger_seconds}s startup stagger to avoid simultaneous profiling spikes."
        ),
        "child_env": ({"TR_CUDA_MEMORY_FRACTION": "0.92", "PYTORCH_CUDA_ALLOC_CONF": "garbage_collection_threshold:0.8"}
                      if os.name == "nt" else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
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
            flags = method_flags(batch, seed, gpu_meta[gpu]["uuid"], method)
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
        expected = sum(len(lane["order"]) for lane in plan["seeds"].values())
        for supp_plan_name in ("supplement_group_config.json", "supplement2_group_config.json", "supplement3_group_config.json"):
            supp_plan_path = Path(batch) / supp_plan_name
            if supp_plan_path.is_file():
                supp_plan = read(supp_plan_path)
                expected += sum(len(lane["order"]) for lane in supp_plan["seeds"].values())
        for seed in plan["seeds"]:
            folder = Path(batch) / f"seed{seed}"
            for status_name in ("queue_status.json", "supplement_queue_status.json", "supplement2_queue_status.json", "supplement3_queue_status.json"):
                sp = folder / status_name
                if not sp.is_file():
                    continue
                state = read(sp)
                for job in state.get("completed", []):
                    rows.append(result_row(
                        Path(job["run_dir"]), seed, job["method"], job.get("gpu", state["gpu"]),
                        gpu_query_errors=job.get("gpu_query_errors", 0)))
                failed.extend({"seed": int(seed), "gpu": job.get("gpu", state["gpu"]), **job} for job in state.get("failed", []))
        method_order = list(dict.fromkeys([*METHODS, *(row["method"] for row in rows)]))
        summary = {
            "complete": len(rows) == expected,
            "finished": len(rows) + len(failed) == expected,
            "expected_runs": expected,
            "completed_runs": len(rows),
            "failed_runs": len(failed),
            "runs": rows,
            "failed": failed,
            "aggregate": {
                method: aggregate(values) for method in method_order
                if (values := [row for row in rows if row["method"] == method])
            },
        }
        write_csv(Path(batch) / "per_seed.csv", rows)
        write(Path(batch) / "summary.json", summary)
        return summary


def reap_child(process):
    if process.poll() is None:
        process.terminate()
        try:
            return process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    return process.wait(timeout=10)


def run_seed_lane(batch, seed, plan, resume=False, max_parallel_per_gpu=None):
    lane = plan["seeds"][str(seed)]
    folder = batch / f"seed{seed}"
    path = folder / "queue_status.json"
    state = read(path)
    if state["status"] != "prepared" and not resume:
        raise RuntimeError(f"Refusing to relaunch seed{seed} in state {state['status']} without --resume")
    state.setdefault("completed", [])
    state.setdefault("failed", [])
    done_methods = {j["method"] for j in state["completed"]}
    concurrency = int(max_parallel_per_gpu or plan.get("concurrency_per_gpu", 1))
    stagger = int(plan.get("launch_stagger_seconds", 25)) if concurrency > 1 else 0
    state_lock = Lock()
    log_lock = Lock()
    launch_lock = Lock()
    last_launch = [None]
    active_jobs = {}

    def sync_state(status_override=None, obs=None):
        status = status_override or (
            ("running_parallel" if concurrency > 1 else "running") if active_jobs else "between_methods"
        )
        state.update(
            status=status,
            method=",".join(active_jobs) if active_jobs else None,
            training_pid=next(iter(active_jobs.values()))["pid"] if active_jobs else None,
            active_jobs={m: dict(info) for m, info in active_jobs.items()},
            updated=now(),
        )
        if obs is not None:
            state["gpu_observation"] = obs
        write(path, state)

    pending = [m for m in lane["order"] if m not in done_methods]
    for m in lane["order"]:
        if m in done_methods:
            print(f"{now()} seed{seed} GPU{lane['gpu']}: skipping already completed {m}", flush=True)

    def run_one(method, log_stream):
        if stagger > 0:
            with launch_lock:
                if last_launch[0] is not None:
                    wait = stagger - (time.monotonic() - last_launch[0])
                    if wait > 0:
                        time.sleep(wait)
                last_launch[0] = time.monotonic()

        print(f"{now()} seed{seed} GPU{lane['gpu']}: starting {method}", flush=True)
        monitor = {"gpu_query_errors": 0}
        returncode, failure = None, None
        process = None
        launch_log = folder / f"{method}.launch.log"
        mode = "a" if resume and launch_log.exists() else "w"
        try:
            with launch_log.open(mode, encoding="utf-8") as stream:
                env = dict(os.environ)
                env.update(plan.get("child_env", {}))
                process = subprocess.Popen(
                    lane["commands"][method], cwd=plan["launch_cwd"], env=env,
                    stdout=stream, stderr=subprocess.STDOUT)
                with state_lock:
                    active_jobs[method] = {"pid": process.pid, "started": now()}
                    sync_state()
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
                        with log_lock:
                            log_stream.write(json.dumps(obs) + "\n")
                            log_stream.flush()
                        with state_lock:
                            sync_state(obs=obs)
            runs = sorted(folder.glob(f"[0-9]*_{method}_seed{seed}_*"))
            completed_runs = [r for r in runs if (r / "experiment_summary.json").is_file()
                              and read(r / "experiment_summary.json").get("status") == "completed"]
            if returncode != 0 or not completed_runs:
                failure = f"{method} did not complete (exit={returncode}, run directories={len(runs)})"
            else:
                chosen = completed_runs[-1]
                result_row(chosen, seed, method, lane["gpu"], **monitor)
                with state_lock:
                    state["completed"].append({
                        "method": method, "run_dir": str(chosen), "returncode": returncode,
                        "log_path": str(launch_log), "ended": now(), **monitor,
                    })
                    done_methods.add(method)
                    state["failed"] = [f for f in state["failed"] if f["method"] != method]
                print(f"{now()} seed{seed} GPU{lane['gpu']}: completed {method} -> {chosen.name}", flush=True)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            if process is not None:
                returncode = reap_child(process)
        finally:
            with state_lock:
                active_jobs.pop(method, None)
                if failure is not None:
                    state["failed"].append({
                        "method": method, "returncode": returncode, "log_path": str(launch_log),
                        "error": failure, "ended": now(), **monitor,
                    })
                    print(f"seed{seed}: {failure}; continuing lane.", flush=True)
                sync_state()
            summarize(plan, batch)

    with (folder / "gpu_samples.jsonl").open("a", encoding="utf-8") as log_stream:
        if concurrency <= 1:
            for method in pending:
                run_one(method, log_stream)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(run_one, method, log_stream) for method in pending]
                for fut in as_completed(futures):
                    fut.result()
        with state_lock:
            sync_state(status_override="completed_with_failures" if state["failed"] else "completed")
    return state


def run_gpu_group(batch, seeds, plan, resume=False, max_parallel_per_gpu=None):
    states = []
    for seed in seeds:
        states.append(run_seed_lane(batch, seed, plan, resume=resume, max_parallel_per_gpu=max_parallel_per_gpu))
    return states


def run(batch=BATCH, resume=False, max_parallel_per_gpu=None):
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

    # Group seeds by GPU so different GPUs run in parallel while each GPU obeys concurrency_per_gpu.
    by_gpu = {}
    for seed, lane in plan["seeds"].items():
        by_gpu.setdefault(lane["gpu"], []).append(int(seed))

    failures = []
    with ThreadPoolExecutor(max_workers=len(by_gpu)) as pool:
        jobs = {pool.submit(run_gpu_group, batch, seeds, plan, resume, max_parallel_per_gpu): gpu
                for gpu, seeds in by_gpu.items()}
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
            command.add_argument("--max-parallel-per-gpu", type=int, default=1)
            command.add_argument("--stagger-seconds", type=int, default=25)
        if action == "run":
            command.add_argument("--resume", action="store_true")
            command.add_argument("--max-parallel-per-gpu", type=int, default=None)
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, args.gpus, max_parallel_per_gpu=args.max_parallel_per_gpu,
                stagger_seconds=args.stagger_seconds)
    elif args.action == "run":
        run(batch, resume=args.resume, max_parallel_per_gpu=args.max_parallel_per_gpu)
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
