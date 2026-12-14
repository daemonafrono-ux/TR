"""Batch 008: data_processed_v2 full 100-epoch (--no-early-stopping) extensible comparison.

Protocol matches Batch 007 (tr-clean-v1) identically — reusing the exact same 4 per-seed
validation_manifest.json splits — except --no-early-stopping so every method completes the
full 100-epoch linear LR decay schedule and tests using its validation-best checkpoint.

Designed to grow cleanly over time:
  1. prepare --methods dynamic_core_bank --gpus 2 6 7 1
  2. run --wait-idle-gpus 1           (runs GPUs 2/6/7 immediately; waits for GPU 1 to go idle)
  3. add-methods --methods shared_private_uv ffn_cross_grouped_uv lora16 lora4
  4. run --resume --max-parallel-per-gpu 2
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock
import time

from run_data_v2_comparison import (
    BATCH as BATCH_007, DATA_ROOT, ROOT, SUMMARY_LOCK, TASKS,
    aggregate, now, observe_gpu, read, reap_child, result_row, smi,
    write, write_csv,
)
from trcore.config import parse_config
from trcore.data import digest

BATCH = ROOT / "save/008_DataV2_NoES100_4seeds"
SEEDS = (7, 42, 3407, 2025)

METHOD_REGISTRY = {
    "dynamic_core_bank": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "direct",
        "--tr-rank", "4", "--layer-routing", "dynamic_core_bank",
        "--routing-bank-size", "4", "--routing-context-dim", "16",
        "--routing-balance-weight", "0.001", "--routing-use-fft",
    ),
    "shared_private_uv": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv",
        "--tr-rank", "4", "--layer-routing", "shared_private",
    ),
    "shared_private_grouped_uv": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv",
        "--tr-rank", "4", "--layer-routing", "shared_private",
    ),
    "shared_private_uv_teacher": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv",
        "--tr-rank", "4", "--layer-routing", "shared_private", "--teacher",
    ),
    "shared_private_uv_rank1": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv",
        "--tr-rank", "1", "--layer-routing", "shared_private",
    ),
    "ffn_cross_grouped_uv": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv",
        "--tr-rank", "4",
    ),
    "ffn_cross_uv": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv",
        "--tr-rank", "4",
    ),
    "ffn_cross_grouped_uv_teacher": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv",
        "--tr-rank", "4", "--teacher",
    ),
    "lora16": ("--method", "lora16", "--lora-alpha", "32"),
    "lora8": ("--method", "lora8", "--lora-alpha", "16"),
    "lora4": ("--method", "lora4", "--lora-alpha", "8"),
    "lora1": ("--method", "lora1", "--lora-alpha", "2"),
}

COMMON_NOES = (
    "--tasks", *TASKS, "--output-mode", "hybrid", "--epochs", "100",
    "--no-early-stopping", "--patience", "10", "--min-epochs", "20", "--min-delta", "0.001",
    "--balance-weight", "0.1", "--batch-size", "64", "--eval-batch-size", "128",
    "--learning-rate", "0.0003", "--warmup-ratio", "0.1", "--weight-decay", "0.01",
    "--adapter-dropout", "0.1", "--cross-kv-dropout", "independent", "--tr-rank", "4",
    "--tr-scale", "1", "--sampling", "softmax_size", "--validation-ratio", "0.2",
    "--prompt-length", "128", "--target-length", "6", "--keep-checkpoints", "3", "--profile-flops",
)


def method_flags(batch, seed, gpu_selector, method):
    if method not in METHOD_REGISTRY:
        raise ValueError(f"Unknown method {method!r}; choose from {sorted(METHOD_REGISTRY)}")
    return [
        *COMMON_NOES, "--seed", str(seed), "--split-seed", str(seed),
        "--split-manifest", str(batch / f"seed{seed}/validation_manifest.json"),
        "--data-root", str(DATA_ROOT), "--model-path", str(ROOT / "models/t5-base"),
        "--save-root", str(batch / f"seed{seed}"), "--gpu", str(gpu_selector),
        *METHOD_REGISTRY[method], "--name", method,
    ]


def summarize(batch=BATCH):
    batch = Path(batch).absolute()
    plan = read(batch / "group_config.json")
    with SUMMARY_LOCK:
        rows, failed = [], []
        expected = sum(len(lane["order"]) for lane in plan["seeds"].values())
        for seed in plan["seeds"]:
            state = read(batch / f"seed{seed}/queue_status.json")
            for job in state.get("completed", []):
                rows.append(result_row(
                    Path(job["run_dir"]), seed, job["method"], job.get("gpu", state["gpu"]),
                    gpu_query_errors=job.get("gpu_query_errors", 0)))
            failed.extend(
                {"seed": int(seed), "gpu": job.get("gpu", state["gpu"]), **job}
                for job in state.get("failed", [])
            )
        method_order = list(dict.fromkeys([*plan.get("methods", []), *(row["method"] for row in rows)]))
        summary = {
            "complete": len(rows) == expected,
            "finished": len(rows) + len(failed) == expected,
            "expected_runs": expected,
            "completed_runs": len(rows),
            "failed_runs": len(failed),
            "methods": method_order,
            "runs": rows,
            "failed": failed,
            "aggregate": {
                method: aggregate(values) for method in method_order
                if (values := [row for row in rows if row["method"] == method])
            },
        }
        write_csv(batch / "per_seed.csv", rows)
        write(batch / "summary.json", summary)
        return summary


def prepare(batch=BATCH, methods=("dynamic_core_bank",), gpus=(2, 6, 7, 1),
            max_parallel_per_gpu=1, stagger_seconds=25, python_exe=None):
    from trcore.model import dependency_info

    batch = Path(batch).absolute()
    if batch.exists():
        raise FileExistsError(f"Refusing to replace existing batch: {batch}")
    methods = list(dict.fromkeys(methods))
    for m in methods:
        if m not in METHOD_REGISTRY:
            raise ValueError(f"Unknown method: {m}")
    unique_gpus = list(dict.fromkeys(gpus))
    if not unique_gpus or any(g < 0 for g in unique_gpus):
        raise ValueError("Provide at least one nonnegative GPU index")

    gpu_meta = {}
    for g in unique_gpus:
        [(uuid,)] = smi(g, "--query-gpu=uuid")
        gpu_meta[g] = {"uuid": uuid, **observe_gpu(g)}

    ref007 = read(BATCH_007 / "group_config.json")
    python_exe = str(Path(python_exe or sys.executable).absolute())
    runtime = batch / "runtime"

    batch.mkdir(parents=True)
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)

    plan = {
        "protocol": "tr-clean-v1",
        "batch_name": batch.name,
        "early_stopping": False,
        "epochs": 100,
        "reference_split_batch": str(BATCH_007),
        "created": now(),
        "launch_cwd": str(ROOT),
        "python_executable": python_exe,
        "data_root": str(DATA_ROOT),
        "tasks": list(TASKS),
        "methods": list(methods),
        "library_versions": dependency_info(),
        "gpus": {str(g): gpu_meta[g] for g in unique_gpus},
        "concurrency_per_gpu": int(max_parallel_per_gpu),
        "launch_stagger_seconds": int(stagger_seconds),
        "child_env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        "gpu_sample_seconds": 30,
        "failure_policy": "Record each failed method and continue remaining methods.",
        "runtime_sha256": {
            path.relative_to(runtime).as_posix(): digest(path)
            for path in sorted(runtime.rglob("*")) if path.is_file()
        },
        "seeds": {},
    }

    for i, seed in enumerate(SEEDS):
        gpu = unique_gpus[i % len(unique_gpus)]
        gpu_uuid = gpu_meta[gpu]["uuid"]
        folder = batch / f"seed{seed}"
        folder.mkdir()
        src_manifest = BATCH_007 / f"seed{seed}/validation_manifest.json"
        if digest(src_manifest) != ref007["seeds"][str(seed)]["split_sha256"]:
            raise ValueError(f"Batch 007 seed{seed} validation_manifest.json SHA256 mismatch")
        dst_manifest = folder / "validation_manifest.json"
        shutil.copy2(src_manifest, dst_manifest)
        split_sha = digest(dst_manifest)

        commands = {}
        for method in methods:
            flags = method_flags(batch, seed, gpu_uuid, method)
            parse_config(flags)
            cmd = [python_exe, "-u", str(runtime / "train.py"), *flags]
            out = subprocess.check_output([*cmd, "--dry-run"], cwd=str(ROOT), text=True)
            parsed, _ = json.JSONDecoder().raw_decode(out)
            assert parsed["early_stopping"] is False and parsed["epochs"] == 100
            commands[method] = cmd
        print(f"seed{seed} -> GPU {gpu} ({gpu_uuid}): copied 007 manifest + verified dry-runs for {methods}", flush=True)
        plan["seeds"][str(seed)] = {
            "gpu": gpu,
            "gpu_uuid": gpu_uuid,
            "order": list(methods),
            "commands": commands,
            "split_sha256": split_sha,
        }
        write(folder / "queue_status.json", {
            "status": "prepared",
            "seed": int(seed),
            "gpu": gpu,
            "order": list(methods),
            "completed": [],
            "failed": [],
            "active_jobs": {},
            "updated": now(),
        })

    write(batch / "group_config.json", plan)
    summarize(batch)
    print(f"Prepared Batch 008 in {batch} ({len(methods)} method(s) x 4 seeds); no training started.", flush=True)
    return plan


def add_methods(batch=BATCH, methods=()):
    """Append additional methods into an existing Batch 008 without touching prior runs."""
    batch = Path(batch).absolute()
    plan = read(batch / "group_config.json")
    runtime = batch / "runtime"
    python_exe = plan["python_executable"]
    added = [m for m in dict.fromkeys(methods) if m not in plan["methods"]]
    if not added:
        print("No new methods to add.", flush=True)
        return plan
    for m in added:
        if m not in METHOD_REGISTRY:
            raise ValueError(f"Unknown method: {m}")
    for seed_str, lane in plan["seeds"].items():
        seed = int(seed_str)
        gpu_uuid = lane["gpu_uuid"]
        for m in added:
            flags = method_flags(batch, seed, gpu_uuid, m)
            parse_config(flags)
            cmd = [python_exe, "-u", str(runtime / "train.py"), *flags]
            out = subprocess.check_output([*cmd, "--dry-run"], cwd=str(ROOT), text=True)
            parsed, _ = json.JSONDecoder().raw_decode(out)
            assert parsed["early_stopping"] is False and parsed["epochs"] == 100
            lane["commands"][m] = cmd
            lane["order"].append(m)
        st_path = batch / f"seed{seed}/queue_status.json"
        st = read(st_path)
        st["order"] = list(lane["order"])
        if st["status"] == "completed":
            st["status"] = "prepared"
        st["updated"] = now()
        write(st_path, st)
        print(f"seed{seed} (GPU {lane['gpu']}): appended {added}", flush=True)
    plan["methods"].extend(added)
    write(batch / "group_config.json", plan)
    summarize(batch)
    return plan


def wait_until_gpu_idle(gpu_idx, seed_int, *, max_used_mib=1024, max_util_pct=5, stable_samples=3, poll_seconds=30):
    streak = 0
    last_log = 0.0
    print(f"{now()} seed{seed_int} GPU{gpu_idx}: waiting for GPU {gpu_idx} to become idle "
          f"(used<={max_used_mib} MiB, util<={max_util_pct}%, {stable_samples}x{poll_seconds}s)...", flush=True)
    while streak < stable_samples:
        try:
            obs = observe_gpu(gpu_idx)
            is_idle = obs["memory_used_mib"] <= max_used_mib and obs["util_pct"] <= max_util_pct
            streak = streak + 1 if is_idle else 0
            if streak > 0:
                print(f"{now()} seed{seed_int} GPU{gpu_idx}: idle check {streak}/{stable_samples} "
                      f"(used={obs['memory_used_mib']} MiB, util={obs['util_pct']}%)", flush=True)
            elif time.monotonic() - last_log >= 300:
                print(f"{now()} seed{seed_int} GPU{gpu_idx}: still busy "
                      f"(used={obs['memory_used_mib']} MiB, util={obs['util_pct']}%)", flush=True)
                last_log = time.monotonic()
        except Exception as err:
            streak = 0
            print(f"{now()} seed{seed_int} GPU{gpu_idx}: nvidia-smi error: {err}", flush=True)
        if streak < stable_samples:
            time.sleep(poll_seconds)
    print(f"{now()} seed{seed_int} GPU{gpu_idx}: GPU {gpu_idx} confirmed idle; proceeding to launch.", flush=True)


def run_seed_lane(batch, seed_str, plan, *, resume=False, max_parallel_per_gpu=None,
                  wait_idle_gpus=(), min_launch_free_mib=26000):
    seed_int = int(seed_str)
    lane = plan["seeds"][seed_str]
    gpu_idx = int(lane["gpu"])
    folder = batch / f"seed{seed_int}"
    path = folder / "queue_status.json"
    state = read(path)
    if state["status"] != "prepared" and not resume:
        raise RuntimeError(f"Refusing to relaunch seed{seed_int} in state {state['status']} without --resume")
    state.setdefault("completed", [])
    state.setdefault("failed", [])
    state.setdefault("active_jobs", {})
    done_methods = {j["method"] for j in state["completed"]}
    pending = [m for m in lane["order"] if m not in done_methods]
    if not pending:
        print(f"{now()} seed{seed_int} GPU{gpu_idx}: all methods already completed.", flush=True)
        return state

    if gpu_idx in wait_idle_gpus:
        state["status"] = "waiting_for_idle_gpu"
        state["updated"] = now()
        write(path, state)
        wait_until_gpu_idle(gpu_idx, seed_int)

    concurrency = int(max_parallel_per_gpu or plan.get("concurrency_per_gpu", 1))
    stagger = int(plan.get("launch_stagger_seconds", 25)) if concurrency > 1 else 0
    state_lock = Lock()
    launch_lock = Lock()
    last_launch = [None]
    active_jobs = {}

    def sync_state(status_override=None, obs=None):
        status = status_override or (
            ("running_parallel" if len(active_jobs) > 1 else "running") if active_jobs else "between_methods"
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

    def run_one(method):
        while True:
            obs = observe_gpu(gpu_idx)
            free_mib = obs["memory_total_mib"] - obs["memory_used_mib"]
            if free_mib >= min_launch_free_mib:
                break
            print(f"{now()} seed{seed_int} GPU{gpu_idx}: waiting for >= {min_launch_free_mib} MiB free "
                  f"(currently {free_mib} MiB)", flush=True)
            time.sleep(30)

        if stagger > 0:
            with launch_lock:
                if last_launch[0] is not None:
                    wait = stagger - (time.monotonic() - last_launch[0])
                    if wait > 0:
                        time.sleep(wait)
                last_launch[0] = time.monotonic()

        print(f"{now()} seed{seed_int} GPU{gpu_idx}: starting {method}", flush=True)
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
                    active_jobs[method] = {"pid": process.pid, "gpu": gpu_idx, "started": now()}
                    sync_state()
                while True:
                    try:
                        returncode = process.wait(timeout=plan["gpu_sample_seconds"])
                        break
                    except subprocess.TimeoutExpired:
                        try:
                            obs = {"ts": now(), "method": method, "pid": process.pid, **observe_gpu(gpu_idx)}
                        except Exception as err:
                            obs = {"ts": now(), "method": method, "pid": process.pid, "error": str(err)}
                            monitor["gpu_query_errors"] += 1
                        with state_lock:
                            sync_state(obs=obs)
            runs = sorted(folder.glob(f"[0-9]*_{method}_seed{seed_int}_*"))
            completed_runs = [r for r in runs if (r / "experiment_summary.json").is_file()
                              and read(r / "experiment_summary.json").get("status") == "completed"]
            if returncode != 0 or not completed_runs:
                failure = f"{method} did not complete (exit={returncode}, run directories={len(runs)})"
            else:
                chosen = completed_runs[-1]
                result_row(chosen, seed_int, method, gpu_idx, **monitor)
                with state_lock:
                    state["completed"].append({
                        "method": method, "gpu": gpu_idx, "run_dir": str(chosen),
                        "returncode": returncode, "log_path": str(launch_log),
                        "ended": now(), **monitor,
                    })
                    state["failed"] = [f for f in state["failed"] if f["method"] != method]
                print(f"{now()} seed{seed_int} GPU{gpu_idx}: completed {method} -> {chosen.name}", flush=True)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            if process is not None:
                returncode = reap_child(process)
        finally:
            with state_lock:
                active_jobs.pop(method, None)
                if failure is not None:
                    state["failed"].append({
                        "method": method, "gpu": gpu_idx, "returncode": returncode,
                        "log_path": str(launch_log), "error": failure, "ended": now(), **monitor,
                    })
                    print(f"{now()} seed{seed_int} GPU{gpu_idx}: FAILED {method}: {failure}", flush=True)
                sync_state()
            summarize(batch)

    if concurrency <= 1:
        for m in pending:
            run_one(m)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(run_one, m) for m in pending]
            for fut in as_completed(futs):
                fut.result()
    with state_lock:
        sync_state(status_override="completed_with_failures" if state["failed"] else "completed")
    return state


def run(batch=BATCH, resume=False, max_parallel_per_gpu=None, wait_idle_gpus=()):
    batch = Path(batch).absolute()
    plan = read(batch / "group_config.json")
    for relative, expected in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / relative) != expected:
            raise ValueError(f"Frozen runtime changed: {relative}")
    for seed_str, lane in plan["seeds"].items():
        if digest(batch / f"seed{seed_str}/validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"Prepared manifest changed: seed{seed_str}")
        for cmd in lane["commands"].values():
            parse_config(cmd[3:])

    by_gpu = {}
    for seed_str, lane in plan["seeds"].items():
        by_gpu.setdefault(int(lane["gpu"]), []).append(seed_str)

    wait_set = set(wait_idle_gpus)

    def run_gpu_group(seeds):
        return [
            run_seed_lane(batch, s, plan, resume=resume,
                          max_parallel_per_gpu=max_parallel_per_gpu,
                          wait_idle_gpus=wait_set)
            for s in seeds
        ]

    failures = []
    with ThreadPoolExecutor(max_workers=len(by_gpu)) as pool:
        jobs = {pool.submit(run_gpu_group, seeds): gpu for gpu, seeds in by_gpu.items()}
        for fut in as_completed(jobs):
            try:
                for st in fut.result():
                    failures.extend((st["seed"], item["method"], item["error"]) for item in st["failed"])
            except Exception as err:
                failures.append((f"GPU{jobs[fut]}", str(err)))
    s = summarize(batch)
    print(f"{now()} Batch 008 finished: completed={s['completed_runs']}/{s['expected_runs']}, failed={s['failed_runs']}", flush=True)
    if failures:
        raise RuntimeError(f"Batch 008 finished with failures: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "add-methods", "run", "status", "summarize"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--batch", type=Path, default=BATCH)
        if action == "prepare":
            cmd.add_argument("--methods", nargs="+", default=["dynamic_core_bank"])
            cmd.add_argument("--gpus", type=int, nargs="+", default=[2, 6, 7, 1])
            cmd.add_argument("--max-parallel-per-gpu", type=int, default=1)
            cmd.add_argument("--stagger-seconds", type=int, default=25)
        elif action == "add-methods":
            cmd.add_argument("--methods", nargs="+", required=True)
        elif action == "run":
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument("--max-parallel-per-gpu", type=int, default=None)
            cmd.add_argument("--wait-idle-gpus", type=int, nargs="*", default=[])
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, methods=args.methods, gpus=args.gpus,
                max_parallel_per_gpu=args.max_parallel_per_gpu, stagger_seconds=args.stagger_seconds)
    elif args.action == "add-methods":
        add_methods(batch, methods=args.methods)
    elif args.action == "run":
        run(batch, resume=args.resume, max_parallel_per_gpu=args.max_parallel_per_gpu,
            wait_idle_gpus=args.wait_idle_gpus)
    elif args.action == "summarize":
        s = summarize(batch)
        print(json.dumps({k: v for k, v in s.items() if k != "runs"}, indent=2))
    else:
        plan = read(batch / "group_config.json")
        for seed in plan["seeds"]:
            st = read(batch / f"seed{seed}/queue_status.json")
            print(f"seed{seed} GPU{st['gpu']} | {st['status']} | {st.get('method') or '-'} | "
                  f"{len(st['completed'])}/{len(st['order'])} completed, {len(st.get('failed', []))} failed | "
                  f"{st['updated']} | GPU: {st.get('gpu_observation', {})}")


if __name__ == "__main__":
    main()
