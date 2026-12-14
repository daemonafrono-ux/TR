"""Append dynamic_core_bank (4 seeds) into Batch 007 (save/007_DataV2_5methods_4seeds).

Protocol matches Batch 007 (tr-clean-v1) identically, using each seed's existing
validation_manifest.json and a fresh frozen snapshot runtime_supplement3/ so live
Supplement #2 jobs using runtime_supplement/ remain completely untouched.

Runs 4 seeds in parallel across 4 specified GPUs (default: 1, 2, 6, 7 — one seed per GPU)
with a live free-VRAM safety check (>= 26 GiB) before each launch and updates the unified
12-method (48-run) summary.json & per_seed.csv upon completion.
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
    BATCH, COMMON, DATA_ROOT, METHODS as BASE_METHODS, ROOT, SUMMARY_LOCK,
    TASKS, aggregate, now, observe_gpu, read, reap_child, result_row, smi,
    write, write_csv,
)
from run_data_v2_supplement import SUPPLEMENT_METHODS
from run_data_v2_supplement2 import SUPPLEMENT2_METHODS
from trcore.config import parse_config
from trcore.data import digest

SUPPLEMENT3_METHODS = {
    "dynamic_core_bank": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "direct",
        "--tr-rank", "4", "--layer-routing", "dynamic_core_bank",
        "--routing-bank-size", "4", "--routing-context-dim", "16",
        "--routing-balance-weight", "0.001", "--routing-use-fft",
    ),
}
ALL_12_METHODS = {**BASE_METHODS, **SUPPLEMENT_METHODS, **SUPPLEMENT2_METHODS, **SUPPLEMENT3_METHODS}
SEEDS = (7, 42, 3407, 2025)
PLAN_FILE = "supplement3_group_config.json"
STATUS_FILE = "supplement3_queue_status.json"
ALLOWED_PROTOCOL_DIFFS = {
    "method", "sharing", "compute", "tr_rank", "layer_routing",
    "routing_bank_size", "routing_temperature", "routing_context_dim",
    "routing_balance_weight", "routing_use_fft",
    "lora_rank", "lora_alpha", "teacher", "name", "gpu",
}


def method_flags(batch, seed, gpu_selector, method):
    return [
        *COMMON, "--seed", str(seed), "--split-seed", str(seed),
        "--split-manifest", str(batch / f"seed{seed}/validation_manifest.json"),
        "--data-root", str(DATA_ROOT), "--model-path", str(ROOT / "models/t5-base"),
        "--save-root", str(batch / f"seed{seed}"), "--gpu", str(gpu_selector),
        *SUPPLEMENT3_METHODS[method], "--name", method,
    ]


def summarize_unified(batch=BATCH):
    """Build unified 12-method (48-run) summary.json and per_seed.csv inside Batch 007."""
    batch = Path(batch).absolute()
    base_plan = read(batch / "group_config.json")
    expected = sum(len(lane["order"]) for lane in base_plan["seeds"].values())
    for plan_name in ("supplement_group_config.json", "supplement2_group_config.json", PLAN_FILE):
        p = batch / plan_name
        if p.is_file():
            expected += sum(len(lane["order"]) for lane in read(p)["seeds"].values())
    with SUMMARY_LOCK:
        rows, failed = [], []
        for seed in base_plan["seeds"]:
            folder = batch / f"seed{seed}"
            for status_name in ("queue_status.json", "supplement_queue_status.json",
                                "supplement2_queue_status.json", STATUS_FILE):
                sp = folder / status_name
                if not sp.is_file():
                    continue
                state = read(sp)
                for job in state.get("completed", []):
                    gpu_id = job.get("gpu", state.get("gpu"))
                    rows.append(result_row(
                        Path(job["run_dir"]), seed, job["method"], gpu_id,
                        gpu_query_errors=job.get("gpu_query_errors", 0)))
                failed.extend(
                    {"seed": int(seed), "gpu": job.get("gpu", state.get("gpu")), **job}
                    for job in state.get("failed", [])
                )
        method_order = list(dict.fromkeys([*ALL_12_METHODS, *(row["method"] for row in rows)]))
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


def prepare(batch=BATCH, gpus=(1, 2, 6, 7), stagger_seconds=10, min_launch_free_mib=26000, python_exe=None):
    from trcore.model import dependency_info

    batch = Path(batch).absolute()
    if not (batch / "group_config.json").is_file():
        raise FileNotFoundError(f"Base Batch 007 not found in {batch}")
    if (batch / PLAN_FILE).exists():
        raise FileExistsError(f"Supplement3 already prepared: {batch / PLAN_FILE}")
    unique_gpus = list(dict.fromkeys(gpus))
    if not unique_gpus or any(g < 0 for g in unique_gpus):
        raise ValueError("Provide at least one nonnegative GPU index")

    gpu_meta = {}
    for g in unique_gpus:
        [(uuid,)] = smi(g, "--query-gpu=uuid")
        gpu_meta[g] = {"uuid": uuid, **observe_gpu(g)}

    original = read(batch / "group_config.json")
    python_exe = str(Path(python_exe or sys.executable).absolute())
    runtime = batch / "runtime_supplement3"
    if runtime.exists():
        raise FileExistsError(f"Refusing to overwrite existing runtime directory: {runtime}")

    # Freeze current code snapshot into runtime_supplement3/.
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)

    plan = {
        "protocol": original["protocol"],
        "batch_name": batch.name,
        "reference_plan": str(batch / "group_config.json"),
        "runtime_dir": str(runtime),
        "created": now(),
        "launch_cwd": str(ROOT),
        "python_executable": python_exe,
        "data_root": str(DATA_ROOT),
        "tasks": list(TASKS),
        "supplement3_methods": list(SUPPLEMENT3_METHODS),
        "library_versions": dependency_info(),
        "gpus": {str(g): gpu_meta[g] for g in unique_gpus},
        "launch_stagger_seconds": int(stagger_seconds),
        "min_launch_free_mib": int(min_launch_free_mib),
        "child_env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        "gpu_sample_seconds": 30,
        "failure_policy": "Record each failed method and continue remaining seeds.",
        "runtime_sha256": {
            path.relative_to(runtime).as_posix(): digest(path)
            for path in sorted(runtime.rglob("*")) if path.is_file()
        },
        "seeds": {},
    }

    for idx, seed in enumerate(SEEDS):
        gpu = unique_gpus[idx % len(unique_gpus)]
        gpu_uuid = gpu_meta[gpu]["uuid"]
        folder = batch / f"seed{seed}"
        base_state = read(folder / "queue_status.json")
        if base_state.get("status") != "completed":
            raise RuntimeError(f"Original Batch 007 seed{seed} is not completed")
        manifest = folder / "validation_manifest.json"
        split_sha = digest(manifest)
        if split_sha != original["seeds"][str(seed)]["split_sha256"]:
            raise ValueError(f"seed{seed} validation_manifest.json SHA256 mismatch")
        [ref_job] = [j for j in base_state["completed"] if j["method"] == "shared_private_uv"]
        ref_cfg = read(Path(ref_job["run_dir"]) / "config.json")

        commands = {}
        order = list(SUPPLEMENT3_METHODS)
        for method in order:
            if list(folder.glob(f"[0-9]*_{method}_seed{seed}_*")):
                raise FileExistsError(f"Run already exists for seed{seed}/{method}")
            flags = method_flags(batch, seed, gpu_uuid, method)
            parse_config(flags)
            cmd = [python_exe, "-u", str(runtime / "train.py"), *flags]
            out = subprocess.check_output([*cmd, "--dry-run"], cwd=str(ROOT), text=True)
            parsed, _ = json.JSONDecoder().raw_decode(out)
            diffs = {k for k in (ref_cfg.keys() | parsed.keys()) if ref_cfg.get(k) != parsed.get(k)}
            unexpected = diffs - ALLOWED_PROTOCOL_DIFFS
            if unexpected:
                raise ValueError(f"Protocol drift for seed{seed}/{method}: {sorted(unexpected)}")
            assert parsed["layer_routing"] == "dynamic_core_bank"
            assert parsed["routing_bank_size"] == 4 and parsed["routing_context_dim"] == 16
            assert parsed["tr_rank"] == 4 and parsed["teacher"] is False
            commands[method] = cmd
        print(f"seed{seed} -> GPU {gpu} ({gpu_uuid}): verified manifest + dry-run for dynamic_core_bank", flush=True)
        plan["seeds"][str(seed)] = {
            "gpu": gpu,
            "gpu_uuid": gpu_uuid,
            "order": order,
            "commands": commands,
            "split_sha256": split_sha,
        }

    for seed, lane in plan["seeds"].items():
        write(batch / f"seed{seed}" / STATUS_FILE, {
            "status": "prepared",
            "seed": int(seed),
            "gpu": lane["gpu"],
            "order": lane["order"],
            "completed": [],
            "failed": [],
            "active_jobs": {},
            "updated": now(),
        })
    write(batch / PLAN_FILE, plan)
    summarize_unified(batch)
    print(f"Prepared 4 supplement3 runs in {batch}; no training started by prepare.", flush=True)
    return plan


def run(batch=BATCH, resume=False):
    batch = Path(batch).absolute()
    plan = read(batch / PLAN_FILE)
    runtime = Path(plan["runtime_dir"])
    for relative, expected in plan["runtime_sha256"].items():
        if digest(runtime / relative) != expected:
            raise ValueError(f"Frozen runtime changed: {relative}")
    for seed, lane in plan["seeds"].items():
        if digest(batch / f"seed{seed}/validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"Validation manifest changed: seed{seed}")
        for cmd in lane["commands"].values():
            parse_config(cmd[3:])

    stagger = int(plan.get("launch_stagger_seconds", 10))
    min_free_mib = int(plan.get("min_launch_free_mib", 26000))
    launch_lock = Lock()
    last_launch = [None]

    def run_seed(seed_str):
        seed_int = int(seed_str)
        lane = plan["seeds"][seed_str]
        gpu_idx = int(lane["gpu"])
        gpu_uuid = lane["gpu_uuid"]
        folder = batch / f"seed{seed_int}"
        status_path = folder / STATUS_FILE
        state = read(status_path)
        if state["status"] != "prepared" and not resume:
            raise RuntimeError(f"Refusing to relaunch seed{seed_int} supplement3 in state {state['status']} without --resume")
        state.setdefault("completed", [])
        state.setdefault("failed", [])
        state.setdefault("active_jobs", {})
        done = {j["method"] for j in state["completed"]}
        pending = [m for m in lane["order"] if m not in done]

        for method in pending:
            # Wait for sufficient free VRAM on target GPU before launching.
            while True:
                obs = observe_gpu(gpu_idx)
                free_mib = obs["memory_total_mib"] - obs["memory_used_mib"]
                if free_mib >= min_free_mib:
                    break
                print(f"{now()} seed{seed_int} GPU{gpu_idx}: waiting for >= {min_free_mib} MiB free "
                      f"(currently {free_mib} MiB free)...", flush=True)
                time.sleep(30)

            if stagger > 0:
                with launch_lock:
                    if last_launch[0] is not None:
                        wait = stagger - (time.monotonic() - last_launch[0])
                        if wait > 0:
                            time.sleep(wait)
                    last_launch[0] = time.monotonic()

            launch_log = folder / f"{method}.launch.log"
            env = dict(os.environ)
            env.update(plan.get("child_env", {}))
            monitor = {"gpu_query_errors": 0}
            returncode, failure = None, None
            process = None
            mode = "a" if resume and launch_log.exists() else "w"
            print(f"{now()} seed{seed_int} GPU{gpu_idx}: starting {method}", flush=True)
            try:
                with launch_log.open(mode, encoding="utf-8") as stream:
                    process = subprocess.Popen(
                        lane["commands"][method], cwd=plan["launch_cwd"], env=env,
                        stdout=stream, stderr=subprocess.STDOUT)
                    state["active_jobs"][method] = {
                        "pid": process.pid, "gpu": gpu_idx, "gpu_uuid": gpu_uuid, "started": now(),
                    }
                    state.update(status="running", method=method, training_pid=process.pid, updated=now())
                    write(status_path, state)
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
                            state["gpu_observation"] = obs
                            state["updated"] = now()
                            write(status_path, state)
                runs = sorted(folder.glob(f"[0-9]*_{method}_seed{seed_int}_*"))
                completed_runs = [r for r in runs if (r / "experiment_summary.json").is_file()
                                  and read(r / "experiment_summary.json").get("status") == "completed"]
                if returncode != 0 or not completed_runs:
                    failure = f"{method} did not complete (exit={returncode}, run directories={len(runs)})"
                else:
                    chosen = completed_runs[-1]
                    result_row(chosen, seed_int, method, gpu_idx, **monitor)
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
                state["active_jobs"].pop(method, None)
                if failure is not None:
                    state["failed"].append({
                        "method": method, "gpu": gpu_idx, "returncode": returncode,
                        "log_path": str(launch_log), "error": failure, "ended": now(), **monitor,
                    })
                    print(f"{now()} seed{seed_int} GPU{gpu_idx}: FAILED {method}: {failure}", flush=True)
                state.update(
                    status="completed_with_failures" if state["failed"] else "completed",
                    method=None, training_pid=None, updated=now(),
                )
                write(status_path, state)
                summarize_unified(batch)
        return state

    with ThreadPoolExecutor(max_workers=len(plan["seeds"])) as pool:
        futures = {pool.submit(run_seed, seed_str): seed_str for seed_str in plan["seeds"]}
        for fut in as_completed(futures):
            fut.result()

    s = summarize_unified(batch)
    print(f"{now()} Batch 007 supplement3 finished: completed={s['completed_runs']}/{s['expected_runs']}, failed={s['failed_runs']}", flush=True)
    if s["failed_runs"] > 0:
        raise RuntimeError(f"Batch 007 supplement3 finished with failures: {s['failed']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run", "status", "summarize"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--batch", type=Path, default=BATCH)
        if action == "prepare":
            cmd.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 6, 7])
            cmd.add_argument("--stagger-seconds", type=int, default=10)
        if action == "run":
            cmd.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, gpus=args.gpus, stagger_seconds=args.stagger_seconds)
    elif args.action == "run":
        run(batch, resume=args.resume)
    elif args.action == "summarize":
        s = summarize_unified(batch)
        print(json.dumps({k: v for k, v in s.items() if k != "runs"}, indent=2))
    else:
        plan = read(batch / PLAN_FILE)
        for seed in plan["seeds"]:
            s3 = read(batch / f"seed{seed}/{STATUS_FILE}")
            print(f"seed{seed} GPU{s3.get('gpu')} | {s3['status']} | {s3.get('method') or '-'} | "
                  f"supp3 {len(s3['completed'])}/1, {len(s3.get('failed', []))} failed | {s3['updated']}")


if __name__ == "__main__":
    main()
