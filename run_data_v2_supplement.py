"""Append four supplemental methods directly into Batch 007 (save/007_DataV2_5methods_4seeds).

Supplemental methods (identical protocol, splits, and hyperparameters to Batch 007):
1. shared_private_uv_teacher : shared_private_uv (TR rank=4) + Mean Teacher
2. shared_private_uv_rank1   : shared_private_uv with TR rank=1
3. lora4                     : official PEFT LoRA rank=4, alpha=8
4. lora8                     : official PEFT LoRA rank=8, alpha=16

Original 20 runs, original frozen runtime/, and original validation_manifest.json files
are strictly preserved read-only. Unified summary.json and per_seed.csv include all 9
methods (36 total runs) inside save/007_DataV2_5methods_4seeds.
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
from trcore.config import parse_config
from trcore.data import digest

SUPPLEMENT_METHODS = {
    "shared_private_uv_teacher": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv",
        "--tr-rank", "4", "--layer-routing", "shared_private", "--teacher",
    ),
    "shared_private_uv_rank1": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv",
        "--tr-rank", "1", "--layer-routing", "shared_private",
    ),
    "lora4": ("--method", "lora4", "--lora-alpha", "8"),
    "lora8": ("--method", "lora8", "--lora-alpha", "16"),
}
ALL_METHODS = {**BASE_METHODS, **SUPPLEMENT_METHODS}
SUPPLEMENT_ORDERS = {
    7: ("shared_private_uv_teacher", "shared_private_uv_rank1", "lora4", "lora8"),
    42: ("lora4", "lora8", "shared_private_uv_teacher", "shared_private_uv_rank1"),
    3407: ("lora8", "shared_private_uv_rank1", "lora4", "shared_private_uv_teacher"),
    2025: ("shared_private_uv_rank1", "shared_private_uv_teacher", "lora8", "lora4"),
}
PLAN_FILE = "supplement_group_config.json"
STATUS_FILE = "supplement_queue_status.json"
ALLOWED_PROTOCOL_DIFFS = {
    "method", "sharing", "compute", "tr_rank", "layer_routing",
    "lora_rank", "lora_alpha", "teacher", "name", "gpu",
}


def method_flags(batch, seed, gpu_selector, method):
    return [
        *COMMON, "--seed", str(seed), "--split-seed", str(seed),
        "--split-manifest", str(batch / f"seed{seed}/validation_manifest.json"),
        "--data-root", str(DATA_ROOT), "--model-path", str(ROOT / "models/t5-base"),
        "--save-root", str(batch / f"seed{seed}"), "--gpu", str(gpu_selector),
        *SUPPLEMENT_METHODS[method], "--name", method,
    ]


def summarize_unified(batch=BATCH):
    """Build unified 9-method summary.json and per_seed.csv inside Batch 007."""
    batch = Path(batch).absolute()
    base_plan = read(batch / "group_config.json")
    supp_path = batch / PLAN_FILE
    supp_plan = read(supp_path) if supp_path.is_file() else None
    with SUMMARY_LOCK:
        rows, failed = [], []
        expected = sum(len(lane["order"]) for lane in base_plan["seeds"].values())
        if supp_plan is not None:
            expected += sum(len(lane["order"]) for lane in supp_plan["seeds"].values())
        for seed in base_plan["seeds"]:
            folder = batch / f"seed{seed}"
            for status_name in ("queue_status.json", STATUS_FILE):
                sp = folder / status_name
                if not sp.is_file():
                    continue
                state = read(sp)
                for job in state.get("completed", []):
                    rows.append(result_row(
                        Path(job["run_dir"]), seed, job["method"], state["gpu"],
                        gpu_query_errors=job.get("gpu_query_errors", 0)))
                failed.extend(
                    {"seed": int(seed), "gpu": state["gpu"], **job}
                    for job in state.get("failed", [])
                )
        summary = {
            "complete": len(rows) == expected,
            "finished": len(rows) + len(failed) == expected,
            "expected_runs": expected,
            "completed_runs": len(rows),
            "failed_runs": len(failed),
            "methods": list(ALL_METHODS),
            "runs": rows,
            "failed": failed,
            "aggregate": {
                method: aggregate(values) for method in ALL_METHODS
                if (values := [row for row in rows if row["method"] == method])
            },
        }
        write_csv(batch / "per_seed.csv", rows)
        write(batch / "summary.json", summary)
        return summary


def prepare(batch=BATCH, gpus=(1, 2, 6, 7), python_exe=None, max_parallel_per_gpu=3, stagger_seconds=25):
    from trcore.model import dependency_info

    batch = Path(batch).absolute()
    if not (batch / "group_config.json").is_file():
        raise FileNotFoundError(f"Base Batch 007 not found in {batch}")
    if (batch / PLAN_FILE).exists():
        raise FileExistsError(f"Supplement already prepared: {batch / PLAN_FILE}")
    if max_parallel_per_gpu < 1 or stagger_seconds < 0:
        raise ValueError("Invalid concurrency or stagger")
    if len(gpus) != len(SUPPLEMENT_ORDERS) or len(set(gpus)) != len(gpus) or any(g < 0 for g in gpus):
        raise ValueError("Provide four distinct nonnegative GPU indices")

    original = read(batch / "group_config.json")
    python_exe = str(Path(python_exe or sys.executable).absolute())
    gpu_meta = {}
    for g in gpus:
        [(uuid,)] = smi(g, "--query-gpu=uuid")
        gpu_meta[g] = {"uuid": uuid, **observe_gpu(g)}

    runtime = batch / "runtime_supplement"
    if runtime.exists():
        raise FileExistsError(f"Refusing to overwrite {runtime}")
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt",
                     "run_data_v2_comparison.py", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)

    plan = {
        "protocol": original["protocol"],
        "batch_name": batch.name,
        "reference_plan": str(batch / "group_config.json"),
        "created": now(),
        "launch_cwd": str(ROOT),
        "python_executable": python_exe,
        "data_root": str(DATA_ROOT),
        "tasks": list(TASKS),
        "supplement_methods": list(SUPPLEMENT_METHODS),
        "library_versions": dependency_info(),
        "gpus": {str(g): gpu_meta[g] for g in gpus},
        "concurrency_per_gpu": int(max_parallel_per_gpu),
        "launch_stagger_seconds": int(stagger_seconds),
        "child_env": ({"TR_CUDA_MEMORY_FRACTION": "0.92", "PYTORCH_CUDA_ALLOC_CONF": "garbage_collection_threshold:0.8"}
                      if os.name == "nt" else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
        "gpu_sample_seconds": 30,
        "failure_policy": "Record each failed method and immediately continue the lane.",
        "runtime_sha256": {
            path.relative_to(runtime).as_posix(): digest(path)
            for path in sorted(runtime.rglob("*")) if path.is_file()
        },
        "seeds": {},
    }

    for (seed, order), gpu in zip(SUPPLEMENT_ORDERS.items(), gpus, strict=True):
        folder = batch / f"seed{seed}"
        base_state = read(folder / "queue_status.json")
        if base_state.get("status") != "completed":
            raise RuntimeError(f"Original Batch 007 seed{seed} is not completed: {base_state.get('status')}")
        manifest = folder / "validation_manifest.json"
        split_sha = digest(manifest)
        if split_sha != original["seeds"][str(seed)]["split_sha256"]:
            raise ValueError(f"seed{seed} validation_manifest.json SHA256 mismatch vs original 007")
        [ref_job] = [j for j in base_state["completed"] if j["method"] == "shared_private_uv"]
        ref_cfg = read(Path(ref_job["run_dir"]) / "config.json")

        commands = {}
        for method in order:
            if list(folder.glob(f"[0-9]*_{method}_seed{seed}_*")):
                raise FileExistsError(f"Supplemental run already exists for seed{seed}/{method}")
            flags = method_flags(batch, seed, gpu_meta[gpu]["uuid"], method)
            config, _ = parse_config(flags)
            cmd = [python_exe, "-u", str(runtime / "train.py"), *flags]
            out = subprocess.check_output([*cmd, "--dry-run"], cwd=str(ROOT), text=True)
            parsed, _ = json.JSONDecoder().raw_decode(out)
            diffs = {k for k in (ref_cfg.keys() | parsed.keys()) if ref_cfg.get(k) != parsed.get(k)}
            unexpected = diffs - ALLOWED_PROTOCOL_DIFFS
            if unexpected:
                raise ValueError(f"Protocol drift for seed{seed}/{method}: {sorted(unexpected)}")
            # Spot-check exact method specs
            if method == "shared_private_uv_teacher":
                assert parsed["tr_rank"] == 4 and parsed["teacher"] is True and parsed["layer_routing"] == "shared_private"
            elif method == "shared_private_uv_rank1":
                assert parsed["tr_rank"] == 1 and parsed["teacher"] is False and parsed["layer_routing"] == "shared_private"
            elif method == "lora4":
                assert parsed["method"] == "lora4" and parsed["lora_rank"] == 4 and parsed["lora_alpha"] == 8
            elif method == "lora8":
                assert parsed["method"] == "lora8" and parsed["lora_rank"] == 8 and parsed["lora_alpha"] == 16
            commands[method] = cmd
        print(f"seed{seed} (GPU {gpu}): verified manifest + 4 supplemental dry-runs", flush=True)
        plan["seeds"][str(seed)] = {
            "gpu": gpu,
            "gpu_uuid": gpu_meta[gpu]["uuid"],
            "order": list(order),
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
            "updated": now(),
        })
    write(batch / PLAN_FILE, plan)
    summarize_unified(batch)
    print(f"Prepared 16 supplemental runs in {batch}; no training started by prepare.", flush=True)
    return plan


def run_seed_lane(batch, seed, plan, resume=False, max_parallel_per_gpu=None):
    lane = plan["seeds"][str(seed)]
    folder = batch / f"seed{seed}"
    path = folder / STATUS_FILE
    state = read(path)
    if state["status"] != "prepared" and not resume:
        raise RuntimeError(f"Refusing to relaunch seed{seed} supplement in state {state['status']} without --resume")
    state.setdefault("completed", [])
    state.setdefault("failed", [])
    done_methods = {j["method"] for j in state["completed"]}
    concurrency = int(max_parallel_per_gpu or plan.get("concurrency_per_gpu", 3))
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
            summarize_unified(batch)

    with (folder / "supplement_gpu_samples.jsonl").open("a", encoding="utf-8") as log_stream:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(run_one, method, log_stream) for method in pending]
            for fut in as_completed(futures):
                fut.result()
        with state_lock:
            sync_state(status_override="completed_with_failures" if state["failed"] else "completed")
    return state


def run(batch=BATCH, resume=False, max_parallel_per_gpu=None):
    batch = Path(batch).absolute()
    plan = read(batch / PLAN_FILE)
    runtime = batch / "runtime_supplement"
    for relative, expected in plan["runtime_sha256"].items():
        if digest(runtime / relative) != expected:
            raise ValueError(f"Frozen supplement runtime changed: {relative}")
    for seed, lane in plan["seeds"].items():
        if digest(batch / f"seed{seed}/validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"Validation manifest changed: seed{seed}")
        for method, command in lane["commands"].items():
            parse_config(command[3:])

    failures = []
    with ThreadPoolExecutor(max_workers=len(plan["seeds"])) as pool:
        jobs = {pool.submit(run_seed_lane, batch, int(seed), plan, resume, max_parallel_per_gpu): seed
                for seed in plan["seeds"]}
        for job in as_completed(jobs):
            try:
                state = job.result()
                failures.extend((state["seed"], item["method"], item["error"]) for item in state["failed"])
            except Exception as error:
                failures.append((f"seed{jobs[job]}", str(error)))
    summarize_unified(batch)
    if failures:
        raise RuntimeError(f"Batch 007 supplement finished with failures: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run", "status", "summarize"):
        command = commands.add_parser(action)
        command.add_argument("--batch", type=Path, default=BATCH)
        if action == "prepare":
            command.add_argument("--gpus", type=int, nargs=4, default=[1, 2, 6, 7])
            command.add_argument("--max-parallel-per-gpu", type=int, default=3)
            command.add_argument("--stagger-seconds", type=int, default=25)
        if action == "run":
            command.add_argument("--resume", action="store_true")
            command.add_argument("--max-parallel-per-gpu", type=int, default=None)
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, tuple(args.gpus), max_parallel_per_gpu=args.max_parallel_per_gpu,
                stagger_seconds=args.stagger_seconds)
    elif args.action == "run":
        run(batch, resume=args.resume, max_parallel_per_gpu=args.max_parallel_per_gpu)
    elif args.action == "summarize":
        s = summarize_unified(batch)
        print(json.dumps({k: v for k, v in s.items() if k != "runs"}, indent=2))
    else:
        plan = read(batch / PLAN_FILE)
        for seed in plan["seeds"]:
            base = read(batch / f"seed{seed}/queue_status.json")
            supp = read(batch / f"seed{seed}/{STATUS_FILE}")
            print(f"seed{seed} GPU{supp['gpu']} | {supp['status']} | {supp.get('method') or '-'} | "
                  f"supp {len(supp['completed'])}/4 (total {len(base['completed']) + len(supp['completed'])}/9), "
                  f"{len(supp.get('failed', []))} failed | {supp['updated']} | GPU: {supp.get('gpu_observation', {})}")


if __name__ == "__main__":
    main()
