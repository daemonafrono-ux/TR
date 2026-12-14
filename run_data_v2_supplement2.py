"""Append two controlled-comparison methods into Batch 007 (save/007_DataV2_5methods_4seeds):

1. shared_private_grouped_uv : shared_private + grouped_uv (TR rank=4)
2. ffn_cross_uv              : shared ffn_cross + uv (non-grouped, TR rank=4)

Together with existing ffn_cross_grouped_uv and shared_private_uv, these complete the
exact 2x2 factorial (shared vs shared_private) x (uv vs grouped_uv) inside Batch 007.

Execution policy:
- Waits until genuinely idle GPUs are available (3 consecutive samples, 30s apart,
  memory.used <= 1024 MiB, memory.free >= 90000 MiB, utilization.gpu <= 5%).
- Uses at most 4 idle GPUs concurrently (never preempts busy GPUs).
- Runs tasks in parallel on each claimed GPU (up to max_parallel_per_gpu, default 2 when
  4 GPUs are available or up to 3 if fewer GPUs free first), with 25s startup stagger and
  live >= 26 GiB free-VRAM admission check before each launch to guarantee zero OOM.
- Keeps original runtime/, runtime_supplement/, all 36 prior runs, and all 4 validation
  manifests untouched; updates unified 11-method (44-run) summary.json & per_seed.csv.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time

from run_data_v2_comparison import (
    BATCH, COMMON, DATA_ROOT, METHODS as BASE_METHODS, ROOT, SUMMARY_LOCK,
    TASKS, aggregate, now, observe_gpu, read, reap_child, result_row,
    write, write_csv,
)
from run_data_v2_supplement import SUPPLEMENT_METHODS
from trcore.config import parse_config
from trcore.data import digest

SUPPLEMENT2_METHODS = {
    "shared_private_grouped_uv": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv",
        "--tr-rank", "4", "--layer-routing", "shared_private",
    ),
    "ffn_cross_uv": (
        "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv",
        "--tr-rank", "4",
    ),
}
ALL_11_METHODS = {**BASE_METHODS, **SUPPLEMENT_METHODS, **SUPPLEMENT2_METHODS}
SUPPLEMENT2_ORDERS = {
    7: ("shared_private_grouped_uv", "ffn_cross_uv"),
    42: ("ffn_cross_uv", "shared_private_grouped_uv"),
    3407: ("shared_private_grouped_uv", "ffn_cross_uv"),
    2025: ("ffn_cross_uv", "shared_private_grouped_uv"),
}
PLAN_FILE = "supplement2_group_config.json"
STATUS_FILE = "supplement2_queue_status.json"
ALLOWED_PROTOCOL_DIFFS = {
    "method", "sharing", "compute", "tr_rank", "layer_routing",
    "lora_rank", "lora_alpha", "teacher", "name", "gpu",
}


def query_all_gpus():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    gpus = []
    for row in csv.reader(io.StringIO(out), skipinitialspace=True):
        if not row:
            continue
        gpus.append({
            "index": int(row[0]),
            "uuid": row[1],
            "name": row[2],
            "memory_used_mib": int(row[3]),
            "memory_free_mib": int(row[4]),
            "memory_total_mib": int(row[5]),
            "util_pct": int(row[6]),
        })
    return gpus


def method_flags(batch, seed, gpu_selector, method):
    return [
        *COMMON, "--seed", str(seed), "--split-seed", str(seed),
        "--split-manifest", str(batch / f"seed{seed}/validation_manifest.json"),
        "--data-root", str(DATA_ROOT), "--model-path", str(ROOT / "models/t5-base"),
        "--save-root", str(batch / f"seed{seed}"), "--gpu", str(gpu_selector),
        *SUPPLEMENT2_METHODS[method], "--name", method,
    ]


def replace_gpu_flag(command, gpu_selector):
    cmd = list(command)
    idx = cmd.index("--gpu")
    cmd[idx + 1] = str(gpu_selector)
    return cmd


def summarize_unified(batch=BATCH):
    """Build unified 11-method summary.json and per_seed.csv inside Batch 007."""
    batch = Path(batch).absolute()
    base_plan = read(batch / "group_config.json")
    expected = sum(len(lane["order"]) for lane in base_plan["seeds"].values())
    for plan_name in ("supplement_group_config.json", PLAN_FILE, "supplement3_group_config.json"):
        p = batch / plan_name
        if p.is_file():
            expected += sum(len(lane["order"]) for lane in read(p)["seeds"].values())
    with SUMMARY_LOCK:
        rows, failed = [], []
        for seed in base_plan["seeds"]:
            folder = batch / f"seed{seed}"
            for status_name in ("queue_status.json", "supplement_queue_status.json", STATUS_FILE, "supplement3_queue_status.json"):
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
        method_order = list(dict.fromkeys([*ALL_11_METHODS, *(row["method"] for row in rows)]))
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


def prepare(batch=BATCH, max_gpus=4, max_parallel_per_gpu=3, stagger_seconds=25,
            idle_samples=3, idle_poll_seconds=30, max_idle_used_mib=1024, min_idle_free_mib=90000,
            max_idle_util_pct=5, min_launch_free_mib=26000, python_exe=None):
    from trcore.model import dependency_info

    batch = Path(batch).absolute()
    if not (batch / "group_config.json").is_file():
        raise FileNotFoundError(f"Base Batch 007 not found in {batch}")
    if (batch / PLAN_FILE).exists():
        raise FileExistsError(f"Supplement2 already prepared: {batch / PLAN_FILE}")
    runtime = batch / "runtime_supplement"
    if not (runtime / "train.py").is_file():
        raise FileNotFoundError(f"Expected frozen runtime_supplement in {runtime}")

    original = read(batch / "group_config.json")
    python_exe = str(Path(python_exe or sys.executable).absolute())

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
        "supplement2_methods": list(SUPPLEMENT2_METHODS),
        "library_versions": dependency_info(),
        "max_gpus": int(max_gpus),
        "concurrency_per_gpu": int(max_parallel_per_gpu),
        "launch_stagger_seconds": int(stagger_seconds),
        "idle_policy": {
            "stable_samples": int(idle_samples),
            "poll_seconds": int(idle_poll_seconds),
            "max_used_mib": int(max_idle_used_mib),
            "min_free_mib": int(min_idle_free_mib),
            "max_util_pct": int(max_idle_util_pct),
            "min_launch_free_mib": int(min_launch_free_mib),
        },
        "child_env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        "gpu_sample_seconds": 30,
        "failure_policy": "Record each failed method and immediately continue remaining jobs.",
        "runtime_sha256": {
            path.relative_to(runtime).as_posix(): digest(path)
            for path in sorted(runtime.rglob("*")) if path.is_file()
        },
        "seeds": {},
    }

    for seed, order in SUPPLEMENT2_ORDERS.items():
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
        for method in order:
            if list(folder.glob(f"[0-9]*_{method}_seed{seed}_*")):
                raise FileExistsError(f"Run already exists for seed{seed}/{method}")
            # Placeholder --gpu 0 for dry-run validation; replaced with claimed idle GPU UUID at launch.
            flags = method_flags(batch, seed, "0", method)
            parse_config(flags)
            cmd = [python_exe, "-u", str(runtime / "train.py"), *flags]
            out = subprocess.check_output([*cmd, "--dry-run"], cwd=str(ROOT), text=True)
            parsed, _ = json.JSONDecoder().raw_decode(out)
            diffs = {k for k in (ref_cfg.keys() | parsed.keys()) if ref_cfg.get(k) != parsed.get(k)}
            unexpected = diffs - ALLOWED_PROTOCOL_DIFFS
            if unexpected:
                raise ValueError(f"Protocol drift for seed{seed}/{method}: {sorted(unexpected)}")
            if method == "shared_private_grouped_uv":
                assert parsed["compute"] == "grouped_uv" and parsed["layer_routing"] == "shared_private"
                assert parsed["tr_rank"] == 4 and parsed["teacher"] is False
            elif method == "ffn_cross_uv":
                assert parsed["compute"] == "uv" and parsed["layer_routing"] == "none"
                assert parsed["tr_rank"] == 4 and parsed["teacher"] is False
            commands[method] = cmd
        print(f"seed{seed}: verified manifest + 2 supplemental dry-runs (shared_private_grouped_uv, ffn_cross_uv)", flush=True)
        plan["seeds"][str(seed)] = {
            "order": list(order),
            "commands": commands,
            "split_sha256": split_sha,
        }

    for seed, lane in plan["seeds"].items():
        write(batch / f"seed{seed}" / STATUS_FILE, {
            "status": "prepared",
            "seed": int(seed),
            "gpu": None,
            "order": lane["order"],
            "completed": [],
            "failed": [],
            "active_jobs": {},
            "updated": now(),
        })
    write(batch / PLAN_FILE, plan)
    summarize_unified(batch)
    print(f"Prepared 8 supplement2 runs in {batch}; no training started by prepare.", flush=True)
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
        for method, cmd in lane["commands"].items():
            parse_config(cmd[3:])

    states = {}
    pending_jobs = []  # list of (seed_int, method)
    for seed, lane in plan["seeds"].items():
        st = read(batch / f"seed{seed}" / STATUS_FILE)
        if st["status"] != "prepared" and not resume:
            raise RuntimeError(f"Refusing to relaunch seed{seed} supplement2 in state {st['status']} without --resume")
        st.setdefault("completed", [])
        st.setdefault("failed", [])
        st.setdefault("active_jobs", {})
        done = {j["method"] for j in st["completed"]}
        for method in lane["order"]:
            if method not in done:
                pending_jobs.append((int(seed), method))
        st["status"] = "waiting_for_idle_gpu" if any(s == int(seed) for s, _ in pending_jobs) else "completed"
        st["updated"] = now()
        write(batch / f"seed{seed}" / STATUS_FILE, st)
        states[int(seed)] = st

    if not pending_jobs:
        print(f"{now()} All 8 supplement2 runs already completed.", flush=True)
        summarize_unified(batch)
        return

    idle_cfg = plan["idle_policy"]
    max_gpus = int(plan["max_gpus"])
    max_per_gpu = int(plan["concurrency_per_gpu"])
    stagger = int(plan["launch_stagger_seconds"])
    min_launch_free = int(idle_cfg["min_launch_free_mib"])

    state_lock = Lock()
    # Dynamic GPU scheduler state
    idle_streaks = {}      # gpu_idx -> consecutive idle sample count
    claimed_gpus = {}      # gpu_idx -> {"uuid": str, "running": set[(seed, method)], "last_launch": float|None}
    running_futures = {}   # Future -> (seed, method, gpu_idx)

    def update_seed_status(seed_int):
        st = states[seed_int]
        folder = batch / f"seed{seed_int}"
        lane_order = plan["seeds"][str(seed_int)]["order"]
        done_set = {j["method"] for j in st["completed"]}
        fail_set = {j["method"] for j in st["failed"]}
        act = st["active_jobs"]
        if act:
            st["status"] = "running_parallel" if len(act) > 1 else "running"
            st["method"] = ",".join(act)
            st["training_pid"] = next(iter(act.values()))["pid"]
            st["gpu"] = next(iter(act.values()))["gpu"]
        elif len(done_set) + len(fail_set) == len(lane_order):
            st["status"] = "completed_with_failures" if st["failed"] else "completed"
            st["method"] = None
            st["training_pid"] = None
        else:
            st["status"] = "waiting_for_idle_gpu"
            st["method"] = None
            st["training_pid"] = None
        st["updated"] = now()
        write(folder / STATUS_FILE, st)

    def execute_job(seed_int, method, gpu_idx, gpu_uuid):
        folder = batch / f"seed{seed_int}"
        launch_log = folder / f"{method}.launch.log"
        cmd = replace_gpu_flag(plan["seeds"][str(seed_int)]["commands"][method], gpu_uuid)
        env = dict(os.environ)
        env.update(plan.get("child_env", {}))
        monitor = {"gpu_query_errors": 0}
        returncode, failure = None, None
        process = None
        mode = "a" if resume and launch_log.exists() else "w"
        print(f"{now()} seed{seed_int} GPU{gpu_idx}: starting {method}", flush=True)
        try:
            with launch_log.open(mode, encoding="utf-8") as stream:
                process = subprocess.Popen(cmd, cwd=plan["launch_cwd"], env=env,
                                           stdout=stream, stderr=subprocess.STDOUT)
                with state_lock:
                    states[seed_int]["active_jobs"][method] = {
                        "pid": process.pid, "gpu": gpu_idx, "gpu_uuid": gpu_uuid, "started": now(),
                    }
                    update_seed_status(seed_int)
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
                            states[seed_int]["gpu_observation"] = obs
                            update_seed_status(seed_int)
            runs = sorted(folder.glob(f"[0-9]*_{method}_seed{seed_int}_*"))
            completed_runs = [r for r in runs if (r / "experiment_summary.json").is_file()
                              and read(r / "experiment_summary.json").get("status") == "completed"]
            if returncode != 0 or not completed_runs:
                failure = f"{method} did not complete (exit={returncode}, run directories={len(runs)})"
            else:
                chosen = completed_runs[-1]
                result_row(chosen, seed_int, method, gpu_idx, **monitor)
                with state_lock:
                    states[seed_int]["completed"].append({
                        "method": method, "gpu": gpu_idx, "run_dir": str(chosen),
                        "returncode": returncode, "log_path": str(launch_log),
                        "ended": now(), **monitor,
                    })
                    states[seed_int]["failed"] = [f for f in states[seed_int]["failed"] if f["method"] != method]
                print(f"{now()} seed{seed_int} GPU{gpu_idx}: completed {method} -> {chosen.name}", flush=True)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            if process is not None:
                returncode = reap_child(process)
        finally:
            with state_lock:
                states[seed_int]["active_jobs"].pop(method, None)
                if failure is not None:
                    states[seed_int]["failed"].append({
                        "method": method, "gpu": gpu_idx, "returncode": returncode,
                        "log_path": str(launch_log), "error": failure, "ended": now(), **monitor,
                    })
                    print(f"{now()} seed{seed_int} GPU{gpu_idx}: FAILED {method}: {failure}", flush=True)
                update_seed_status(seed_int)
                if gpu_idx in claimed_gpus:
                    claimed_gpus[gpu_idx]["running"].discard((seed_int, method))
            summarize_unified(batch)

    print(f"{now()} Waiting for idle GPUs (max_gpus={max_gpus}, max_per_gpu={max_per_gpu}, "
          f"stable={idle_cfg['stable_samples']}x{idle_cfg['poll_seconds']}s, pending={len(pending_jobs)})...", flush=True)
    last_wait_log = 0.0

    with ThreadPoolExecutor(max_workers=max_gpus * max_per_gpu) as pool:
        while pending_jobs or running_futures:
            # 1. Reap completed futures
            for fut in [f for f in list(running_futures) if f.done()]:
                running_futures.pop(fut)
                fut.result()

            if not pending_jobs and not running_futures:
                break

            # 2. Poll all GPUs
            try:
                gpu_list = query_all_gpus()
            except Exception as err:
                print(f"{now()} nvidia-smi query error: {err}", flush=True)
                time.sleep(idle_cfg["poll_seconds"])
                continue
            gpu_map = {g["index"]: g for g in gpu_list}

            # Release claimed GPUs that have no running jobs AND no pending jobs needing them
            if not pending_jobs:
                time.sleep(15)
                continue

            # Update idle streaks for unclaimed GPUs
            for g in gpu_list:
                idx = g["index"]
                if idx in claimed_gpus:
                    continue
                is_idle = (
                    g["memory_used_mib"] <= idle_cfg["max_used_mib"]
                    and g["memory_free_mib"] >= idle_cfg["min_free_mib"]
                    and g["util_pct"] <= idle_cfg["max_util_pct"]
                )
                idle_streaks[idx] = idle_streaks.get(idx, 0) + 1 if is_idle else 0

            # Claim newly stable idle GPUs up to max_gpus (and no more than needed for pending jobs)
            while len(claimed_gpus) < max_gpus and pending_jobs:
                ready = [g["index"] for g in gpu_list
                         if g["index"] not in claimed_gpus
                         and idle_streaks.get(g["index"], 0) >= idle_cfg["stable_samples"]]
                if not ready:
                    break
                # Prefer GPUs that still have no tasks, deterministic lowest index
                chosen_idx = ready[0]
                claimed_gpus[chosen_idx] = {
                    "uuid": gpu_map[chosen_idx]["uuid"],
                    "running": set(),
                    "last_launch": None,
                }
                print(f"{now()} Claimed idle GPU {chosen_idx} ({gpu_map[chosen_idx]['uuid']}, "
                      f"free={gpu_map[chosen_idx]['memory_free_mib']} MiB); claimed={sorted(claimed_gpus)}", flush=True)

            # 3. Dispatch pending jobs onto claimed GPUs (preferring least-loaded GPU, obeying stagger & free VRAM)
            dispatched = False
            if claimed_gpus and pending_jobs:
                # Target balanced concurrency: if 4 GPUs are claimed for 8 jobs, each gets 2 jobs naturally!
                for g_idx in sorted(claimed_gpus, key=lambda i: len(claimed_gpus[i]["running"])):
                    if not pending_jobs:
                        break
                    slot = claimed_gpus[g_idx]
                    if len(slot["running"]) >= max_per_gpu:
                        continue
                    g_info = gpu_map[g_idx]
                    # Safety VRAM gate before launching another concurrent process on this GPU
                    if g_info["memory_free_mib"] < min_launch_free:
                        continue
                    if slot["last_launch"] is not None and (time.monotonic() - slot["last_launch"]) < stagger:
                        continue
                    seed_int, method = pending_jobs.pop(0)
                    slot["running"].add((seed_int, method))
                    slot["last_launch"] = time.monotonic()
                    fut = pool.submit(execute_job, seed_int, method, g_idx, slot["uuid"])
                    running_futures[fut] = (seed_int, method, g_idx)
                    dispatched = True

            # Periodic status log while waiting for idle GPUs
            if not claimed_gpus and (time.monotonic() - last_wait_log) >= 300:
                summary_str = ", ".join(f"G{g['index']}:{g['memory_used_mib']}M/{g['util_pct']}%" for g in gpu_list)
                streaks = {k: v for k, v in idle_streaks.items() if v > 0}
                print(f"{now()} Still waiting for idle GPU (pending={len(pending_jobs)}, streaks={streaks}) | {summary_str}", flush=True)
                last_wait_log = time.monotonic()

            time.sleep(5 if dispatched else idle_cfg["poll_seconds"])

    s = summarize_unified(batch)
    print(f"{now()} Batch 007 supplement2 finished: completed={s['completed_runs']}/{s['expected_runs']}, failed={s['failed_runs']}", flush=True)
    if s["failed_runs"] > 0:
        raise RuntimeError(f"Batch 007 supplement2 finished with failures: {s['failed']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run", "status", "summarize"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--batch", type=Path, default=BATCH)
        if action == "prepare":
            cmd.add_argument("--max-gpus", type=int, default=4)
            cmd.add_argument("--max-parallel-per-gpu", type=int, default=3)
            cmd.add_argument("--stagger-seconds", type=int, default=25)
        if action == "run":
            cmd.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, max_gpus=args.max_gpus, max_parallel_per_gpu=args.max_parallel_per_gpu,
                stagger_seconds=args.stagger_seconds)
    elif args.action == "run":
        run(batch, resume=args.resume)
    elif args.action == "summarize":
        s = summarize_unified(batch)
        print(json.dumps({k: v for k, v in s.items() if k != "runs"}, indent=2))
    else:
        plan = read(batch / PLAN_FILE)
        for seed in plan["seeds"]:
            b = read(batch / f"seed{seed}/queue_status.json")
            s1 = read(batch / f"seed{seed}/supplement_queue_status.json")
            s2 = read(batch / f"seed{seed}/{STATUS_FILE}")
            tot = len(b["completed"]) + len(s1["completed"]) + len(s2["completed"])
            print(f"seed{seed} GPU{s2.get('gpu') if s2.get('gpu') is not None else '-'} | {s2['status']} | "
                  f"{s2.get('method') or '-'} | supp2 {len(s2['completed'])}/2 (total {tot}/11), "
                  f"{len(s2.get('failed', []))} failed | {s2['updated']}")


if __name__ == "__main__":
    main()
