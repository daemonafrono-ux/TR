"""Batch 009: Re-verify Batch 008 (6 methods x 4 seeds, 100 ep, --no-early-stopping)
under the new equal-relative selection score (--selection-mode equal_relative, auto R0=σ_y)
and --keep-checkpoints 20.

Protocol diff vs Batch 008 is strictly verified during prepare() to contain ONLY:
  - keep_checkpoints: 3 -> 20
  - selection_mode: (legacy worst_plus_mean) -> equal_relative
  - selection_rul_reference: 0.0 (auto training-split RUL std σ_y)
  - location/device fields: save_root, split_manifest, gpu

Execution policy:
  - Continuously monitors all GPUs via nvidia-smi.
  - Claims genuinely idle GPUs (used <= 1024 MiB, free >= 90000 MiB, util <= 5% for
    3 consecutive samples 30s apart), up to at most 4 GPUs concurrently.
  - Assigns exactly ONE seed per claimed GPU; runs up to 3 methods in parallel on that
    GPU (~61 GiB / 95.8 GiB, 25s startup stagger, >= 26 GiB live free-VRAM gate) for
    zero OOM.
  - If a claimed GPU finishes its seed while other seeds are still waiting, it picks up
    the next waiting seed cleanly while respecting <= 4 GPUs total.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock
import time

from run_batch008_v2_noes import BATCH as BATCH_008, METHOD_REGISTRY, SEEDS
from run_data_v2_comparison import (
    DATA_ROOT, ROOT, SUMMARY_LOCK, TASKS,
    aggregate, now, observe_gpu, read, reap_child, result_row,
    write, write_csv,
)
from trcore.config import parse_config
from trcore.data import digest

BATCH = ROOT / "save/009_DataV2_NoES100_EqualRel_4seeds"
METHODS_009 = (
    "dynamic_core_bank",
    "shared_private_grouped_uv",
    "shared_private_uv",
    "ffn_cross_uv",
    "lora1",
    "lora16",
)
COMMON_009 = (
    "--tasks", *TASKS, "--output-mode", "hybrid", "--epochs", "100",
    "--no-early-stopping", "--patience", "10", "--min-epochs", "20", "--min-delta", "0.001",
    "--selection-mode", "equal_relative", "--selection-rul-reference", "0.0",
    "--balance-weight", "0.1", "--batch-size", "64", "--eval-batch-size", "128",
    "--learning-rate", "0.0003", "--warmup-ratio", "0.1", "--weight-decay", "0.01",
    "--adapter-dropout", "0.1", "--cross-kv-dropout", "independent", "--tr-rank", "4",
    "--tr-scale", "1", "--sampling", "softmax_size", "--validation-ratio", "0.2",
    "--prompt-length", "128", "--target-length", "6", "--keep-checkpoints", "20", "--profile-flops",
)
ALLOWED_DIFFS_VS_008 = {
    "keep_checkpoints", "selection_mode", "selection_rul_reference",
    "save_root", "split_manifest", "gpu",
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


def replace_gpu_flag(command, gpu_selector):
    cmd = list(command)
    idx = cmd.index("--gpu")
    cmd[idx + 1] = str(gpu_selector)
    return cmd


def method_flags(batch, seed, gpu_selector, method):
    return [
        *COMMON_009, "--seed", str(seed), "--split-seed", str(seed),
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
                    Path(job["run_dir"]), seed, job["method"], job.get("gpu", state.get("gpu")),
                    gpu_query_errors=job.get("gpu_query_errors", 0)))
            failed.extend(
                {"seed": int(seed), "gpu": job.get("gpu", state.get("gpu")), **job}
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


def prepare(batch=BATCH, max_gpus=4, max_parallel_per_gpu=3, stagger_seconds=25,
            idle_samples=3, idle_poll_seconds=30, max_idle_used_mib=1024, min_idle_free_mib=90000,
            max_idle_util_pct=5, min_launch_free_mib=26000, python_exe=None):
    from trcore.model import dependency_info

    batch = Path(batch).absolute()
    if batch.exists():
        raise FileExistsError(f"Refusing to replace existing batch: {batch}")
    ref008_plan = read(BATCH_008 / "group_config.json")
    ref008_summary = read(BATCH_008 / "summary.json")
    if ref008_summary.get("completed_runs") != 24:
        raise RuntimeError(f"Expected completed Batch 008 (24 runs), got {ref008_summary.get('completed_runs')}")
    ref008_runs = {(r["seed"], r["method"]): Path(r["run_dir"]) for r in ref008_summary["runs"]}

    python_exe = str(Path(python_exe or sys.executable).absolute())
    runtime = batch / "runtime"

    batch.mkdir(parents=True)
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)

    plan = {
        "protocol": "tr-clean-v1",
        "batch_name": batch.name,
        "reference_batch": str(BATCH_008),
        "early_stopping": False,
        "epochs": 100,
        "keep_checkpoints": 20,
        "selection_mode": "equal_relative",
        "selection_rul_reference": 0.0,
        "created": now(),
        "launch_cwd": str(ROOT),
        "python_executable": python_exe,
        "data_root": str(DATA_ROOT),
        "tasks": list(TASKS),
        "methods": list(METHODS_009),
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
        "failure_policy": "Record each failed method and continue remaining methods.",
        "runtime_sha256": {
            path.relative_to(runtime).as_posix(): digest(path)
            for path in sorted(runtime.rglob("*")) if path.is_file()
        },
        "seeds": {},
    }

    for seed in SEEDS:
        folder = batch / f"seed{seed}"
        folder.mkdir()
        src_manifest = BATCH_008 / f"seed{seed}/validation_manifest.json"
        if digest(src_manifest) != ref008_plan["seeds"][str(seed)]["split_sha256"]:
            raise ValueError(f"Batch 008 seed{seed} validation_manifest.json SHA256 mismatch")
        dst_manifest = folder / "validation_manifest.json"
        shutil.copy2(src_manifest, dst_manifest)
        split_sha = digest(dst_manifest)

        commands = {}
        for method in METHODS_009:
            flags = method_flags(batch, seed, "0", method)
            parse_config(flags)
            cmd = [python_exe, "-u", str(runtime / "train.py"), *flags]
            out = subprocess.check_output([*cmd, "--dry-run"], cwd=str(ROOT), text=True)
            parsed, _ = json.JSONDecoder().raw_decode(out)
            ref_cfg = read(ref008_runs[(seed, method)] / "config.json")
            diffs = {k for k in (ref_cfg.keys() | parsed.keys()) if ref_cfg.get(k) != parsed.get(k)}
            unexpected = diffs - ALLOWED_DIFFS_VS_008
            if unexpected:
                raise ValueError(f"Protocol drift vs 008 for seed{seed}/{method}: {sorted(unexpected)}")
            assert parsed["keep_checkpoints"] == 20
            assert parsed["selection_mode"] == "equal_relative"
            assert parsed["selection_rul_reference"] == 0.0
            assert parsed["early_stopping"] is False and parsed["epochs"] == 100
            commands[method] = cmd
        print(f"seed{seed}: copied 008 manifest + verified 6 dry-runs (exact diff vs 008 checked)", flush=True)
        plan["seeds"][str(seed)] = {
            "order": list(METHODS_009),
            "commands": commands,
            "split_sha256": split_sha,
        }
        write(folder / "queue_status.json", {
            "status": "prepared",
            "seed": int(seed),
            "gpu": None,
            "order": list(METHODS_009),
            "completed": [],
            "failed": [],
            "active_jobs": {},
            "updated": now(),
        })

    write(batch / "group_config.json", plan)
    summarize(batch)
    print(f"Prepared Batch 009 in {batch} (6 methods x 4 seeds = 24 runs); no training started.", flush=True)
    return plan


def run_seed_on_gpu(batch, seed_int, gpu_idx, gpu_uuid, plan, *, resume=False):
    lane = plan["seeds"][str(seed_int)]
    folder = batch / f"seed{seed_int}"
    status_path = folder / "queue_status.json"
    state = read(status_path)
    state.setdefault("completed", [])
    state.setdefault("failed", [])
    state.setdefault("active_jobs", {})
    done_methods = {j["method"] for j in state["completed"]}
    pending = [m for m in lane["order"] if m not in done_methods]
    if not pending:
        return state

    concurrency = int(plan.get("concurrency_per_gpu", 3))
    stagger = int(plan.get("launch_stagger_seconds", 25))
    min_free_mib = int(plan["idle_policy"]["min_launch_free_mib"])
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
            gpu=gpu_idx,
            gpu_uuid=gpu_uuid,
            method=",".join(active_jobs) if active_jobs else None,
            training_pid=next(iter(active_jobs.values()))["pid"] if active_jobs else None,
            active_jobs={m: dict(info) for m, info in active_jobs.items()},
            updated=now(),
        )
        if obs is not None:
            state["gpu_observation"] = obs
        write(status_path, state)

    def run_one(method):
        while True:
            obs = observe_gpu(gpu_idx)
            free_mib = obs["memory_total_mib"] - obs["memory_used_mib"]
            if free_mib >= min_free_mib:
                break
            print(f"{now()} seed{seed_int} GPU{gpu_idx}: waiting for >= {min_free_mib} MiB free "
                  f"(currently {free_mib} MiB) before launching {method}...", flush=True)
            time.sleep(30)

        if stagger > 0:
            with launch_lock:
                if last_launch[0] is not None:
                    wait = stagger - (time.monotonic() - last_launch[0])
                    if wait > 0:
                        time.sleep(wait)
                last_launch[0] = time.monotonic()

        cmd = replace_gpu_flag(lane["commands"][method], gpu_uuid)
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
                process = subprocess.Popen(cmd, cwd=plan["launch_cwd"], env=env,
                                           stdout=stream, stderr=subprocess.STDOUT)
                with state_lock:
                    active_jobs[method] = {"pid": process.pid, "gpu": gpu_idx, "gpu_uuid": gpu_uuid, "started": now()}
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

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(run_one, m) for m in pending]
        for fut in futs:
            fut.result()

    with state_lock:
        sync_state(status_override="completed_with_failures" if state["failed"] else "completed")
    print(f"{now()} seed{seed_int} GPU{gpu_idx}: FINISHED ALL METHODS ({len(state['completed'])}/{len(lane['order'])} completed, "
          f"{len(state['failed'])} failed)", flush=True)
    return state


def run(batch=BATCH, resume=False):
    batch = Path(batch).absolute()
    plan = read(batch / "group_config.json")
    runtime = batch / "runtime"
    for relative, expected in plan["runtime_sha256"].items():
        if digest(runtime / relative) != expected:
            raise ValueError(f"Frozen runtime changed: {relative}")
    for seed_str, lane in plan["seeds"].items():
        if digest(batch / f"seed{seed_str}/validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"Prepared manifest changed: seed{seed_str}")
        for cmd in lane["commands"].values():
            parse_config(cmd[3:])

    waiting_seeds = []
    for seed in SEEDS:
        st_path = batch / f"seed{seed}/queue_status.json"
        st = read(st_path)
        if st["status"] != "prepared" and not resume:
            raise RuntimeError(f"Refusing to relaunch seed{seed} in state {st['status']} without --resume")
        done = {j["method"] for j in st.get("completed", [])}
        if len(done) < len(plan["seeds"][str(seed)]["order"]):
            waiting_seeds.append(seed)
            st["status"] = "waiting_for_idle_gpu"
            st["updated"] = now()
            write(st_path, st)

    if not waiting_seeds:
        print(f"{now()} All 24 Batch 009 runs already completed.", flush=True)
        summarize(batch)
        return

    idle_cfg = plan["idle_policy"]
    max_gpus = int(plan["max_gpus"])
    idle_streaks = {}      # gpu_idx -> consecutive idle count
    claimed_gpus = {}      # gpu_idx -> {"uuid": str, "seed": int, "future": Future}
    last_wait_log = 0.0

    print(f"{now()} Batch 009 scheduler started: waiting_seeds={waiting_seeds}, max_gpus={max_gpus}, "
          f"concurrency_per_gpu={plan['concurrency_per_gpu']}, "
          f"idle_rule=({idle_cfg['stable_samples']}x{idle_cfg['poll_seconds']}s, "
          f"used<={idle_cfg['max_used_mib']}M, free>={idle_cfg['min_free_mib']}M, util<={idle_cfg['max_util_pct']}%)",
          flush=True)

    with ThreadPoolExecutor(max_workers=max_gpus) as pool:
        while waiting_seeds or claimed_gpus:
            # 1. Check finished seed lanes; reuse GPU if another seed is still waiting
            for g_idx in list(claimed_gpus):
                info = claimed_gpus[g_idx]
                if info["future"].done():
                    info["future"].result()
                    if waiting_seeds:
                        next_seed = waiting_seeds.pop(0)
                        print(f"{now()} Reusing claimed GPU {g_idx} for waiting seed{next_seed}", flush=True)
                        fut = pool.submit(run_seed_on_gpu, batch, next_seed, g_idx, info["uuid"], plan, resume=resume)
                        claimed_gpus[g_idx] = {"uuid": info["uuid"], "seed": next_seed, "future": fut}
                    else:
                        print(f"{now()} Releasing GPU {g_idx} (no waiting seeds left).", flush=True)
                        claimed_gpus.pop(g_idx)

            if not waiting_seeds and not claimed_gpus:
                break

            if not waiting_seeds or len(claimed_gpus) >= max_gpus:
                time.sleep(15)
                continue

            # 2. Poll all GPUs for newly idle GPUs
            try:
                gpu_list = query_all_gpus()
            except Exception as err:
                print(f"{now()} nvidia-smi query error: {err}", flush=True)
                time.sleep(idle_cfg["poll_seconds"])
                continue
            gpu_map = {g["index"]: g for g in gpu_list}

            for g in gpu_list:
                idx = g["index"]
                if idx in claimed_gpus:
                    idle_streaks[idx] = 0
                    continue
                is_idle = (
                    g["memory_used_mib"] <= idle_cfg["max_used_mib"]
                    and g["memory_free_mib"] >= idle_cfg["min_free_mib"]
                    and g["util_pct"] <= idle_cfg["max_util_pct"]
                )
                idle_streaks[idx] = idle_streaks.get(idx, 0) + 1 if is_idle else 0

            # Claim newly confirmed idle GPUs and immediately assign 1 waiting seed each
            ready = [g["index"] for g in gpu_list
                     if g["index"] not in claimed_gpus
                     and idle_streaks.get(g["index"], 0) >= idle_cfg["stable_samples"]]
            for g_idx in ready:
                if not waiting_seeds or len(claimed_gpus) >= max_gpus:
                    break
                seed = waiting_seeds.pop(0)
                uuid = gpu_map[g_idx]["uuid"]
                idle_streaks[g_idx] = 0
                print(f"{now()} Claimed idle GPU {g_idx} ({uuid}, free={gpu_map[g_idx]['memory_free_mib']} MiB) "
                      f"-> assigning seed{seed} (6 methods, {plan['concurrency_per_gpu']} parallel/GPU)", flush=True)
                fut = pool.submit(run_seed_on_gpu, batch, seed, g_idx, uuid, plan, resume=resume)
                claimed_gpus[g_idx] = {"uuid": uuid, "seed": seed, "future": fut}

            if waiting_seeds and (time.monotonic() - last_wait_log) >= 300:
                g_str = ", ".join(f"G{g['index']}:{g['memory_used_mib']}M/{g['util_pct']}%" for g in gpu_list)
                streaks = {k: v for k, v in idle_streaks.items() if v > 0}
                active_map = {g: info["seed"] for g, info in claimed_gpus.items()}
                print(f"{now()} Waiting for idle GPU (waiting_seeds={waiting_seeds}, active={active_map}, streaks={streaks}) | {g_str}",
                      flush=True)
                last_wait_log = time.monotonic()

            time.sleep(idle_cfg["poll_seconds"])

    s = summarize(batch)
    print(f"{now()} Batch 009 finished: completed={s['completed_runs']}/{s['expected_runs']}, failed={s['failed_runs']}", flush=True)
    if s["failed_runs"] > 0:
        raise RuntimeError(f"Batch 009 finished with failures: {s['failed']}")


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
        elif action == "run":
            cmd.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, max_gpus=args.max_gpus, max_parallel_per_gpu=args.max_parallel_per_gpu,
                stagger_seconds=args.stagger_seconds)
    elif args.action == "run":
        run(batch, resume=args.resume)
    elif args.action == "summarize":
        s = summarize(batch)
        print(json.dumps({k: v for k, v in s.items() if k != "runs"}, indent=2))
    else:
        plan = read(batch / "group_config.json")
        for seed in plan["seeds"]:
            st = read(batch / f"seed{seed}/queue_status.json")
            gpu_label = f"GPU{st['gpu']}" if st.get("gpu") is not None else "GPU-"
            print(f"seed{seed} {gpu_label} | {st['status']} | {st.get('method') or '-'} | "
                  f"{len(st['completed'])}/{len(st['order'])} completed, {len(st.get('failed', []))} failed | "
                  f"{st['updated']}")


if __name__ == "__main__":
    main()
