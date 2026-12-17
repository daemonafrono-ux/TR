"""Warm-start 12 independent 50-epoch runs as the corresponding 012 tests finish."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from batch012_report import summarize
import run_batch010_v2_outputs as queue
import run_batch012_tep as base
from run_data_v2_comparison import ROOT, now, read, write
from trcore.data import digest


BATCH = ROOT / "save/012_TEP_Extend50_EqualRel_A_4seeds"
EPOCHS, LR = 50, 3e-5
# Keep the original entry point, T5, adapters, sampler, preprocessing and metrics.
UPDATES = {"trcore/config.py", "trcore/engine.py", "trcore/initialization.py", "batch012_report.py",
           "run_batch010_v2_outputs.py", "run_batch012_extend.py", "README.md"}


def command(old, batch, seed, name):
    folder = batch / f"seed{seed}"
    cmd = list(old)
    cmd[2] = str(batch / "runtime/train.py")
    for flag, value in {"--save-root": folder, "--split-manifest": folder / "validation_manifest.json",
                        "--learning-rate": LR, "--epochs": EPOCHS, "--warmup-ratio": 0}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return [*cmd, "--initialization", str(folder / f"{name}.init.json")]


def prepare(batch, source):
    if batch.exists():
        raise FileExistsError(batch)
    ref = base.verify(source)
    if ref["epochs"] != 100 or ref["early_stopping"] or ref["selection_mode"] != "equal_relative":
        raise ValueError("Expected original 012 protocol")
    original = {(str(r["seed"]), r["name"]): r["config"] for r in read(source / "protocol_checks.json")}
    ext = dict(source_batch=str(source), source_sha256=digest(source / "group_config.json"), source_epochs=100,
               sampler_epoch_offset=100, checkpoint="best_validation", optimizer="fresh_AdamW",
               epochs=EPOCHS, learning_rate=LR, warmup_ratio=0, schedule="linear_to_zero")
    plan = dict(ref, batch_name=batch.name, batch_dir=str(batch), created=now(), epochs=EPOCHS,
                extension=ext, seeds={}, runtime_sha256={}, predecessor_batch=str(source),
                predecessor_sha256=ext["source_sha256"], reference_batch=str(source),
                reference_sha256=ext["source_sha256"],
                allowed_config_differences=["epochs", "learning_rate", "warmup_ratio", "initialization",
                                            "save_root", "split_manifest"])
    with TemporaryDirectory(dir=batch.parent, prefix=".extend-") as tmp:
        stage = Path(tmp) / batch.name
        for rel in sorted(ref["runtime_sha256"].keys() | UPDATES):
            src = (ROOT if rel in UPDATES else source / "runtime") / rel
            dest = stage / "runtime" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            plan["runtime_sha256"][rel] = digest(dest)
        shutil.copy2(source / "tep_summary.json", stage / "tep_summary.json")
        checks = []
        for seed, lane in ref["seeds"].items():
            folder = batch / f"seed{seed}"
            work = stage / folder.name
            work.mkdir()
            shutil.copy2(source / folder.name / "validation_manifest.json", work / "validation_manifest.json")
            commands = {}
            for name in lane["order"]:
                cmd = command(lane["commands"][name], batch, seed, name)
                dry = [*cmd[:2], str(stage / "runtime/train.py"), *cmd[3:], "--dry-run"]
                out = subprocess.check_output(dry, text=True, cwd=ref["launch_cwd"],
                                              env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                                                   "PYTHONDONTWRITEBYTECODE": "1"})
                cfg = json.JSONDecoder().raw_decode(out)[0]
                expected = dict(original[seed, name], save_root=str(folder), epochs=EPOCHS,
                                split_manifest=str(folder / "validation_manifest.json"),
                                initialization=str(folder / f"{name}.init.json"), learning_rate=LR, warmup_ratio=0)
                if cfg != expected:
                    raise ValueError(f"Unexpected protocol change for {seed}/{name}")
                checks.append(dict(seed=int(seed), name=name, config=cfg))
                commands[name] = cmd
            plan["seeds"][seed] = dict(lane, commands=commands)
            write(work / "queue_status.json", dict(seed=int(seed), status="prepared", order=lane["order"],
                  gpu=lane["gpu"], gpu_uuid=lane["gpu_uuid"], active_jobs={}, completed=[], failed=[],
                  wait_reason="waiting_for_012_test", updated=now()))
        write(stage / "protocol_checks.json", checks)
        plan["protocol_checks_sha256"] = digest(stage / "protocol_checks.json")
        write(stage / "group_config.json", plan)
        write(stage / "group_config.sha256.json", {"sha256": digest(stage / "group_config.json")})
        stage.rename(batch)
    verify(batch)
    summarize(batch)
    print(f"Prepared {len(checks)} continuation runs at {batch}")


def verify(batch):
    plan = base.verify(batch)
    source = Path(plan["extension"]["source_batch"])
    ref = base.verify(source)
    if (source.samefile(batch) or digest(source / "group_config.json") != plan["extension"]["source_sha256"]
            or plan["epochs"] != EPOCHS or plan["extension"]["learning_rate"] != LR
            or ref["epochs"] != plan["extension"]["sampler_epoch_offset"] or ref["epochs"] != 100):
        raise ValueError("Unexpected source or extension schedule")
    for seed, lane in ref["seeds"].items():
        commands = {name: command(lane["commands"][name], batch, seed, name) for name in lane["order"]}
        if plan["seeds"][seed] != dict(lane, commands=commands):
            raise ValueError(f"Commands, device or data changed for seed {seed}")
    return plan


def finished_source(folder, prev, name):
    """Use the atomic post-test completion marker without waiting for the old scheduler poll."""
    done = next((j for j in prev["completed"] if j["method"] == name), None)
    if done:
        return Path(done["run_dir"])
    job = prev["active_jobs"].get(name)
    if job:
        for file in folder.glob(f"[0-9]*_{name}_seed{prev['seed']}_*/experiment_summary.json"):
            run = file.parent
            if (read(run / "device.json")["pid"] == job["pid"] and not (run / "failure.json").exists()
                    and read(run / "progress.json")["status"] == "completed"):
                return run
    return None


def initialization(plan, seed, name, run):
    ext = plan["extension"]
    source = Path(ext["source_batch"])
    lane = plan["seeds"][seed]
    ref = next(r["config"] for r in read(source / "protocol_checks.json")
               if r["seed"] == int(seed) and r["name"] == name)
    if (run.parent != source / f"seed{seed}" or read(run / "config.json") != ref
            or digest(run / "validation_manifest.json") != lane["split_sha256"]
            or read(run / "backbone_sha256.json") != plan["backbone_sha256"]
            or read(run / "dependencies.json") != plan["library_versions"]):
        raise ValueError(f"Source data/model/config mismatch in {run}")
    summary = read(run / "experiment_summary.json")
    best = summary["best_checkpoint"]
    index = read(run / "checkpoints/index.json")
    if (summary["status"] != "completed" or summary["epochs_completed"] != ext["source_epochs"]
            or summary["optimizer_steps"] != lane["steps_per_epoch"] * ext["source_epochs"]
            or summary["early_stopped"] or (run / "failure.json").exists()
            or best != index["best"] or best not in index["retained"]
            or best["file"] != f"checkpoint-{best['step']}.pt"
            or read(run / "test_metrics.json")["checkpoint"] != best):
        raise ValueError(f"Incomplete source test or inconsistent checkpoint in {run}")
    return dict(source_run=str(run), source_checkpoint=best, sha256=digest(run / "checkpoints" / best["file"]),
                sampler_epoch_offset=ext["sampler_epoch_offset"], optimizer=ext["optimizer"],
                learning_rate=LR, warmup_ratio=0, epochs=EPOCHS, schedule=ext["schedule"])


def dispatch(states, snapshot, streaks, plan, elapsed):
    source = Path(plan["extension"]["source_batch"])
    batch = Path(plan["batch_dir"])
    for seed, st in states.items():
        pending = queue.unfinished(st)
        if not pending:
            continue
        folder = source / f"seed{seed}"
        prev = read(folder / "queue_status.json")
        if any(st[k] != prev[k] for k in ("seed", "gpu", "gpu_uuid", "order")):
            raise ValueError(f"Source binding changed for seed {seed}")
        ready = {}
        for name in pending:
            if any(j["method"] == name for j in prev["failed"]):
                st["failed"].append(dict(method=name, ended=now(), error="Original 012 training failed"))
                queue.sync_state(batch, st)
                continue
            run = finished_source(folder, prev, name)
            if run:
                ready[name] = run
        jobs = st["active_jobs"]
        gpu = snapshot.get(st["gpu_uuid"])
        if not ready:
            reason = "waiting_for_012_test"
        elif len(jobs) >= st.get("parallel_limit", plan["concurrency_per_gpu"]):
            reason = "waiting_for_parallel_slot"
        elif not gpu or gpu["index"] != st["gpu"]:
            reason = "waiting_for_pinned_gpu"
        elif gpu["memory_free_mib"] < plan["idle_policy"]["min_launch_free_mib"]:
            reason = "waiting_for_free_memory"
        elif jobs and (elapsed.get(st["seed"], 0) < plan["launch_stagger_seconds"]
                       or not {j["pid"] for j in jobs.values()}.issubset(gpu["pids"])):
            reason = "waiting_for_startup"
        else:
            name, run = next(iter(ready.items()))
            try:
                init = initialization(plan, seed, name, run)
                write(batch / folder.name / f"{name}.init.json", init)
            except (OSError, ValueError, KeyError, StopIteration) as exc:
                print(f"{now()} seed{seed} {name} rejected source {run}: {exc}", flush=True)
                st["failed"].append(dict(method=name, ended=now(), error=str(exc)))
                queue.sync_state(batch, st)
                continue
            st.pop("wait_reason", None)
            print(f"{now()} seed{seed} {name} ready from {run} epoch={init['source_checkpoint']['epoch']}", flush=True)
            yield st, name
            continue
        if st.get("wait_reason") != reason:
            st["wait_reason"] = reason
            queue.sync_state(batch, st)


def wait_for_source(states, plan, seconds):
    """Poll cheap local completion markers each second, query GPUs only on events or heartbeat."""
    source = Path(plan["extension"]["source_batch"])
    markers = []
    for seed, st in states.items():
        pending = queue.unfinished(st)
        if pending and st.get("wait_reason") in {"waiting_for_free_memory", "waiting_for_startup"}:
            seconds = min(seconds, 4)
            continue
        if st.get("wait_reason") == "waiting_for_parallel_slot":
            continue
        for name in pending:
            for folder in (source / f"seed{seed}").glob(f"[0-9]*_{name}_seed{seed}_*"):
                markers.append(folder / "experiment_summary.json")
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        time.sleep(min(1, max(0, until - time.monotonic())))
        if any(f.is_file() and read(f.parent / "progress.json")["status"] == "completed" for f in markers):
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "status", "summarize"))
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, base.BATCH)
    elif args.action == "run":
        with (batch / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = queue.schedule(batch, verify(batch), args.resume, dispatch=dispatch,
                                    report=summarize, wait=wait_for_source)
            if not result["complete"]:
                raise SystemExit(2)
    elif args.action == "verify":
        print(f"Verified {verify(batch)['expected_runs']} continuation runs")
    elif args.action == "summarize":
        print(summarize(batch)["completed_runs"], "completed")
    else:
        for seed in read(batch / "group_config.json")["seeds"]:
            st = read(batch / f"seed{seed}/queue_status.json")
            print(f"GPU{st['gpu']} seed{seed} {st['status']} completed={len(st['completed'])} "
                  f"failed={len(st['failed'])} active={list(st['active_jobs'])} pending={queue.unfinished(st)}")


if __name__ == "__main__":
    main()
