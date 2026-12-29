"""Pair five methods with 015 and refill the first free GPU slot per fixed seed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import batch015_report
from batch016_report import METHODS, PROTOCOL, summarize
import run_batch010_v2_outputs as queue
import run_batch015_full as base
from run_data_v2_comparison import ROOT, now, read, write
from trcore.data import digest


BATCH = ROOT / "save/016_CWRUv4_FullCMAPSS_TEPv4_BF16_P24_NoES100_EqualRel_A_4seeds"
# The original scheduler owns only the five-method report.
base_report = partial(summarize, include_dpcc=False)
UPDATES = {"trcore/adapters.py", "trcore/config.py", "trcore/data.py", "trcore/model.py",
           "trcore/engine.py", "batch015_report.py", "batch016_report.py", "run_batch016.py",
           "run_batch015_full.py", "run_batch010_v2_outputs.py", "scripts/smoke_016.py", "README.md"}


def command(old, batch, seed):
    cmd = list(old)
    if ("--train-precision" in cmd or cmd.count("--prompt-length") != 1
            or cmd[cmd.index("--prompt-length") + 1] != "128"):
        raise ValueError("Expected the original FP32 / 128-token 015 command")
    cmd[2] = str(batch / "runtime/train.py")
    folder = batch / f"seed{seed}"
    for flag, value in {"--prompt-length": PROTOCOL["prompt_length"], "--save-root": folder,
                        "--split-manifest": folder / "validation_manifest.json"}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return [*cmd, "--train-precision", PROTOCOL["train_precision"]]


def make_plan(batch, original, created, hashes, checks_hash):
    ref = Path(original["batch_dir"])
    if (ref.name != base.BATCH.name or original["methods"] != list(METHODS)
            or original["expected_runs"] != 20 or set(original["seeds"]) != set(base.GPUS)):
        raise ValueError("Expected the five-method 015 plan with 20 runs")
    plan = {k: v for k, v in original.items() if k not in ("full_batch", "full_sha256", "seeds")}
    policy = dict(original["idle_policy"], rolling_gpus=sorted(base.GPUS.values()),
                  handoff="Start 016 at the first verified 015 exit, up to five 015 + 016 jobs per GPU.")
    plan.update(**PROTOCOL, batch_dir=str(batch), batch_name=batch.name, created=created,
                reference_batch=str(ref), reference_sha256=digest(ref / "group_config.json"),
                idle_policy=policy, runtime_sha256=hashes, protocol_checks_sha256=checks_hash, seeds={})
    for seed, lane in original["seeds"].items():
        if lane["order"] != list(METHODS) or set(lane["commands"]) != set(METHODS):
            raise ValueError(f"Unexpected 015 methods for seed{seed}")
        commands = {name: command(lane["commands"][name], batch, seed) for name in METHODS}
        plan["seeds"][seed] = dict(lane, commands=commands)
        del plan["seeds"][seed]["parents"]
    return plan


def expected_checks(plan):
    ref, batch = Path(plan["reference_batch"]), Path(plan["batch_dir"])
    rows = read(ref / "protocol_checks.json")
    configs = {(str(row["seed"]), row["name"]): row["config"] for row in rows}
    checks = []
    for seed in plan["seeds"]:
        folder = batch / f"seed{seed}"
        for name in METHODS:
            old = configs[seed, name]
            if old["prompt_length"] != 128 or old.get("train_precision", "fp32") != "fp32":
                raise ValueError(f"Unexpected 015 precision or prompt for seed{seed}/{name}")
            cfg = dict(old, train_precision=plan["train_precision"], prompt_length=plan["prompt_length"],
                       save_root=str(folder), split_manifest=str(folder / "validation_manifest.json"))
            checks.append(dict(seed=int(seed), name=name, config=cfg))
    return checks


def freeze(stage, original):
    hashes = {}
    source = Path(original["batch_dir"]) / "runtime"
    for rel in sorted(original["runtime_sha256"].keys() | UPDATES):
        path = (ROOT if rel in UPDATES else source) / rel
        target = stage / "runtime" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "docs/BATCH016.md" if rel == "README.md" else path, target)
        hashes[rel] = digest(target)
    return hashes


def prepare(batch):
    if batch.exists():
        raise FileExistsError(batch)
    ref = base.BATCH
    original = base.verify(ref)
    with TemporaryDirectory(dir=batch.parent, prefix=".batch016-") as tmp:
        stage = Path(tmp) / batch.name
        plan = make_plan(batch, original, now(), freeze(stage, original), None)
        for task in plan["tasks"]:
            shutil.copy2(ref / f"{task}_summary.json", stage)
        for seed, lane in plan["seeds"].items():
            folder = stage / f"seed{seed}"
            folder.mkdir()
            shutil.copy2(ref / folder.name / "validation_manifest.json", folder)
            if digest(folder / "validation_manifest.json") != lane["split_sha256"]:
                raise ValueError(f"015 split changed for seed{seed}")
            write(folder / "queue_status.json", dict(seed=int(seed), gpu=lane["gpu"], gpu_uuid=lane["gpu_uuid"],
                  status="prepared", order=lane["order"], active_jobs={}, completed=[], failed=[], updated=now()))

        def dry_run(row):
            seed, name = str(row["seed"]), row["name"]
            cmd = plan["seeds"][seed]["commands"][name]
            dry = [*cmd[:2], str(stage / "runtime/train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, text=True, cwd=plan["launch_cwd"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
            cfg = json.JSONDecoder().raw_decode(out)[0]
            if cfg != row["config"]:
                keys = [k for k in cfg.keys() | row["config"].keys() if cfg.get(k) != row["config"].get(k)]
                raise ValueError(f"Protocol drift from 015 for seed{seed}/{name}: {keys}")
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            checks = list(pool.map(dry_run, expected_checks(plan)))
        write(stage / "protocol_checks.json", checks)
        plan["protocol_checks_sha256"] = digest(stage / "protocol_checks.json")
        write(stage / "group_config.json", plan)
        write(stage / "group_config.sha256.json", {"sha256": digest(stage / "group_config.json")})
        stage.rename(batch)
    base_report(batch)
    print(f"Prepared {len(checks)} jobs in {batch}")


def verify(batch):
    plan = read(batch / "group_config.json")
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("016 plan changed")
    original = base.verify(Path(plan["reference_batch"]))
    hashes = plan["runtime_sha256"]
    if (set(hashes) != original["runtime_sha256"].keys() | UPDATES
            or plan != make_plan(batch, original, plan["created"], hashes, digest(batch / "protocol_checks.json"))
            or read(batch / "protocol_checks.json") != expected_checks(plan)):
        raise ValueError("016 protocol differs from the approved changes to 015")
    for rel, sha in hashes.items():
        if (digest(batch / "runtime" / rel) != sha
                or (rel not in UPDATES and sha != original["runtime_sha256"][rel])):
            raise ValueError(f"Frozen runtime changed: {rel}")
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        if digest(folder / "validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"016 split changed for seed{seed}")
        check_queue(read(folder / "queue_status.json"), seed, lane, METHODS)
    return plan


def check_queue(st, seed, lane, order):
    names = [*st["active_jobs"], *(j["method"] for j in st["completed"] + st["failed"])]
    if (st["seed"] != int(seed) or st["gpu"] != lane["gpu"] or st["gpu_uuid"] != lane["gpu_uuid"]
            or st["order"] != list(order) or len(names) != len(set(names)) or set(names) - set(order)):
        raise ValueError(f"Unexpected seed{seed} queue identity or methods")


def verified_exit(ref, seed, job, plan, pids):
    path = Path(job["run_dir"])
    if (job["pid"] in pids or queue.live_job(ref, job["pid"])
            or path.parent != ref / f"seed{seed}" or read(path / "device.json")["pid"] != job["pid"]):
        raise ValueError(f"Unverified exit for seed{seed} {job['method']}")
    batch015_report._row(path, seed, job["method"], plan["seeds"][seed]["gpu"], job, plan)


def previous_queue(ref, seed, lane):
    original = read(ref / f"seed{seed}/queue_status.json")
    check_queue(original, seed, lane, METHODS)
    return original


def wait_reason(plan, seed, st, old, gpu, elapsed):
    ref, batch = Path(plan["reference_batch"]), Path(plan["batch_dir"])
    policy = plan["idle_policy"]
    if not gpu or gpu["index"] != st["gpu"] or gpu.get("uuid", st["gpu_uuid"]) != st["gpu_uuid"]:
        return "waiting_for_assigned_gpu"
    # The independent 015 scheduler still has priority for automatic retries.
    if queue.unfinished(old):
        return "waiting_for_015_dispatch"
    jobs = {(ref, name): job for name, job in old["active_jobs"].items()}
    jobs.update({(batch, name): job for name, job in st["active_jobs"].items()})
    cap = plan["concurrency_per_gpu"]
    limit = min(cap, st.get("parallel_limit", cap),
                old.get("parallel_limit", cap) if old["active_jobs"] else cap)
    if len(jobs) >= limit:
        return "waiting_for_slot"
    pids = set(gpu["pids"])
    active = {job["pid"] for job in jobs.values()}
    if len(active) != len(jobs) or not active.issubset(pids):
        return "waiting_for_gpu_processes"
    for pid in pids - active:
        if (queue.live_job(ref, pid) or queue.live_job(ref, pid, ref / "runtime_coded/train.py")
                or queue.live_job(batch, pid)):
            return "waiting_for_untracked_process"
    guard = base.fifth_slot_wait(gpu, jobs, policy["fifth_slot_guard"])
    if guard:
        return guard
    if gpu["memory_free_mib"] < policy["min_launch_free_mib"]:
        return "waiting_for_free_memory"
    stagger = plan["launch_stagger_seconds"]
    if elapsed.get(st["seed"], stagger) < stagger:
        return "waiting_for_startup"
    for (root, name), job in jobs.items():
        age = (datetime.now().astimezone() - datetime.fromisoformat(job["started"])).total_seconds()
        if age < stagger or not base.profiled(root, seed, name, job):
            return "waiting_for_startup"
    for job in old["completed"]:
        verified_exit(ref, seed, job, plan, pids)
    return None


def dispatchable(states, snapshot, streaks, plan, elapsed):
    ref, batch = Path(plan["reference_batch"]), Path(plan["batch_dir"])
    for seed, st in states.items():
        pending = queue.unfinished(st)
        if not pending:
            continue
        gpu = snapshot.get(st["gpu_uuid"])
        try:
            old = previous_queue(ref, seed, plan["seeds"][seed])
            reason = wait_reason(plan, seed, st, old, gpu, elapsed)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            reason = f"waiting_for_015_verification: {exc}"
        if reason:
            streaks.pop(seed, None)
        else:
            streaks[seed] = streaks.get(seed, 0) + 1
            if streaks[seed] < plan["idle_policy"]["stable_samples"]:
                reason = "checking_free_memory"
        if reason != st.get("wait_reason"):
            print(f"{now()} GPU{st['gpu']} seed{seed} {reason or 'slot verified'}", flush=True)
            if reason:
                st["wait_reason"] = reason
            else:
                st.pop("wait_reason", None)
            queue.sync_state(batch, st)
        if not reason:
            st["slot_verified"] = dict(at=now(), free_mib=gpu["memory_free_mib"],
                active_015=list(old["active_jobs"]), active_016=list(st["active_jobs"]))
            streaks.pop(seed, None)
            yield st, pending[0]


def run(batch, resume):
    with (batch / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(__file__).samefile(batch / "runtime/run_batch016.py"):
            raise ValueError("Run the frozen 016 launcher")
        return queue.schedule(batch, verify(batch), resume=resume, dispatch=dispatchable, report=base_report)


def status(batch):
    plan = read(batch / "group_config.json")
    for seed, lane in plan["seeds"].items():
        old = previous_queue(Path(plan["reference_batch"]), seed, lane)
        st = read(batch / f"seed{seed}/queue_status.json")
        print(f"GPU{st['gpu']} seed{seed} 015 active={len(old['active_jobs'])} "
              f"pending={len(queue.unfinished(old))} | 016 active={list(st['active_jobs'])} "
              f"pending={len(queue.unfinished(st))} done={len(st['completed'])} failed={len(st['failed'])} "
              f"{st.get('wait_reason', st['status'])}")
        extra = batch / f"dpcc/seed{seed}/queue_status.json"
        if extra.is_file():
            dp = read(extra)
            print(f"  DPCC-SP-TR4 {dp['status']} pid={dp.get('training_pid')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "status", "summarize"))
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "verify":
        print("Verified", verify(batch)["batch_name"])
    elif args.action == "run":
        if not run(batch, args.resume)["complete"]:
            raise SystemExit(1)
    elif args.action == "summarize":
        print("Completed", summarize(batch)["completed_runs"])
    else:
        status(batch)


if __name__ == "__main__":
    main()
