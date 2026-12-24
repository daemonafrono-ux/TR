"""Append coded SP-TR4 to 015 without stopping its live five-method scheduler."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import batch015_report as report
from batch015_report import CODED, LEGACY_METHODS, METHODS, SP
import run_batch010_v2_outputs as queue
import run_batch015_full as base
from run_data_v2_comparison import ROOT, now, read, write
from trcore.data import digest


# Leave the original frozen runtime intact. In particular the model, engine,
# data, sampler and optimizer come from the exact same files as the SP runs.
UPDATES = {"trcore/adapters.py", "trcore/config.py", "run_batch015_coded.py",
           "run_batch015_full.py", "run_batch010_v2_outputs.py", "batch015_report.py",
           "scripts/verify_batch015.py", "scripts/smoke_015.py", "README.md"}


def command(batch, sp):
    cmd = list(sp)
    if cmd[cmd.index("--name") + 1] != SP or "--ffn-closure-code" in cmd:
        raise ValueError("A plain SP-TR4 command is required")
    cmd[2] = str(batch / "runtime_coded/train.py")
    cmd[cmd.index("--name") + 1] = CODED
    return [*cmd, "--ffn-closure-code", "stack_sign"]


def combined_plan(batch, original, extension):
    lanes = {}
    for seed, lane in original["seeds"].items():
        cmds = lane["commands"]
        lanes[seed] = dict(lane, order=list(METHODS), commands={**cmds, CODED: command(batch, cmds[SP])})
    return dict(original, methods=list(METHODS), seeds=lanes, expected_runs=len(lanes) * len(METHODS),
                original_sha256=digest(batch / "group_config.json"), coded=extension)


def prepare(batch):
    if (batch / "coded").exists() or (batch / "runtime_coded").exists():
        raise FileExistsError("015 coded queue already prepared")
    original = base.verify(batch)
    sp = {str(r["seed"]): r["config"] for r in read(batch / "protocol_checks.json") if r["name"] == SP}
    with TemporaryDirectory(dir=batch, prefix=".add-coded-") as tmp:
        stage = Path(tmp)
        runtime, extra = stage / "runtime_coded", stage / "coded"
        extra.mkdir()
        hashes = {}
        for rel in sorted(original["runtime_sha256"].keys() | UPDATES):
            source = (ROOT if rel in UPDATES else batch / "runtime") / rel
            if rel == "README.md":
                source = ROOT / "docs/BATCH015.md"
            target = runtime / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            hashes[rel] = digest(target)
        checks = []
        for seed, lane in original["seeds"].items():
            cmd = command(batch, lane["commands"][SP])
            dry = [*cmd[:2], str(runtime / "train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, text=True, cwd=original["launch_cwd"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
            cfg = json.JSONDecoder().raw_decode(out)[0]
            if cfg != dict(sp[seed], name=CODED, ffn_closure_code="stack_sign"):
                raise ValueError(f"Protocol drift from 015 SP-TR4 for seed{seed}")
            checks.append(dict(seed=int(seed), name=CODED, config=cfg))
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(seed=int(seed), gpu=lane["gpu"], gpu_uuid=lane["gpu_uuid"],
                  status="prepared", order=[CODED], active_jobs={}, completed=[], failed=[], updated=now()))
        write(extra / "protocol_checks.json", checks)
        plan = combined_plan(batch, original, dict(created=now(), runtime_sha256=hashes,
                             protocol_checks_sha256=digest(extra / "protocol_checks.json")))
        write(extra / "group_config.json", plan)
        write(extra / "group_config.sha256.json", {"sha256": digest(extra / "group_config.json")})
        runtime.rename(batch / "runtime_coded")
        extra.rename(batch / "coded")
    base.verify(batch)
    report.summarize(batch)
    print(f"015 prepared {len(checks)} coded SP-TR4 jobs, {plan['expected_runs']} runs in total")


def verify_extension(batch, original):
    extra = batch / "coded"
    plan = read(extra / "group_config.json")
    ext = plan["coded"]
    if (digest(extra / "group_config.json") != read(extra / "group_config.sha256.json")["sha256"]
            or digest(extra / "protocol_checks.json") != ext["protocol_checks_sha256"]
            or plan != combined_plan(batch, original, ext)
            or set(ext["runtime_sha256"]) != original["runtime_sha256"].keys() | UPDATES):
        raise ValueError("Unexpected coded 015 plan")
    for rel, sha in ext["runtime_sha256"].items():
        if (digest(batch / "runtime_coded" / rel) != sha
                or (rel not in UPDATES and sha != original["runtime_sha256"][rel])):
            raise ValueError(f"Unexpected coded runtime file: {rel}")
    for seed, lane in plan["seeds"].items():
        st = read(extra / f"seed{seed}/queue_status.json")
        if (st["seed"] != int(seed) or st["gpu"] != lane["gpu"] or st["gpu_uuid"] != lane["gpu_uuid"]
                or st["order"] != [CODED] or set(st["active_jobs"]) - {CODED}
                or any(j["method"] != CODED for j in st["completed"] + st["failed"])):
            raise ValueError(f"Coded queue mismatch for seed{seed}")
    return plan


def wait_reason(batch, plan, seed, st, old, gpu):
    """Reserve every unfinished original slot, even during OOM/restart transitions."""
    lane = plan["seeds"][seed]
    if (old["seed"] != int(seed) or old["order"] != list(LEGACY_METHODS)
            or old["gpu_uuid"] != lane["gpu_uuid"] or old["gpu"] != lane["gpu"]):
        return "waiting_for_015_identity"
    jobs = old["active_jobs"]
    done = {j["method"] for j in old["completed"]}
    # A terminal failure is not a successful exit. Reserve that method's
    # place for --resume, but allow another successful exit to free a slot.
    reserved = {**jobs, **{j["method"]: {"pid": -1} for j in old["failed"]}}
    if (not done or len(jobs) + len(old["failed"]) + len(old["completed"]) != len(LEGACY_METHODS)
            or done.union(reserved) != set(LEGACY_METHODS)):
        return "waiting_for_015_completion"
    limit = min(plan["concurrency_per_gpu"], old.get("parallel_limit", 5), st.get("parallel_limit", 5))
    if len(reserved) >= limit:
        return "waiting_for_015_slot"
    if not gpu or gpu["index"] != lane["gpu"]:
        return "waiting_for_assigned_gpu"
    pids = set(gpu["pids"])
    active = {j["pid"] for j in jobs.values()}
    if len(active) != len(jobs) or not active.issubset(pids):
        return "waiting_for_015_processes"
    if any(queue.live_job(batch, pid, batch / "runtime_coded/train.py") for pid in pids - active):
        return "waiting_for_untracked_coded_process"
    for job in old["completed"]:
        path = Path(job["run_dir"])
        if (job["pid"] in pids or queue.live_job(batch, job["pid"]) or path.parent != batch / f"seed{seed}"
                or read(path / "device.json")["pid"] != job["pid"]):
            return "waiting_for_015_exit"
        report._row(path, seed, job["method"], lane["gpu"], job, plan)
    policy = plan["idle_policy"]
    guard = base.fifth_slot_wait(gpu, reserved, policy["fifth_slot_guard"])
    if guard:
        return guard
    if gpu["memory_free_mib"] < policy["min_launch_free_mib"]:
        return "waiting_for_free_memory"
    for name, job in jobs.items():
        age = (datetime.now().astimezone() - datetime.fromisoformat(job["started"])).total_seconds()
        if age < plan["launch_stagger_seconds"] or not base.profiled(batch, seed, name, job):
            return "waiting_for_startup"
    return None


def dispatchable(states, snapshot, streaks, plan, elapsed):
    batch = Path(plan["batch_dir"])
    for seed, st in states.items():
        if not queue.unfinished(st):
            continue
        gpu = snapshot.get(st["gpu_uuid"])
        try:
            old = read(batch / f"seed{seed}/queue_status.json")
            reason = wait_reason(batch, plan, seed, st, old, gpu)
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
            queue.sync_state(batch / "coded", st)
        if not reason:
            st["slot_verified"] = dict(at=now(), free_mib=gpu["memory_free_mib"],
                active=list(old["active_jobs"]), completed=[j["method"] for j in old["completed"]])
            streaks.pop(seed, None)
            yield st, CODED


def run(batch, resume):
    extra = batch / "coded"
    with (extra / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(__file__).samefile(batch / "runtime_coded/run_batch015_coded.py"):
            raise ValueError("Run the frozen 015 coded launcher")
        plan = base.verify(batch)
        # Only this queue owns CODED. All six jobs write to the same seed folder.
        lanes = {seed: dict(lane, order=[CODED]) for seed, lane in plan["seeds"].items()}
        subplan = dict(plan, seeds=lanes, result_root=str(batch), trainer=str(batch / "runtime_coded/train.py"))
        last = None

        def dispatch(states, snapshot, streaks, plan, elapsed):
            nonlocal last
            # Refresh the combined report on original completions as well.
            old = (read(batch / f"seed{s}/queue_status.json") for s in states)
            counts = tuple((len(s["completed"]), len(s["failed"])) for s in old)
            if counts != last:
                report.summarize(batch)
                last = counts
            yield from dispatchable(states, snapshot, streaks, plan, elapsed)

        return queue.schedule(extra, subplan, resume=resume, dispatch=dispatch,
                              report=lambda _: report.summarize(batch))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch)
    elif not run(batch, args.resume)["complete"]:
        raise SystemExit(1)
