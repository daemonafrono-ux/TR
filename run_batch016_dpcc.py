"""Append DPCC-SP-TR4 to a live 016 without taking ownership of its original jobs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import run_batch010_v2_outputs as queue
import run_batch016 as main
from batch015_report import SP
from batch016_report import DPCC, DPCC_METHODS, METHODS, summarize
from run_data_v2_comparison import ROOT, now, read, write
from trcore.data import digest


# Keep the original data, model, adapter, optimizer schedule and seed manifests.
UPDATES = {"README.md", "batch015_report.py", "batch016_report.py", "run_batch016.py",
           "run_batch016_dpcc.py", "scripts/smoke_dpcc.py", "trcore/config.py",
           "trcore/engine.py", "trcore/dpcc.py", "trcore/dpcc_reference.py"}


def command(batch, sp):
    cmd = list(sp)
    if cmd[cmd.index("--name") + 1] != SP or "--dpcc" in cmd:
        raise ValueError("Expected original 016 SP-TR4")
    cmd[2] = str(batch / "runtime_dpcc/train.py")
    cmd[cmd.index("--name") + 1] = DPCC
    return [*cmd, "--dpcc"]


def combined_plan(batch, original, extension):
    lanes = {}
    for seed, lane in original["seeds"].items():
        cmds = lane["commands"]
        lanes[seed] = dict(lane, order=list(DPCC_METHODS),
                           commands={**cmds, DPCC: command(batch, cmds[SP])})
    return dict(original, methods=list(DPCC_METHODS), seeds=lanes,
                expected_runs=len(lanes) * len(DPCC_METHODS),
                original_sha256=digest(batch / "group_config.json"), dpcc=extension,
                idle_policy=dict(original["idle_policy"], handoff=(
                    "Prioritize the original queues. Limit 015 + 016 to five jobs per GPU, "
                    "then allow six 016 jobs per GPU after all 20 runs of 015 finish successfully.")),
                concurrency_after_015=len(DPCC_METHODS))


def checks(batch):
    return [dict(seed=row["seed"], name=DPCC, config=dict(row["config"], name=DPCC, dpcc=True))
            for row in read(batch / "protocol_checks.json") if row["name"] == SP]


def prepare(batch):
    if (batch / "dpcc").exists() or (batch / "runtime_dpcc").exists():
        raise FileExistsError("016 DPCC already prepared")
    original = main.verify(batch)
    with TemporaryDirectory(dir=batch, prefix=".dpcc-") as tmp:
        runtime, extra = Path(tmp) / "runtime_dpcc", Path(tmp) / "dpcc"
        extra.mkdir()
        hashes = {}
        for rel in sorted(original["runtime_sha256"].keys() | UPDATES):
            src = (ROOT if rel in UPDATES else batch / "runtime") / rel
            target = runtime / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "docs/BATCH016.md" if rel == "README.md" else src, target)
            hashes[rel] = digest(target)

        def dry_run(row):
            seed = str(row["seed"])
            lane = original["seeds"][seed]
            cmd = command(batch, lane["commands"][SP])
            dry = [*cmd[:2], str(runtime / "train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, cwd=original["launch_cwd"], text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
            if json.JSONDecoder().raw_decode(out)[0] != row["config"]:
                raise ValueError(f"DPCC protocol drift for seed{seed}")
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(seed=int(seed), gpu=lane["gpu"],
                gpu_uuid=lane["gpu_uuid"], order=[DPCC], status="prepared", updated=now(),
                active_jobs={}, completed=[], failed=[]))
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(dry_run, checks(batch)))
        write(extra / "protocol_checks.json", rows)
        plan = combined_plan(batch, original, dict(created=now(), runtime_sha256=hashes,
                             protocol_checks_sha256=digest(extra / "protocol_checks.json")))
        write(extra / "group_config.json", plan)
        write(extra / "group_config.sha256.json", {"sha256": digest(extra / "group_config.json")})
        runtime.rename(batch / "runtime_dpcc")
        extra.rename(batch / "dpcc")
    verify(batch)
    summarize(batch)
    print(f"Prepared {len(rows)} DPCC jobs. Combined 016: {plan['expected_runs']} runs.")


def verify(batch):
    original = main.verify(batch)
    extra = batch / "dpcc"
    plan = read(extra / "group_config.json")
    ext = plan["dpcc"]
    if (digest(extra / "group_config.json") != read(extra / "group_config.sha256.json")["sha256"]
            or digest(extra / "protocol_checks.json") != ext["protocol_checks_sha256"]
            or read(extra / "protocol_checks.json") != checks(batch)
            or plan != combined_plan(batch, original, ext)
            or set(ext["runtime_sha256"]) != original["runtime_sha256"].keys() | UPDATES):
        raise ValueError("Unexpected 016 DPCC plan or configuration")
    for rel, sha in ext["runtime_sha256"].items():
        if (digest(batch / "runtime_dpcc" / rel) != sha
                or (rel not in UPDATES and sha != original["runtime_sha256"][rel])):
            raise ValueError(f"Unexpected DPCC runtime file: {rel}")
    for seed, lane in plan["seeds"].items():
        main.check_queue(read(extra / f"seed{seed}/queue_status.json"), seed, lane, [DPCC])
    return plan


def all_015_done(plan):
    """Require a successful global 015 report and all four closed queues for the sixth slot."""
    ref = Path(plan["reference_batch"])
    report = read(ref / "summary.json")
    if not report["complete"] or report["failed_runs"] or report["completed_runs"] != 20:
        return False
    for seed, lane in plan["seeds"].items():
        state = main.previous_queue(ref, seed, lane)
        if (state["status"] != "completed" or state["active_jobs"] or state["failed"]
                or queue.unfinished(state)):
            return False
    return True


def wait_reason(plan, seed, st, parent, old, gpu, cap):
    batch = Path(plan["batch_dir"])
    # The two existing schedulers have priority. They cannot see our new lane,
    # so never claim space they could use for a queued job or restart.
    main.check_queue(parent, seed, plan["seeds"][seed], METHODS)
    if queue.unfinished(parent):
        return "waiting_for_016_dispatch"
    if queue.unfinished(old):
        return "waiting_for_015_dispatch"
    reserved = len(parent["failed"]) + len(old["failed"])
    limit = min(cap, st.get("parallel_limit", cap), parent.get("parallel_limit", cap))
    if len(parent["active_jobs"]) + len(old["active_jobs"]) + reserved >= limit:
        return "waiting_for_slot"
    # Reuse 016's UUID, process, profile, memory, spacing and 015 exit checks.
    reason = main.wait_reason(dict(plan, concurrency_per_gpu=limit), seed, parent, old, gpu, {})
    if reason:
        return reason
    pids = set(gpu["pids"])
    if any(queue.live_job(batch, pid, batch / "runtime_dpcc/train.py") for pid in pids):
        return "waiting_for_untracked_dpcc"
    for job in parent["completed"]:
        main.verified_exit(batch, seed, job, plan, pids)
    return None


def dispatchable(states, snapshot, streaks, plan, elapsed):
    batch, ref = Path(plan["batch_dir"]), Path(plan["reference_batch"])
    extra = batch / "dpcc"
    if not any(queue.unfinished(st) for st in states.values()):
        return
    cap = plan["concurrency_per_gpu"]
    try:
        if all_015_done(plan):
            cap = plan["concurrency_after_015"]
    except (OSError, ValueError, KeyError, TypeError):
        # Never promote on a transient read or an invalid global report.
        pass
    for seed, st in states.items():
        if not queue.unfinished(st):
            continue
        gpu = snapshot.get(st["gpu_uuid"])
        try:
            old = main.previous_queue(ref, seed, plan["seeds"][seed])
            parent = read(batch / f"seed{seed}/queue_status.json")
            reason = wait_reason(plan, seed, st, parent, old, gpu, cap)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reason = f"waiting_for_verification: {exc}"
        if reason:
            streaks.pop(seed, None)
        else:
            streaks[seed] = streaks.get(seed, 0) + 1
            if streaks[seed] < plan["idle_policy"]["stable_samples"]:
                reason = "checking_free_memory"
        if reason != st.get("wait_reason") or cap != st.get("combined_limit"):
            st["combined_limit"] = cap
            if reason:
                st["wait_reason"] = reason
            else:
                st.pop("wait_reason", None)
            print(f"{now()} GPU{st['gpu']} seed{seed} cap={cap} {reason or 'slot verified'}", flush=True)
            queue.sync_state(extra, st)
        if not reason:
            st["slot_verified"] = dict(at=now(), free_mib=gpu["memory_free_mib"], limit=cap,
                active_015=list(old["active_jobs"]), active_016=list(parent["active_jobs"]))
            streaks.pop(seed, None)
            yield st, DPCC


def run(batch, resume):
    extra = batch / "dpcc"
    with (extra / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(__file__).samefile(batch / "runtime_dpcc/run_batch016_dpcc.py"):
            raise ValueError("Run the frozen DPCC launcher")
        plan = verify(batch)
        lanes = {seed: dict(lane, order=[DPCC]) for seed, lane in plan["seeds"].items()}
        subplan = dict(plan, seeds=lanes, result_root=str(batch), trainer=str(batch / "runtime_dpcc/train.py"))
        last = None

        def dispatch(states, snapshot, streaks, plan, elapsed):
            nonlocal last
            # Refresh the combined report when a job owned by the original scheduler exits.
            parents = (read(batch / f"seed{s}/queue_status.json") for s in states)
            counts = tuple((len(p["completed"]), len(p["failed"])) for p in parents)
            if counts != last:
                summarize(batch)
                last = counts
            yield from dispatchable(states, snapshot, streaks, plan, elapsed)

        def own_report(_):
            combined = summarize(batch)
            # queue.schedule tracks the four DPCC jobs, not the other twenty.
            owned = [r for r in combined["runs"] if r["method"] == DPCC]
            return dict(complete=len(owned) == len(lanes), completed_runs=len(owned), expected_runs=len(lanes))

        result = queue.schedule(extra, subplan, resume=resume, dispatch=dispatch, report=own_report)
        # The original scheduler may outlive the supplemental queue.
        while result["complete"] and not read(batch / "summary.json")["finished"]:
            time.sleep(plan["idle_policy"]["poll_seconds"])
            summarize(batch)
        summarize(batch)
        return result


def main_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "status", "summarize"))
    parser.add_argument("--batch", type=Path, default=main.BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "verify":
        print("Verified", verify(batch)["expected_runs"], "016 jobs")
    elif args.action == "run":
        if not run(batch, args.resume)["complete"]:
            raise SystemExit(1)
    elif args.action == "summarize":
        print("Completed", summarize(batch)["completed_runs"])
    else:
        main.status(batch)


if __name__ == "__main__":
    main_cli()
