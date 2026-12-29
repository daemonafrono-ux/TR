"""Add rank-one shared-private TR to 016 without changing any existing queues."""
import argparse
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
import run_batch016_coded as coded
from batch015_report import CODED, R1, SP
from batch016_report import CODED_METHODS, DPCC, METHODS
from run_data_v2_comparison import ROOT, now, read, write
from trcore.data import digest

EXTRA, RUNTIME = "sp_tr1", "runtime_sp_tr1"
PRIOR = (("", METHODS), ("dpcc", [DPCC]), ("stack_sign", [CODED]))
UPDATES = {"README.md", "run_batch016_sp_tr1.py", "batch015_report.py", "batch016_report.py"}


def command(batch, sp):
    cmd = list(sp)
    if (cmd[cmd.index("--name") + 1] != SP or "--dpcc" in cmd or "--ffn-closure-code" in cmd
            or cmd.count("--tr-rank") != 1 or cmd[cmd.index("--tr-rank") + 1] != "4"):
        raise ValueError("Expected the plain 016 SP-TR4 command")
    cmd[2] = str(batch / RUNTIME / "train.py")
    cmd[cmd.index("--name") + 1] = R1
    cmd[cmd.index("--tr-rank") + 1] = "1"
    return cmd


def checks(batch):
    return [dict(seed=r["seed"], name=R1, config=dict(r["config"], name=R1, tr_rank=1))
            for r in read(batch / "protocol_checks.json") if r["name"] == SP]


def make_plan(batch, original, ext):
    if original["methods"] != list(CODED_METHODS) or original["concurrency_after_015"] != 6:
        raise ValueError("Expected seven original 016 methods")
    order = [*CODED_METHODS, R1]
    lanes = {}
    for seed, lane in original["seeds"].items():
        cmds = lane["commands"]
        lanes[seed] = dict(lane, order=order, commands={**cmds, R1: command(batch, cmds[SP])})
    return dict(original, methods=order, expected_runs=len(order)*len(lanes), seeds=lanes,
                concurrency_per_gpu=original["concurrency_after_015"], sp_tr1=ext,
                stack_sign_plan_sha256=digest(batch / "stack_sign/group_config.json"),
                idle_policy=dict(original["idle_policy"], handoff="Append SP-TR1 on each fixed 016 GPU."))


def prepare(batch):
    if (batch / EXTRA).exists() or (batch / RUNTIME).exists():
        raise FileExistsError("016 SP-TR1 queue already prepared")
    original = coded.verify(batch)
    if not coded.dpcc.all_015_done(original):
        raise ValueError("Six concurrent jobs require completed 015")
    rows = checks(batch)
    with TemporaryDirectory(dir=batch, prefix=".sp-tr1-") as tmp:
        runtime, extra = Path(tmp) / RUNTIME, Path(tmp) / EXTRA
        extra.mkdir()
        hashes = {}
        # Reuse the UUID-scoped 016 trainer byte for byte, without enabling stack signs.
        for rel in sorted(original["coded"]["runtime_sha256"].keys() | UPDATES):
            src = (ROOT if rel in UPDATES else batch / coded.RUNTIME) / rel
            dst = runtime / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "docs/BATCH016.md" if rel == "README.md" else src, dst)
            hashes[rel] = digest(dst)
        for row in rows:
            seed = str(row["seed"])
            lane = original["seeds"][seed]
            cmd = command(batch, lane["commands"][SP])
            dry = [*cmd[:2], str(runtime / "train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, text=True, cwd=original["launch_cwd"],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
            if json.JSONDecoder().raw_decode(out)[0] != row["config"]:
                raise ValueError(f"SP-TR1 configuration drift for seed{seed}")
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(seed=int(seed), gpu=lane["gpu"],
                  gpu_uuid=lane["gpu_uuid"], order=[R1], status="prepared", updated=now(),
                  active_jobs={}, failed=[], completed=[]))
        write(extra / "protocol_checks.json", rows)
        plan = make_plan(batch, original, dict(created=now(), runtime_sha256=hashes,
                         protocol_checks_sha256=digest(extra / "protocol_checks.json")))
        write(extra / "group_config.json", plan)
        write(extra / "group_config.sha256.json", {"sha256": digest(extra / "group_config.json")})
        runtime.rename(batch / RUNTIME)
        extra.rename(batch / EXTRA)
    verify(batch)
    from batch016_report import summarize_r1
    print("Prepared", summarize_r1(batch)["expected_runs"], "016 runs including SP-TR1")


def verify(batch):
    original = coded.verify(batch)
    extra = batch / EXTRA
    plan = read(extra / "group_config.json")
    ext = plan[EXTRA]
    orig_hashes = original["coded"]["runtime_sha256"]
    if (digest(extra / "group_config.json") != read(extra / "group_config.sha256.json")["sha256"]
            or digest(extra / "protocol_checks.json") != ext["protocol_checks_sha256"]
            or read(extra / "protocol_checks.json") != checks(batch)
            or plan != make_plan(batch, original, ext)
            or set(ext["runtime_sha256"]) != orig_hashes.keys() | UPDATES):
        raise ValueError("Unexpected 016 SP-TR1 plan or configuration")
    for rel, sha in ext["runtime_sha256"].items():
        if digest(batch / RUNTIME / rel) != sha or (rel not in UPDATES and sha != orig_hashes[rel]):
            raise ValueError(f"Unexpected SP-TR1 runtime file: {rel}")
    for seed, lane in plan["seeds"].items():
        main.check_queue(read(extra / f"seed{seed}/queue_status.json"), seed, lane, [R1])
    return plan


def wait_reason(plan, seed, st, parent, dp, sign, old, gpu):
    priors = (parent, dp, sign)
    for state, (_, order) in zip(priors, PRIOR):
        main.check_queue(state, seed, plan["seeds"][seed], order)
        if queue.unfinished(state):
            return "waiting_for_016_dispatch"
    active = {name: job for state in priors for name, job in state["active_jobs"].items()}
    cap = plan["concurrency_per_gpu"]
    limit = min(cap, *(s.get("parallel_limit", cap) for s in (*priors, st)))
    reserved = sum(len(s["failed"]) for s in priors)
    if len(active) + reserved + len(old["active_jobs"]) >= limit:
        return "waiting_for_slot"
    merged = dict(parent, active_jobs=active, parallel_limit=limit)
    reason = main.wait_reason(plan, seed, merged, old, gpu, {})
    if reason:
        return reason
    batch = Path(plan["batch_dir"])
    known = {job["pid"] for job in active.values()}
    for pid in set(gpu["pids"]) - known:
        if any(queue.live_job(batch, pid, batch / runtime / "train.py")
               for runtime in (RUNTIME, coded.RUNTIME, "runtime_dpcc")):
            return "waiting_for_untracked_process"
    for job in parent["completed"]:
        main.verified_exit(batch, seed, job, plan, set(gpu["pids"]))
    return None


def run(batch, resume):
    from batch016_report import summarize_r1
    extra = batch / EXTRA
    with (extra / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(__file__).samefile(batch / RUNTIME / "run_batch016_sp_tr1.py"):
            raise ValueError("Use the frozen launcher")
        plan = verify(batch)
        lanes = {s: dict(lane, order=[R1]) for s, lane in plan["seeds"].items()}
        subplan = dict(plan, seeds=lanes, result_root=str(batch), trainer=str(batch / RUNTIME / "train.py"))
        last = None

        def dispatch(states, snapshot, streaks, plan, elapsed):
            nonlocal last
            prior = {s: [read(batch / root / f"seed{s}/queue_status.json") for root, _ in PRIOR]
                     for s in states}
            counts = [(len(p["completed"]), len(p["failed"])) for items in prior.values() for p in items]
            if counts != last:
                summarize_r1(batch)
                last = counts
            for seed, st in states.items():
                if not queue.unfinished(st):
                    continue
                gpu = snapshot.get(st["gpu_uuid"])
                try:
                    old = main.previous_queue(Path(plan["reference_batch"]), seed, lanes[seed])
                    reason = wait_reason(plan, seed, st, *prior[seed], old, gpu)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    reason = f"waiting_for_verification: {exc}"
                if reason:
                    streaks.pop(seed, None)
                else:
                    streaks[seed] = streaks.get(seed, 0) + 1
                    if streaks[seed] < plan["idle_policy"]["stable_samples"]:
                        reason = "checking_free_memory"
                if reason:
                    if st.get("wait_reason") != reason:
                        st["wait_reason"] = reason
                        queue.sync_state(extra, st)
                        print(now(), seed, reason, flush=True)
                    continue
                st.pop("wait_reason", None)
                streaks.pop(seed, None)
                st["slot_verified"] = dict(at=now(), free_mib=gpu["memory_free_mib"],
                    active_016=[m for q in prior[seed] for m in q["active_jobs"]])
                yield st, R1

        def report(_):
            rows = summarize_r1(batch)["runs"]
            done = sum(row["method"] == R1 for row in rows)
            return dict(complete=done == len(lanes), completed_runs=done, expected_runs=len(lanes))

        result = queue.schedule(extra, subplan, resume=resume, dispatch=dispatch,
                                report=report, snapshot_fn=coded.snapshot)
        while result["complete"] and not summarize_r1(batch)["finished"]:
            time.sleep(plan["idle_policy"]["poll_seconds"])
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "summarize", "status"))
    parser.add_argument("--batch", type=Path, default=main.BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "verify":
        print("Verified", verify(batch)["expected_runs"], "016 runs")
    elif args.action == "summarize":
        from batch016_report import summarize_r1
        print("Completed", summarize_r1(batch)["completed_runs"])
    elif args.action == "status":
        for seed in read(batch / EXTRA / "group_config.json")["seeds"]:
            st = read(batch / EXTRA / f"seed{seed}/queue_status.json")
            print(f"GPU{st['gpu']} seed{seed} SP-TR1 {st['status']} pid={st.get('training_pid')}")
    elif not run(batch, args.resume)["complete"]:
        raise SystemExit(1)
