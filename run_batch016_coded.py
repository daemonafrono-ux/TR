"""Run the fixed FFN stack-sign SP-TR4 comparison in 016 alongside DPCC."""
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
import run_batch016_dpcc as dpcc
from batch015_report import CODED, SP
from batch016_report import DPCC, DPCC_METHODS, METHODS
from run_data_v2_comparison import ROOT, now, read, smi, write
from trcore.data import digest

# The live 016 schedulers own their five- and six-method plans and reports.
# Their frozen checks exclude the historical coded/ plan. Use a separate queue.
ORDER = (*DPCC_METHODS, CODED)
EXTRA = "stack_sign"
RUNTIME = "runtime_stack_sign"
UPDATES = {"README.md", "batch015_report.py", "batch016_report.py", "run_batch016.py",
           "run_batch016_dpcc.py", "run_batch016_coded.py", "run_batch010_v2_outputs.py",
           "scripts/smoke_016_coded.py", "trcore/engine.py"}


def snapshot():
    """Restrict both hardware and process queries to the assigned devices."""
    cards = "3,4,5,6"
    rows = smi(cards, "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu")
    gpus = {uuid: dict(index=int(i), uuid=uuid, name=name, memory_used_mib=int(used),
                       memory_free_mib=int(free), memory_total_mib=int(total), util_pct=int(util), pids=[])
            for i, uuid, name, used, free, total, util in rows if int(i) in (3, 4, 5, 6)}
    for uuid, pid in smi(cards, "--query-compute-apps=gpu_uuid,pid"):
        if uuid in gpus:
            gpus[uuid]["pids"].append(int(pid))
    return gpus


def command(batch, sp):
    cmd = list(sp)
    if cmd[cmd.index("--name") + 1] != SP or "--ffn-closure-code" in cmd or "--dpcc" in cmd:
        raise ValueError("Expected a plain SP-TR4 command")
    cmd[2] = str(batch / RUNTIME / "train.py")
    cmd[cmd.index("--name") + 1] = CODED
    return [*cmd, "--ffn-closure-code", "stack_sign"]


def checks(batch):
    return [dict(seed=r["seed"], name=CODED, config=dict(r["config"], name=CODED,
                 ffn_closure_code="stack_sign")) for r in read(batch / "protocol_checks.json") if r["name"] == SP]


def combined_plan(batch, original, ext):
    lanes = {}
    for seed, lane in original["seeds"].items():
        cmds = lane["commands"]
        lanes[seed] = dict(lane, order=list(ORDER), commands={**cmds, CODED: command(batch, cmds[SP])})
    return dict(original, methods=list(ORDER), seeds=lanes, expected_runs=len(lanes)*len(ORDER),
                dpcc_plan_sha256=digest(batch / "dpcc/group_config.json"), coded=ext,
                idle_policy=dict(original["idle_policy"], handoff="Append stack_sign to the assigned 016 GPU."))


def scoped_engine(path):
    # Keep the identical SP training loop. Limit the startup log to the assigned UUID.
    src = path.read_text()
    prefix = '["nvidia-smi", "--query-gpu='
    if src.count(prefix) != 1:
        raise ValueError("Unexpected device query in original 016 engine")
    return src.replace(prefix, '["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=')


def prepare(batch):
    if (batch / EXTRA).exists() or (batch / RUNTIME).exists():
        raise FileExistsError("016 stack-sign already prepared")
    original = dpcc.verify(batch)
    if not dpcc.all_015_done(original):
        raise ValueError("This addition requires 015 to have finished")
    rows = checks(batch)
    with TemporaryDirectory(dir=batch, prefix=".stack-sign-") as tmp:
        runtime, extra = Path(tmp) / RUNTIME, Path(tmp) / EXTRA
        extra.mkdir()
        hashes = {}
        for rel in sorted(original["runtime_sha256"].keys() | UPDATES):
            dst = runtime / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rel == "trcore/engine.py":
                dst.write_text(scoped_engine(batch / "runtime" / rel))
            else:
                src = (ROOT if rel in UPDATES else batch / "runtime") / rel
                shutil.copy2(ROOT / "docs/BATCH016.md" if rel == "README.md" else src, dst)
            hashes[rel] = digest(dst)
        for row in rows:
            seed = str(row["seed"])
            lane = original["seeds"][seed]
            cmd = command(batch, lane["commands"][SP])
            dry = [*cmd[:2], str(runtime / "train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, cwd=original["launch_cwd"], text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
            if json.JSONDecoder().raw_decode(out)[0] != row["config"]:
                raise ValueError(f"Unexpected change vs SP-TR4 for seed{seed}")
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(seed=int(seed), gpu=lane["gpu"],
                  gpu_uuid=lane["gpu_uuid"], order=[CODED], status="prepared", updated=now(),
                  active_jobs={}, completed=[], failed=[]))
        write(extra / "protocol_checks.json", rows)
        plan = combined_plan(batch, original, dict(created=now(), runtime_sha256=hashes,
                             protocol_checks_sha256=digest(extra / "protocol_checks.json")))
        write(extra / "group_config.json", plan)
        write(extra / "group_config.sha256.json", {"sha256": digest(extra / "group_config.json")})
        runtime.rename(batch / RUNTIME)
        extra.rename(batch / EXTRA)
    verify(batch)
    from batch016_report import summarize_coded
    summarize_coded(batch)
    print("Prepared four stack-sign runs in 016")


def verify(batch):
    original = dpcc.verify(batch)
    extra = batch / EXTRA
    plan = read(extra / "group_config.json")
    ext = plan["coded"]
    if (digest(extra / "group_config.json") != read(extra / "group_config.sha256.json")["sha256"]
            or digest(extra / "protocol_checks.json") != ext["protocol_checks_sha256"]
            or read(extra / "protocol_checks.json") != checks(batch)
            or plan != combined_plan(batch, original, ext)
            or set(ext["runtime_sha256"]) != original["runtime_sha256"].keys() | UPDATES
            or (batch / RUNTIME / "trcore/engine.py").read_text() != scoped_engine(batch / "runtime/trcore/engine.py")):
        raise ValueError("Unexpected stack-sign plan or configuration")
    for rel, sha in ext["runtime_sha256"].items():
        if (digest(batch / RUNTIME / rel) != sha
                or (rel not in UPDATES and sha != original["runtime_sha256"][rel])):
            raise ValueError(f"Unexpected stack-sign runtime file: {rel}")
    for seed, lane in plan["seeds"].items():
        main.check_queue(read(extra / f"seed{seed}/queue_status.json"), seed, lane, [CODED])
    return plan


def wait_reason(plan, seed, st, parent, dp, old, gpu):
    lane = plan["seeds"][seed]
    main.check_queue(parent, seed, lane, METHODS)
    main.check_queue(dp, seed, lane, [DPCC])
    if queue.unfinished(parent) or queue.unfinished(dp):
        return "waiting_for_016_dispatch"
    active = {**parent["active_jobs"], **dp["active_jobs"]}
    cap = plan["concurrency_per_gpu"]
    limit = min(cap, *(s.get("parallel_limit", cap) for s in (st, parent, dp)))
    if len(active) + len(parent["failed"]) + len(dp["failed"]) + len(old["active_jobs"]) >= limit:
        return "waiting_for_slot"
    merged = dict(parent, active_jobs=active, parallel_limit=limit)
    reason = main.wait_reason(plan, seed, merged, old, gpu, {})
    if reason:
        return reason
    batch = Path(plan["batch_dir"])
    for pid in gpu["pids"]:
        if queue.live_job(batch, pid, batch / RUNTIME / "train.py"):
            return "waiting_for_untracked_coded"
        if pid not in {j["pid"] for j in active.values()} and queue.live_job(batch, pid, batch / "runtime_dpcc/train.py"):
            return "waiting_for_untracked_dpcc"
    for job in parent["completed"]:
        main.verified_exit(batch, seed, job, plan, set(gpu["pids"]))
    return None


def dispatchable(states, snapshot, streaks, plan, elapsed):
    batch = Path(plan["batch_dir"])
    for seed, st in states.items():
        if not queue.unfinished(st):
            continue
        gpu = snapshot.get(st["gpu_uuid"])
        try:
            old = main.previous_queue(Path(plan["reference_batch"]), seed, plan["seeds"][seed])
            parent, dp = (read(root / f"seed{seed}/queue_status.json") for root in (batch, batch / "dpcc"))
            reason = wait_reason(plan, seed, st, parent, dp, old, gpu)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reason = f"waiting_for_verification: {exc}"
        if reason:
            streaks.pop(seed, None)
        else:
            streaks[seed] = streaks.get(seed, 0) + 1
            if streaks[seed] < plan["idle_policy"]["stable_samples"]:
                reason = "checking_free_memory"
        if reason != st.get("wait_reason"):
            if reason:
                st["wait_reason"] = reason
            else:
                st.pop("wait_reason", None)
            print(f"{now()} GPU{st['gpu']} seed{seed} {reason or 'slot verified'}", flush=True)
            queue.sync_state(batch / EXTRA, st)
        if not reason:
            st["slot_verified"] = dict(at=now(), free_mib=gpu["memory_free_mib"],
                active_016=list(parent["active_jobs"]) + list(dp["active_jobs"]))
            streaks.pop(seed, None)
            yield st, CODED


def run(batch, resume):
    from batch016_report import summarize_coded
    extra = batch / EXTRA
    with (extra / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(__file__).samefile(batch / RUNTIME / "run_batch016_coded.py"):
            raise ValueError("Use the frozen launcher")
        plan = verify(batch)
        lanes = {s: dict(lane, order=[CODED]) for s, lane in plan["seeds"].items()}
        subplan = dict(plan, seeds=lanes, result_root=str(batch), trainer=str(batch / RUNTIME / "train.py"))
        last = None

        def dispatch(states, snapshot, streaks, plan, elapsed):
            nonlocal last
            parents = (read(root / f"seed{s}/queue_status.json")
                       for s in states for root in (batch, batch / "dpcc"))
            counts = tuple((len(p["completed"]), len(p["failed"])) for p in parents)
            if counts != last:
                summarize_coded(batch)
                last = counts
            yield from dispatchable(states, snapshot, streaks, plan, elapsed)

        def report(_):
            rows = summarize_coded(batch)["runs"]
            done = sum(r["method"] == CODED for r in rows)
            return dict(complete=done == len(lanes), completed_runs=done, expected_runs=len(lanes))

        result = queue.schedule(extra, subplan, resume=resume, dispatch=dispatch,
                                report=report, snapshot_fn=snapshot)
        while result["complete"] and not summarize_coded(batch)["finished"]:
            time.sleep(plan["idle_policy"]["poll_seconds"])
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify", "summarize", "status"))
    parser.add_argument("--batch", type=Path, default=main.BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "verify":
        print("Verified", verify(batch)["expected_runs"], "016 jobs")
    elif args.action == "summarize":
        from batch016_report import summarize_coded
        print("Completed", summarize_coded(batch)["completed_runs"])
    elif args.action == "status":
        main.status(batch)
        for seed in read(batch / EXTRA / "group_config.json")["seeds"]:
            st = read(batch / EXTRA / f"seed{seed}/queue_status.json")
            print(f"GPU{st['gpu']} seed{seed} stack_sign {st['status']} pid={st.get('training_pid')}")
    elif not run(batch, args.resume)["complete"]:
        raise SystemExit(1)
