"""Prepare the seven 016 methods without input prompts. Only 'run' dispatches jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

# A separately frozen launcher can update dispatch for an existing prepared
# batch. Keep all imports, training commands and hashes on its original runtime.
if __name__ == "__main__" and Path(__file__).parent.name == "handoff":
    sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "runtime"))

import run_batch010_v2_outputs as queue
import run_batch016 as previous
import run_batch016_coded as coded
from batch015_report import CODED, LEGACY_METHODS
from batch016_report import DPCC
from batch017_report import METHODS, PROTOCOL, summarize
from run_data_v2_comparison import ROOT, now, read, write
from trcore.data import digest

BATCH = ROOT / "save/017_CWRUv4_FullCMAPSS_TEPv4_BF16_P0_NoES100_EqualRel_A_4seeds"
REFERENCE = previous.BATCH
UPDATES = {"README.md", "batch015_report.py", "batch016_report.py", "batch017_report.py",
           "run_batch010_v2_outputs.py", "run_batch016.py", "run_batch016_dpcc.py",
           "run_batch016_coded.py", "run_batch017.py", "scripts/smoke_017.py", "trcore/config.py",
           "trcore/data.py", "trcore/model.py", "trcore/engine.py"}
DPCC_FILES = {"trcore/dpcc.py", "trcore/dpcc_reference.py"}
PRIOR_R1 = "A__shared_private_grouped_uv_r1"


def command(old, batch, seed):
    cmd = list(old)
    if cmd.count("--prompt-length") != 1 or cmd[cmd.index("--prompt-length") + 1] != "24":
        raise ValueError("Expected a 24-token 016 command")
    folder = batch / f"seed{seed}"
    cmd[2] = str(batch / "runtime/train.py")
    for key, value in {"--prompt-length": 0, "--save-root": folder,
                       "--split-manifest": folder / "validation_manifest.json"}.items():
        cmd[cmd.index(key) + 1] = str(value)
    return cmd


def expected_checks(plan):
    ref, batch = Path(plan["reference_batch"]), Path(plan["batch_dir"])
    rows = [r for root in (ref, ref / "dpcc", ref / "stack_sign")
            for r in read(root / "protocol_checks.json")]
    configs = {(str(r["seed"]), r["name"]): r["config"] for r in rows}
    if len(rows) != 28 or set(configs) != {(s, m) for s in plan["seeds"] for m in METHODS}:
        raise ValueError("Expected 28 distinct 016 configurations")
    checks = []
    for seed in plan["seeds"]:
        folder = batch / f"seed{seed}"
        for method in METHODS:
            old = configs[seed, method]
            if old["prompt_length"] != 24 or old["train_precision"] != "bf16":
                raise ValueError("Unexpected input protocol in 016")
            cfg = dict(old, prompt_length=0, save_root=str(folder),
                       split_manifest=str(folder / "validation_manifest.json"))
            checks.append(dict(seed=int(seed), name=method, config=cfg))
    return checks


def make_plan(batch, original, created, hashes, checks_hash):
    ref = Path(original["batch_dir"])
    if (original["methods"] != list(METHODS) or original["expected_runs"] != 28
            or {s: lane["gpu"] for s, lane in original["seeds"].items()} != previous.base.GPUS):
        raise ValueError("Expected complete seven-method 016 plan on the original GPUs")
    exclude = {"coded", "dpcc", "concurrency_after_015", "dpcc_plan_sha256", "original_sha256"}
    plan = {k: v for k, v in original.items() if k not in exclude}
    plan.update(**PROTOCOL, batch_dir=str(batch), batch_name=batch.name, created=created,
                reference_batch=str(ref), reference_sha256=digest(ref / "stack_sign/group_config.json"),
                runtime_sha256=hashes, protocol_checks_sha256=checks_hash, seeds={},
                idle_policy=dict(original["idle_policy"], handoff=(
                    "Queued until explicitly started. Once started, share each assigned GPU with 016.")))
    for seed, lane in original["seeds"].items():
        if lane["order"] != list(METHODS):
            raise ValueError(f"Unexpected 016 method order for seed{seed}")
        cmds = {m: command(lane["commands"][m], batch, seed) for m in METHODS}
        plan["seeds"][seed] = dict(lane, commands=cmds)
    return plan


def freeze(stage, original):
    ref = Path(original["batch_dir"])
    hashes = {}
    for rel in sorted(original["runtime_sha256"].keys() | DPCC_FILES | UPDATES):
        dst = stage / "runtime" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel == "trcore/engine.py":
            # The DPCC-capable loop already matches all seven methods. Only scope the GPU log.
            dst.write_text(coded.scoped_engine(ref / "runtime_dpcc" / rel))
        else:
            src = (ROOT if rel in UPDATES else ref / ("runtime_dpcc" if rel in DPCC_FILES else "runtime")) / rel
            shutil.copy2(ROOT / "docs/BATCH017.md" if rel == "README.md" else src, dst)
        hashes[rel] = digest(dst)
    return hashes


def prepare(batch):
    if batch.exists():
        raise FileExistsError(batch)
    original = coded.verify(REFERENCE)
    with TemporaryDirectory(dir=batch.parent, prefix=".batch017-") as tmp:
        stage = Path(tmp) / batch.name
        plan = make_plan(batch, original, now(), freeze(stage, original), None)
        for task in plan["tasks"]:
            shutil.copy2(REFERENCE / f"{task}_summary.json", stage)
        for seed, lane in plan["seeds"].items():
            folder = stage / f"seed{seed}"
            folder.mkdir()
            shutil.copy2(REFERENCE / folder.name / "validation_manifest.json", folder)
            if digest(folder / "validation_manifest.json") != lane["split_sha256"]:
                raise ValueError(f"Different 017 split for seed{seed}")
            write(folder / "queue_status.json", dict(seed=int(seed), gpu=lane["gpu"],
                  gpu_uuid=lane["gpu_uuid"], order=lane["order"], status="prepared",
                  updated=now(), active_jobs={}, completed=[], failed=[]))

        def dry_run(row):
            cmd = plan["seeds"][str(row["seed"])]["commands"][row["name"]]
            dry = [*cmd[:2], str(stage / "runtime/train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, cwd=plan["launch_cwd"], text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
            cfg = json.JSONDecoder().raw_decode(out)[0]
            if cfg != row["config"]:
                raise ValueError(f"017 differs from 016 for {row['seed']}/{row['name']}")
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(dry_run, expected_checks(plan)))
        write(stage / "protocol_checks.json", rows)
        plan["protocol_checks_sha256"] = digest(stage / "protocol_checks.json")
        write(stage / "group_config.json", plan)
        write(stage / "group_config.sha256.json", {"sha256": digest(stage / "group_config.json")})
        write(stage / "scheduler.json", dict(updated=now(), pid=None, status="queued",
            active={}, waiting=list(map(int, plan["seeds"])), queued_runs=len(rows), auto_start=False))
        summarize(stage)
        stage.rename(batch)
    print(f"Queued {len(rows)} 017 jobs. No scheduler or training launched.")


def verify(batch):
    plan = read(batch / "group_config.json")
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("017 plan changed")
    ref = Path(plan["reference_batch"])
    original = coded.verify(ref)
    hashes = plan["runtime_sha256"]
    if (set(hashes) != original["runtime_sha256"].keys() | UPDATES | DPCC_FILES
            or plan != make_plan(batch, original, plan["created"], hashes, digest(batch / "protocol_checks.json"))
            or read(batch / "protocol_checks.json") != expected_checks(plan)
            or (batch / "runtime/trcore/engine.py").read_text() != coded.scoped_engine(ref / "runtime_dpcc/trcore/engine.py")):
        raise ValueError("017 must differ from 016 only by prompt removal and output paths")
    for rel, sha in hashes.items():
        if (digest(batch / "runtime" / rel) != sha
                or (rel in DPCC_FILES and sha != original["dpcc"]["runtime_sha256"][rel])
                or (rel not in UPDATES | DPCC_FILES and sha != original["runtime_sha256"][rel])):
            raise ValueError(f"Frozen runtime changed: {rel}")
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        if digest(folder / "validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"017 split changed for seed{seed}")
        previous.check_queue(read(folder / "queue_status.json"), seed, lane, METHODS)
    return plan


def dpcc_state(plan):
    """Require four successful DPCC tests, independent of other 016 methods."""
    root = Path(plan["reference_batch"]) / "dpcc"
    results = [r for r in read(root / "summary.json")["runs"] if r["method"] == DPCC]
    states = {}
    for seed, lane in plan["seeds"].items():
        st = read(root / f"seed{seed}/queue_status.json")
        previous.check_queue(st, seed, lane, [DPCC])
        if st["failed"]:
            states[seed] = "failed"
        elif st["active_jobs"]:
            states[seed] = "running"
        elif st["status"] != "completed" or len(st["completed"]) != 1:
            states[seed] = "pending"
        else:
            job = st["completed"][0]
            rows = [r for r in results if r["seed"] == int(seed)]
            valid = (len(rows) == 1 and job.get("returncode", 0) == 0
                     and rows[0]["epochs"] == 100 and rows[0]["gpu"] == lane["gpu"]
                     and rows[0]["run_dir"] == job["run_dir"])
            states[seed] = "completed" if valid else "awaiting_verified_test"
    return states


def dpcc_finished(plan, states=None):
    try:
        if states is None:
            states = dpcc_state(plan)
        return set(states) == set(previous.base.GPUS) and all(v == "completed" for v in states.values())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def wait_for_dpcc(batch, plan):
    """Monitor the verified 016 results while holding the 017 scheduler lock."""
    last = None
    while True:
        try:
            states = dpcc_state(plan)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            states = {"verification_error": str(exc)}
        ready = dpcc_finished(plan, states)
        status = "ready" if ready else "waiting_for_016_dpcc"
        info = dict(updated=now(), pid=os.getpid(), status=status, auto_start=True,
                    trigger=DPCC, trigger_seeds=states, waiting=list(map(int, plan["seeds"])),
                    active={}, queued_runs=plan["expected_runs"])
        write(batch / "handoff.json", info)
        write(batch / "scheduler.json", info)
        if states != last:
            print(now(), status, states, flush=True)
            last = states
        if ready:
            return
        time.sleep(plan["idle_policy"]["poll_seconds"])


def wait_reason(plan, seed, st, gpu, elapsed):
    ref = Path(plan["reference_batch"])
    lane = plan["seeds"][seed]
    cap = min(plan["concurrency_per_gpu"], st.get("parallel_limit", plan["concurrency_per_gpu"]))
    jobs = {}
    reserved = 0
    prior_queues = [(ref, LEGACY_METHODS), (ref / "dpcc", [DPCC]), (ref / "stack_sign", [CODED])]
    if (ref / "sp_tr1/group_config.json").is_file():
        prior_queues.append((ref / "sp_tr1", [PRIOR_R1]))
    for root, order in prior_queues:
        prior = read(root / f"seed{seed}/queue_status.json")
        previous.check_queue(prior, seed, lane, order)
        if queue.unfinished(prior):
            return "waiting_for_016_dispatch"
        jobs.update(prior["active_jobs"])
        reserved += len(prior["failed"])
        if prior["active_jobs"]:
            cap = min(cap, prior.get("parallel_limit", cap))
    if len(jobs) + reserved + len(st["active_jobs"]) >= cap:
        return "waiting_for_slot"
    # All 016 trainers share the same seed directories. Count rank 1 only in
    # the prior workload; it is deliberately absent from the 017 methods.
    if gpu:
        known = {j["pid"] for j in jobs.values()}
        for pid in set(gpu["pids"]) - known:
            if any(queue.live_job(ref, pid, ref / runtime / "train.py")
                   for runtime in ("runtime_dpcc", "runtime_stack_sign", "runtime_sp_tr1")):
                return "waiting_for_untracked_016"
    old = dict(order=list(jobs), active_jobs=jobs, failed=[], completed=[])
    return previous.wait_reason(dict(plan, concurrency_per_gpu=cap), seed, st, old, gpu, elapsed)


def dispatchable(states, snapshot, streaks, plan, elapsed):
    batch = Path(plan["batch_dir"])
    for seed, st in states.items():
        pending = queue.unfinished(st)
        if not pending:
            continue
        gpu = snapshot.get(st["gpu_uuid"])
        try:
            reason = wait_reason(plan, seed, st, gpu, elapsed)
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
            queue.sync_state(batch, st)
            print(f"{now()} GPU{st['gpu']} seed{seed} {reason or 'slot verified'}", flush=True)
        if not reason:
            streaks.pop(seed, None)
            yield st, pending[0]


def freeze_handoff(batch):
    """Snapshot the scheduler revision without replacing a prepared training runtime."""
    verify(batch)
    output = batch / "handoff"
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=batch, prefix=".handoff-") as tmp:
        stage = Path(tmp) / "handoff"
        stage.mkdir()
        path = stage / "run_batch017.py"
        shutil.copy2(__file__, path)
        write(stage / "manifest.json", dict(created=now(), launcher_sha256=digest(path),
              plan_sha256=digest(batch / "group_config.json"), trigger=DPCC))
        stage.rename(output)
    print("Prepared the 016 DPCC handoff for", batch.name)


def run(batch, resume, after_dpcc=False):
    with (batch / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if Path(__file__).parent.name == "handoff":
            manifest = read(batch / "handoff/manifest.json")
            if (not after_dpcc or not Path(__file__).samefile(batch / "handoff/run_batch017.py")
                    or manifest["launcher_sha256"] != digest(Path(__file__))
                    or manifest["plan_sha256"] != digest(batch / "group_config.json")):
                raise ValueError("Use the frozen handoff launcher with --after-dpcc")
        elif not Path(__file__).samefile(batch / "runtime/run_batch017.py"):
            raise ValueError("Use the frozen 017 launcher")
        plan = verify(batch)
        if after_dpcc:
            if not resume and any(read(batch / f"seed{s}/queue_status.json")["status"] != "prepared"
                                  for s in plan["seeds"]):
                raise RuntimeError("017 already dispatched. Use --resume to continue.")
            if not resume or read(batch / "scheduler.json")["status"] in ("queued", "waiting_for_016_dpcc", "ready"):
                wait_for_dpcc(batch, plan)
                plan = verify(batch)
        return queue.schedule(batch, plan, resume=resume, dispatch=dispatchable,
                              report=summarize, snapshot_fn=coded.snapshot)


def status(batch):
    info = read(batch / "scheduler.json")
    print("017", info["status"], "pid", info["pid"])
    if "trigger_seeds" in info:
        print("016 DPCC", info["trigger_seeds"])
    for seed in read(batch / "group_config.json")["seeds"]:
        st = read(batch / f"seed{seed}/queue_status.json")
        print(f"GPU{st['gpu']} seed{seed}: running={len(st['active_jobs'])} "
              f"pending={len(queue.unfinished(st))} completed={len(st['completed'])} failed={len(st['failed'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "freeze-handoff", "verify", "status", "run", "summarize"))
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--after-dpcc", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "freeze-handoff":
        freeze_handoff(batch)
    elif args.action == "verify":
        print("Verified", verify(batch)["expected_runs"], "017 jobs")
    elif args.action == "status":
        status(batch)
    elif args.action == "summarize":
        print("Completed", summarize(batch)["completed_runs"])
    elif not run(batch, args.resume, args.after_dpcc)["complete"]:
        raise SystemExit(1)
