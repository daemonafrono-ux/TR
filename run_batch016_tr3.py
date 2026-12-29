"""Append the pure rank-3 control to 016 without changing existing training queues."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import run_batch010_v2_outputs as queue
import run_batch016 as main
import run_batch016_coded as coded
import run_batch016_sp_tr1 as prior
from batch015_report import R3, SHARED, SHARED_R3
from batch016_report import CODED_METHODS, TR3_METHODS, summarize_tr3
from run_data_v2_comparison import ROOT, now, read, write
from trcore.data import digest

EXTRA, RUNTIME = "tr3", "runtime_tr3"
UPDATES = {"README.md", "run_batch016_tr3.py", "batch015_report.py", "batch016_report.py"}
PEER = "017_CWRUv4_FullCMAPSS_TEPv4_BF16_P0_NoES100_EqualRel_A_4seeds"


def command(batch, sp3):
    """Preserve the original SP-TR3 command except for the run identity and routing."""
    cmd = list(sp3)
    for flag, value in (("--name", R3), ("--tr-rank", "3"), ("--layer-routing", "shared_private")):
        if cmd.count(flag) != 1 or cmd[cmd.index(flag) + 1:cmd.index(flag) + 2] != [value]:
            raise ValueError(f"Expected 016 SP-TR3 {flag} {value}")
    if any(flag in cmd for flag in ("--dpcc", "--ffn-closure-code", "--task-layer-cores")):
        raise ValueError("Expected the original SP-TR3 adapter")
    cmd[2] = str(batch / RUNTIME / "train.py")
    cmd[cmd.index("--name") + 1] = SHARED_R3
    cmd[cmd.index("--layer-routing") + 1] = "none"
    return cmd


def checks(batch):
    # Triangulate against both controls. The changed fields must agree exactly.
    rows = read(batch / "protocol_checks.json")
    shared = {r["seed"]: r["config"] for r in rows if r["name"] == SHARED}
    result = []
    for row in rows:
        if row["name"] != R3:
            continue
        seed = row["seed"]
        cfg = dict(row["config"], name=SHARED_R3, layer_routing="none")
        if cfg != dict(shared[seed], name=SHARED_R3, tr_rank=3):
            raise ValueError(f"016 controls differ beyond routing/rank for seed{seed}")
        result.append(dict(seed=seed, name=SHARED_R3, config=cfg))
    return result


def make_plan(batch, original, ext):
    methods = list(TR3_METHODS)
    if original["methods"] != methods[:-1]:
        raise ValueError("Expected the existing eight-method 016 plan")
    lanes = {}
    for seed, lane in original["seeds"].items():
        cmds = lane["commands"]
        lanes[seed] = dict(lane, order=methods, commands={**cmds, SHARED_R3: command(batch, cmds[R3])})
    return dict(original, seeds=lanes, methods=methods, expected_runs=len(lanes) * len(methods),
                tr3=ext, sp_tr1_plan_sha256=digest(batch / prior.EXTRA / "group_config.json"),
                idle_policy=dict(original["idle_policy"], handoff="Append one pure TR3 run per 016 seed."))


def prepare(batch):
    if (batch / EXTRA).exists() or (batch / RUNTIME).exists():
        raise FileExistsError("016 TR3 already prepared")
    original = prior.verify(batch)
    rows = checks(batch)
    with TemporaryDirectory(dir=batch, prefix=".tr3-") as tmp:
        runtime, extra = Path(tmp) / RUNTIME, Path(tmp) / EXTRA
        extra.mkdir()
        hashes = {}
        # SP-TR1 froze the same training code, including the UUID-scoped device log.
        for rel in sorted(original[prior.EXTRA]["runtime_sha256"].keys() | UPDATES):
            source = (ROOT if rel in UPDATES else batch / prior.RUNTIME) / rel
            dest = runtime / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "docs/BATCH016.md" if rel == "README.md" else source, dest)
            hashes[rel] = digest(dest)
        for row in rows:
            seed = str(row["seed"])
            lane = original["seeds"][seed]
            cmd = command(batch, lane["commands"][R3])
            cmd[2] = str(runtime / "train.py")
            out = subprocess.check_output([*cmd, "--dry-run"], cwd=original["launch_cwd"], text=True,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
            if json.JSONDecoder().raw_decode(out)[0] != row["config"]:
                raise ValueError(f"TR3 configuration drift for seed{seed}")
            folder = extra / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(seed=int(seed), gpu=lane["gpu"], gpu_uuid=lane["gpu_uuid"],
                  order=[SHARED_R3], status="prepared", updated=now(), active_jobs={}, failed=[], completed=[]))
        write(extra / "protocol_checks.json", rows)
        plan = make_plan(batch, original, dict(created=now(), runtime_sha256=hashes,
                         protocol_checks_sha256=digest(extra / "protocol_checks.json")))
        write(extra / "group_config.json", plan)
        write(extra / "group_config.sha256.json", {"sha256": digest(extra / "group_config.json")})
        runtime.rename(batch / RUNTIME)
        extra.rename(batch / EXTRA)
    print("Prepared four pure TR3 jobs for 016")


def verify(batch):
    original = prior.verify(batch)
    extra = batch / EXTRA
    plan = read(extra / "group_config.json")
    ext = plan[EXTRA]
    source = original[prior.EXTRA]["runtime_sha256"]
    if (digest(extra / "group_config.json") != read(extra / "group_config.sha256.json")["sha256"]
            or digest(extra / "protocol_checks.json") != ext["protocol_checks_sha256"]
            or read(extra / "protocol_checks.json") != checks(batch)
            or plan != make_plan(batch, original, ext)
            or set(ext["runtime_sha256"]) != source.keys() | UPDATES):
        raise ValueError("Unexpected 016 TR3 configuration")
    for rel, sha in ext["runtime_sha256"].items():
        if digest(batch / RUNTIME / rel) != sha or (rel not in UPDATES and sha != source[rel]):
            raise ValueError(f"Unexpected TR3 runtime file: {rel}")
    for seed, lane in plan["seeds"].items():
        main.check_queue(read(extra / f"seed{seed}/queue_status.json"), seed, lane, [SHARED_R3])
    return plan


def wait_reason(plan, seed, st, gpu, elapsed):
    batch = Path(plan["batch_dir"])
    peer = batch.parent / PEER
    path = peer / f"seed{seed}/queue_status.json"
    jobs = {}
    if path.is_file():
        other = read(path)
        main.check_queue(other, seed, plan["seeds"][seed], CODED_METHODS)
        jobs = other["active_jobs"]
    # Count active 017 jobs for the original memory, occupancy and startup guards.
    # Completed 017 runs have their own report and do not gate this ablation.
    live = dict(order=list(jobs), active_jobs=jobs, completed=[], failed=[])
    reason = main.wait_reason(dict(plan, reference_batch=str(peer)), seed, st, live, gpu, elapsed)
    if reason:
        return reason
    if any(queue.live_job(batch, pid, batch / RUNTIME / "train.py") for pid in gpu["pids"]):
        return "waiting_for_untracked_process"
    return None


def dispatchable(states, snapshot, streaks, plan, elapsed):
    extra = Path(plan["batch_dir"]) / EXTRA
    for seed, st in states.items():
        if not queue.unfinished(st):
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
        if reason:
            if st.get("wait_reason") != reason:
                st["wait_reason"] = reason
                queue.sync_state(extra, st)
                print(now(), seed, reason, flush=True)
            continue
        st.pop("wait_reason", None)
        streaks.pop(seed, None)
        st["slot_verified"] = dict(at=now(), free_mib=gpu["memory_free_mib"])
        yield st, SHARED_R3


def run(batch, resume):
    extra = batch / EXTRA
    with (extra / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(__file__).samefile(batch / RUNTIME / "run_batch016_tr3.py"):
            raise ValueError("Use the frozen launcher")
        plan = verify(batch)
        lanes = {s: dict(lane, order=[SHARED_R3]) for s, lane in plan["seeds"].items()}
        subplan = dict(plan, seeds=lanes, result_root=str(batch), trainer=str(batch / RUNTIME / "train.py"))
        summarize_tr3(batch)
        return queue.schedule(extra, subplan, resume=resume, dispatch=dispatchable,
                              report=lambda _: summarize_tr3(batch), snapshot_fn=coded.snapshot)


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
        print("Verified", verify(batch)["expected_runs"], "016 jobs")
    elif args.action == "summarize":
        print("Completed", summarize_tr3(batch)["completed_runs"])
    elif args.action == "status":
        for seed in read(batch / EXTRA / "group_config.json")["seeds"]:
            st = read(batch / EXTRA / f"seed{seed}/queue_status.json")
            print(f"GPU{st['gpu']} seed{seed} TR3 {st['status']} pid={st.get('training_pid')}")
    elif not run(batch, args.resume)["complete"]:
        raise SystemExit(1)
