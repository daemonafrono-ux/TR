"""015: run the frozen 014 training protocol on CWRU-v4, C-MAPSS-full and TEP-v4."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import pwd
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import batch014_report
from batch015_report import LEGACY_METHODS as METHODS, TASKS, TEST_SIZES, SP, SHARED, R3, summarize
import run_batch010_v2_outputs as queue
from run_batch014_v4 import BATCH as REFERENCE, REFERENCE as FULL, GPUS, METHODS as ORIGINALS
from run_data_v2_comparison import ROOT, now, read, write
from trcore.config import V4_TASKS, parse_config
from trcore.data import TaskBatchSampler, build_manifest, digest

BATCH = ROOT / "save/015_CWRUv4_FullCMAPSS_TEPv4_NoES100_EqualRel_A_4seeds"
DATA = ROOT / "data/015_v4_full"
EPOCHS = 100
# One 014 process occupies 13,844–13,970 MiB including context on the 95,830 MiB H100s.
# Reserve 15 GiB for the incoming process plus at least 5 GiB of headroom.
MIN_FREE_MIB = 20 * 1024
CUDA_FRACTION = "0.16"
FIFTH_SLOT_GUARD = {"gpu": 6, "user": "czt", "limit": 4}
ROLLING_GPUS = [3, 4, 5]
HANDOFF = ("GPUs 3/4/5: up to five 014 + 015 jobs per GPU, refill after each verified 014 exit. "
           "GPU6: wait for all 014 final validations and overlap one 015 job with final tests.")


def template(name):
    return SP if name in (SHARED, R3) else name


def command(old, batch, seed, data, name):
    """014 recorded --tr-rank twice for SP. Emit a single unambiguous value."""
    cmd = list(old)
    cmd[2] = str(batch / "runtime/train.py")
    pos = cmd.index("--tasks") + 1
    if cmd[pos:pos+3] != list(V4_TASKS) or cmd[cmd.index("--name")+1] != template(name):
        raise ValueError("Unexpected 014 template")
    cmd[pos:pos+3] = TASKS
    folder = batch / f"seed{seed}"
    for flag, value in {"--name": name, "--save-root": folder, "--data-root": data,
                        "--split-manifest": folder / "validation_manifest.json"}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    if template(name) == SP:
        while "--tr-rank" in cmd:
            pos = cmd.index("--tr-rank")
            del cmd[pos:pos+2]
        cmd.extend(["--tr-rank", "3" if name == R3 else "4"])
        if name == SHARED:
            cmd[cmd.index("--layer-routing") + 1] = "none"
    return cmd


def check_config(actual, old, batch, seed, data, name, uuid):
    expected_parent = dict(name=template(name), seed=int(seed), split_seed=int(seed), gpu=uuid,
                           tasks=list(V4_TASKS), epochs=EPOCHS, early_stopping=False,
                           output_mode="numeric_expectation", selection_mode="equal_relative",
                           sampling="softmax_size", teacher=False)
    if template(name) == SP:
        expected_parent.update(method="matrix_tr", sharing="ffn_cross", compute="grouped_uv",
                               layer_routing="shared_private", tr_rank=4, task_layer_cores=False)
    if any(old[k] != v for k, v in expected_parent.items()):
        raise ValueError(f"Unexpected 014 config for {name}/{seed}")
    folder = batch / f"seed{seed}"
    expected = dict(old, name=name, tasks=list(TASKS), data_root=str(data), save_root=str(folder),
                    split_manifest=str(folder / "validation_manifest.json"))
    if name == SHARED:
        expected.update(layer_routing="none")
    if name == R3:
        expected.update(tr_rank=3)
    if expected != actual:
        diff = sorted(k for k in expected.keys() | actual.keys()
                      if k not in expected or k not in actual or actual[k] != expected[k])
        raise ValueError(f"Protocol drift for seed{seed}/{name}: {diff}")


def link_sources(ref, full):
    DATA.mkdir(parents=True, exist_ok=True)
    sources = {}
    for task in TASKS:
        target = Path((full if task == "cmapss-full" else ref)["data_root"]) / task
        link = DATA / task
        if not target.is_dir():
            raise FileNotFoundError(target)
        if not link.is_symlink() and not link.exists():
            link.symlink_to(target, target_is_directory=True)
        if not link.is_symlink() or not link.samefile(target):
            raise ValueError(f"Unexpected data link: {link}")
        sources[task] = str(target.resolve())
    return sources


def freeze(stage, ref):
    # Use 014's exact training code, queue and parent result validator.
    files = {}
    for rel, sha in ref["runtime_sha256"].items():
        if rel.startswith("scripts/") or rel == "README.md":
            continue
        path = REFERENCE / "runtime" / rel
        if digest(path) != sha:
            raise ValueError(f"Modified 014 runtime: {rel}")
        files[rel] = path
    for rel in ("run_batch015_full.py", "run_batch015_coded.py", "batch015_report.py", "scripts/verify_batch015.py",
                "scripts/smoke_015.py"):
        files[rel] = ROOT / rel
    files["README.md"] = ROOT / "docs/BATCH015.md"
    result = {}
    for rel, source in files.items():
        target = stage / "runtime" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        result[rel] = digest(target)
    return result


def parent_runs(ref, seed):
    folder = REFERENCE / f"seed{seed}"
    st = read(folder / "queue_status.json")
    lane = ref["seeds"][seed]
    if (st["seed"] != int(seed) or st["gpu"] != GPUS[seed] or st["gpu_uuid"] != lane["gpu_uuid"]
            or st["order"] != list(ORIGINALS) or st["failed"]):
        raise ValueError(f"Unexpected 014 assignment for seed{seed}")
    jobs = {**{j["method"]: j for j in st["completed"]}, **st["active_jobs"]}
    parents = {}
    for name in ORIGINALS:
        pid = jobs[name]["pid"]
        run, = [d for d in folder.glob(f"[0-9]*_{name}_seed{seed}_*")
                if (d / "device.json").is_file() and read(d / "device.json")["pid"] == pid]
        if (read(run / "device.json")["CUDA_VISIBLE_DEVICES"] != lane["gpu_uuid"]
                or digest(run / "validation_manifest.json") != lane["split_sha256"]
                or read(run / "backbone_sha256.json") != ref["backbone_sha256"]):
            raise ValueError(f"014 reference mismatch: {run}")
        parents[name] = dict(pid=pid, run=str(run))
    return parents


def prepare(batch):
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(batch)
    for root in (REFERENCE, FULL):
        if digest(root / "group_config.json") != read(root / "group_config.sha256.json")["sha256"]:
            raise ValueError(f"Reference changed: {root}")
    ref, full = (read(root / "group_config.json") for root in (REFERENCE, FULL))
    cfg, _ = parse_config(ref["seeds"]["42"]["commands"][SP][3:])
    if (str(Path(sys.executable).absolute()) != ref["python_executable"]
            or dependency_info() != ref["library_versions"] or model_fingerprint(cfg) != ref["backbone_sha256"]
            or ref["methods"] != list(ORIGINALS) or set(ref["seeds"]) != set(GPUS)):
        raise ValueError("014 environment, T5 or methods changed")
    sources = link_sources(ref, full)
    plan = {k: ref[k] for k in (
        "protocol", "early_stopping", "keep_checkpoints", "selection_mode", "selection_rul_reference",
        "backbone_sha256", "library_versions", "numeric_rul_values", "numeric_rul_token_ids",
        "python_executable", "launch_cwd", "max_gpus",
        "launch_stagger_seconds", "failure_policy", "output_modes", "epochs")}
    plan.update(batch_name=batch.name, batch_dir=str(batch), created=now(), data_root=str(DATA),
                tasks=list(TASKS), test_sizes=TEST_SIZES, data_sources=sources, methods=list(METHODS),
                expected_runs=len(METHODS)*len(GPUS), seeds={}, reference_batch=str(REFERENCE),
                concurrency_per_gpu=5, child_env=dict(ref["child_env"], TR_CUDA_MEMORY_FRACTION=CUDA_FRACTION),
                reference_sha256=digest(REFERENCE / "group_config.json"), full_batch=str(FULL),
                full_sha256=digest(FULL / "group_config.json"),
                idle_policy=dict(ref["idle_policy"], min_launch_free_mib=MIN_FREE_MIB, stable_samples=2,
                                 fifth_slot_guard=FIFTH_SLOT_GUARD, rolling_gpus=ROLLING_GPUS,
                                 handoff=HANDOFF))
    with TemporaryDirectory(dir=batch.parent, prefix=".batch015-") as tmp:
        stage = Path(tmp) / batch.name
        plan["runtime_sha256"] = freeze(stage, ref)
        for task in TASKS:
            shutil.copy2(DATA / task / "summary.json", stage / f"{task}_summary.json")
        checks = []
        for seed, gpu in GPUS.items():
            lane = ref["seeds"][seed]
            parents = parent_runs(ref, seed)
            folder = stage / f"seed{seed}"
            folder.mkdir()
            manifest = folder / "validation_manifest.json"
            split = build_manifest(DATA, TASKS, cfg.validation_ratio, int(seed))
            old = read(REFERENCE / f"seed{seed}/validation_manifest.json")["tasks"]
            old_full = read(FULL / f"seed{seed}/validation_manifest.json")["tasks"]
            for task, entry in split["tasks"].items():
                source = old_full if task == "cmapss-full" else old
                if entry != source[task] or entry["test_size"] != TEST_SIZES[task]:
                    raise ValueError(f"Unexpected split, normalization or test set for {task}/{seed}")
            write(manifest, split)
            sizes = {t: split["tasks"][t]["train_size"] for t in TASKS}
            sampler = TaskBatchSampler(list(sizes.values()), cfg.batch_size, int(seed), cfg.sampling)
            commands = {}
            for name in METHODS:
                base = template(name)
                commands[name] = command(lane["commands"][base], batch, seed, DATA, name)
                checks.append((seed, name, commands[name], Path(parents[base]["run"]), lane["gpu_uuid"]))
            plan["seeds"][seed] = dict(gpu=gpu, gpu_uuid=lane["gpu_uuid"], parents=parents, order=list(METHODS),
                commands=commands, split_sha256=digest(manifest), steps_per_epoch=len(sampler),
                train_sizes=sizes, task_probabilities=dict(zip(TASKS, sampler.probabilities.tolist())))
            write(folder / "queue_status.json", dict(seed=int(seed), status="prepared", order=list(METHODS),
                  gpu=gpu, gpu_uuid=lane["gpu_uuid"], active_jobs={}, completed=[], failed=[], updated=now()))
            print(f"GPU{gpu} seed{seed} train={sizes} steps/epoch={len(sampler)}", flush=True)

        def dry_run(item):
            seed, name, cmd, run, uuid = item
            dry = [*cmd[:2], str(stage / "runtime/train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, text=True, cwd=ref["launch_cwd"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
            actual = json.JSONDecoder().raw_decode(out)[0]
            check_config(actual, read(run / "config.json"), batch, seed, DATA, name, uuid)
            return dict(seed=int(seed), name=name, reference_run=str(run), config=actual)

        with ThreadPoolExecutor(max_workers=4) as pool:
            write(stage / "protocol_checks.json", list(pool.map(dry_run, checks)))
        plan["protocol_checks_sha256"] = digest(stage / "protocol_checks.json")
        write(stage / "group_config.json", plan)
        write(stage / "group_config.sha256.json", {"sha256": digest(stage / "group_config.json")})
        stage.rename(batch)
    summarize(batch)
    print(f"Checked {len(checks)} commands in {batch}")


def verify_base(batch):
    plan = read(batch / "group_config.json")
    ref = Path(plan["reference_batch"])
    if (digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]
            or plan["batch_dir"] != str(batch) or plan["tasks"] != list(TASKS)
            or plan["methods"] != list(METHODS) or set(plan["seeds"]) != set(GPUS)
            or plan["expected_runs"] != 20 or plan["epochs"] != EPOCHS
            or plan["max_gpus"] != 4 or plan["concurrency_per_gpu"] != 5
            or plan["idle_policy"]["min_launch_free_mib"] != MIN_FREE_MIB
            or plan["idle_policy"].get("fifth_slot_guard") != FIFTH_SLOT_GUARD
            or plan["idle_policy"].get("rolling_gpus") != ROLLING_GPUS
            or plan["child_env"]["TR_CUDA_MEMORY_FRACTION"] != CUDA_FRACTION
            or digest(ref / "group_config.json") != plan["reference_sha256"]
            or digest(Path(plan["full_batch"]) / "group_config.json") != plan["full_sha256"]
            or digest(batch / "protocol_checks.json") != plan["protocol_checks_sha256"]):
        raise ValueError("Invalid 015 plan or protocol")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha:
            raise ValueError(f"Frozen file changed: {rel}")
    original = read(ref / "group_config.json")
    for seed, lane in plan["seeds"].items():
        st = read(batch / f"seed{seed}/queue_status.json")
        old = original["seeds"][seed]
        cmds = {m: command(old["commands"][template(m)], batch, seed, plan["data_root"], m) for m in METHODS}
        if (st["seed"] != int(seed) or st["order"] != lane["order"] or lane["order"] != list(METHODS)
                or st["gpu"] != GPUS[seed] or st["gpu"] != lane["gpu"] or st["gpu_uuid"] != lane["gpu_uuid"]
                or lane["gpu_uuid"] != old["gpu_uuid"] or cmds != lane["commands"]):
            raise ValueError(f"015 queue mismatch for seed {seed}")
    return plan


def verify(batch):
    from scripts.verify_batch015 import verify as verify_data
    plan = verify_base(batch)
    if (batch / "coded/group_config.json").is_file():
        from run_batch015_coded import verify_extension
        plan = verify_extension(batch, plan)
    verify_data(batch)
    return plan


def handoff_stage(ref, seed, lane, rolling_pids=None):
    """Check 014 identity and all finished results before reusing any slot.

    On rolling GPUs an 014 slot stays occupied through the final test and
    process exit. Never infer a free slot from a missing PID alone.
    """
    st = read(ref / f"seed{seed}/queue_status.json")
    if (st["seed"] != int(seed) or st["gpu"] != lane["gpu"] or st["gpu_uuid"] != lane["gpu_uuid"]
            or st["order"] != list(ORIGINALS) or st["failed"]):
        raise ValueError("014 queue identity changed or a job failed")
    done = {j["method"]: j for j in st["completed"]}
    jobs = {**done, **st["active_jobs"]}
    if set(jobs) != set(ORIGINALS) or len(done) + len(st["active_jobs"]) != len(ORIGINALS):
        raise ValueError("Incomplete 014 queue")
    if rolling_pids is not None and set(rolling_pids) != {j["pid"] for j in st["active_jobs"].values()}:
        raise ValueError("014 queue and GPU processes are not yet synchronized")
    training = False
    plan = read(ref / "group_config.json")
    steps = EPOCHS * plan["seeds"][seed]["steps_per_epoch"]
    for name in ORIGINALS:
        parent = lane["parents"][name]
        run = Path(parent["run"])
        if jobs[name]["pid"] != parent["pid"]:
            raise ValueError(f"Unexpected 014 process for {name}")
        progress = read(run / "progress.json")
        if progress["status"] == "running":
            last = progress["last_epoch"]
            if (name in done or not 0 < last["epoch"] <= EPOCHS
                    or last["step"] != last["epoch"] * plan["seeds"][seed]["steps_per_epoch"]):
                raise ValueError(f"Invalid last epoch for {name}")
            if last["epoch"] < EPOCHS:
                training = True
                continue
        elif (progress["status"] != "completed" or progress["epochs_completed"] != EPOCHS
              or progress["optimizer_steps"] != steps):
            raise ValueError(f"Invalid 014 completion for {name}")
        if read(run / "checkpoints/index.json")["best"] != progress["best"]:
            raise ValueError(f"Unverified best checkpoint for {name}")
    for name, job in done.items():
        run = Path(lane["parents"][name]["run"])
        if str(run) != job["run_dir"]:
            raise ValueError(f"Wrong 014 result folder for {name}")
        batch014_report._row(run, seed, name, lane["gpu"], job, plan)
    if training:
        return "training"
    return "completed" if len(done) == len(ORIGINALS) else "testing"


def profiled(batch, seed, name, job):
    """CUDA PID visibility alone can precede loading the model by many seconds."""
    for run in (batch / f"seed{seed}").glob(f"[0-9]*_{name}_seed{seed}_*"):
        if (run / "compute_profile.json").is_file() and read(run / "device.json")["pid"] == job["pid"]:
            return True
    return False


def gpu_owner(pid):
    return pwd.getpwuid(Path(f"/proc/{pid}").stat().st_uid).pw_name


def fifth_slot_wait(gpu, jobs, guard):
    """Gate just the extra concurrent run, including retries and scheduler restarts."""
    if gpu["index"] != guard["gpu"] or len(jobs) < guard["limit"]:
        return None
    ours = {job["pid"] for job in jobs.values()}
    try:
        for pid in set(gpu["pids"]) - ours:
            if gpu_owner(pid) == guard["user"]:
                return f"waiting_for_{guard['user']}_on_gpu{guard['gpu']}"
    except (OSError, KeyError):
        # Even a PID exiting between nvidia-smi and stat warrants a fresh snapshot.
        return "waiting_for_gpu_owner_check"
    return None


def dispatchable(states, snapshot, streaks, plan, elapsed):
    batch = Path(plan["batch_dir"])
    for seed, st in states.items():
        jobs, pending = st["active_jobs"], queue.unfinished(st)
        limit = min(st.get("parallel_limit", plan["concurrency_per_gpu"]), plan["concurrency_per_gpu"])
        if not pending or len(jobs) >= limit:
            continue
        lane = plan["seeds"][seed]
        gpu = snapshot.get(lane["gpu_uuid"])
        reason = None
        stage = "completed"
        rolling = lane["gpu"] in plan["idle_policy"]["rolling_gpus"]
        if not gpu or gpu["index"] != lane["gpu"]:
            reason = "waiting_for_assigned_gpu"
        elif not st.get("handoff_verified"):
            old_pids = sorted({j["pid"] for j in lane["parents"].values()} & set(gpu["pids"]))
            new_pids = sorted({j["pid"] for j in jobs.values()} & set(gpu["pids"]))
            if old_pids and new_pids and "overlap" not in st:
                st["overlap"] = dict(at=now(), pids_014=old_pids, pids_015=new_pids)
                print(f"{now()} GPU{lane['gpu']} seed{seed} overlap observed {st['overlap']}", flush=True)
            try:
                stage = handoff_stage(Path(plan["reference_batch"]), seed, lane,
                                      old_pids if rolling else None)
                if rolling and len(old_pids) + len(jobs) >= limit:
                    reason = "waiting_for_014_slot"
                elif not rolling and stage == "training":
                    reason = "waiting_for_014_final_validation"
                elif not rolling and stage == "testing" and (jobs or st["completed"] or st["failed"] or st.get("retries")):
                    reason = "waiting_for_014_final_tests"
                elif stage == "completed":
                    st["handoff_verified"] = now()
                    print(f"{now()} GPU{lane['gpu']} seed{seed} verified all 014 results", flush=True)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                reason = f"waiting_for_014_verification: {exc}"
        if not reason:
            reason = fifth_slot_wait(gpu, jobs, plan["idle_policy"]["fifth_slot_guard"])
        if not reason:
            if gpu["memory_free_mib"] < plan["idle_policy"]["min_launch_free_mib"]:
                reason = "waiting_for_free_memory"
            elif jobs and (elapsed.get(st["seed"], 0) < plan["launch_stagger_seconds"]
                           or not {j["pid"] for j in jobs.values()}.issubset(gpu["pids"])
                           or not all(profiled(batch, seed, name, j) for name, j in jobs.items())):
                reason = "waiting_for_startup"
        # Recheck VRAM on the next poll after the current workers have all
        # executed full-size forward/backward passes. Never count a stale sample.
        if reason:
            streaks.pop(seed, None)
        elif jobs:
            streaks[seed] = streaks.get(seed, 0) + 1
            if streaks[seed] < plan["idle_policy"]["stable_samples"]:
                reason = "checking_free_memory"
        if st.get("wait_reason") != reason:
            if reason:
                st["wait_reason"] = reason
                print(f"{now()} GPU{lane['gpu']} seed{seed} {reason}", flush=True)
            else:
                st.pop("wait_reason", None)
            queue.sync_state(batch, st)
        if not reason:
            if "handoff_started" not in st:
                st["handoff_started"] = dict(at=now(), during_014_test=stage == "testing",
                                             stage_014=stage, free_mib=gpu["memory_free_mib"])
            streaks.pop(seed, None)
            yield st, pending[0]


def run(batch, resume):
    with (batch / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(__file__).samefile(batch / "runtime/run_batch015_full.py"):
            raise ValueError("Run the frozen 015 launcher")
        # The original queue must never dispatch the separately locked add-on.
        plan = verify_base(batch)
        from scripts.verify_batch015 import verify as verify_data
        verify_data(batch)
        return queue.schedule(batch, plan, resume=resume, dispatch=dispatchable, report=summarize)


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
        for seed in GPUS:
            st = read(batch / f"seed{seed}/queue_status.json")
            states = [st]
            extra = batch / f"coded/seed{seed}/queue_status.json"
            if extra.exists():
                states.append(read(extra))
            active = [m for state in states for m in state["active_jobs"]]
            pending = [m for state in states for m in queue.unfinished(state)]
            print(f"GPU{st['gpu']} seed{seed} active={active} pending={pending} "
                  f"done={sum(len(s['completed']) for s in states)} failed={sum(len(s['failed']) for s in states)}")


if __name__ == "__main__":
    main()
