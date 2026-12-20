"""Prepare and run 014 on the same four GPUs after each 013 seed finishes."""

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

from batch014_report import summarize
import run_batch010_v2_outputs as queue
from run_data_v2_comparison import ROOT, now, read, write
from trcore.config import V4_TASKS, parse_config
from trcore.data import TaskBatchSampler, build_manifest, digest, validate_manifest

BATCH = ROOT / "save/014_DataV4_NoES100_EqualRel_A_4seeds"
REFERENCE = ROOT / "save/013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds"
DATA = ROOT / "data/data_processed_v4"
METHODS = ("A__shared_private_grouped_uv", "A__lora1", "A__lora16")
GPUS = {"7": 3, "2025": 4, "3407": 5, "42": 6}
EPOCHS = 100


def command(old, batch, seed, data, uuid):
    cmd = list(old)
    cmd[2] = str(batch / "runtime/train.py")
    pos = cmd.index("--tasks") + 1
    if cmd[pos:pos+3] != ["cwru-v2", "cmapss-full", "tep"]:
        raise ValueError("Unexpected 013 tasks")
    cmd[pos:pos+3] = V4_TASKS
    pos = cmd.index("--interim-test-epoch")
    del cmd[pos:pos+2]
    folder = batch / f"seed{seed}"
    for flag, value in {"--epochs": EPOCHS, "--gpu": uuid, "--save-root": folder,
                        "--split-manifest": folder / "validation_manifest.json", "--data-root": data}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return cmd


def check_config(cfg, old, batch, seed, name):
    folder = batch / f"seed{seed}"
    if (old["name"] != name or old["seed"] != int(seed) or old["split_seed"] != int(seed)
            or old["epochs"] != 150 or old["interim_test_epoch"] != 100 or old["early_stopping"]
            or old["output_mode"] != "numeric_expectation" or old["selection_mode"] != "equal_relative"
            or old["sampling"] != "softmax_size" or old["teacher"]):
        raise ValueError(f"Unexpected reference {seed}/{name}")
    expected = dict(old, tasks=list(V4_TASKS), data_root=str(DATA), save_root=str(folder),
                    split_manifest=str(folder / "validation_manifest.json"), epochs=EPOCHS)
    del expected["interim_test_epoch"]
    if cfg != expected:
        changed = sorted(k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k))
        raise ValueError(f"014 protocol drift for {seed}/{name}: {changed}")


def freeze(stage, ref):
    # Keep the exact trained model, adapters, optimizer, metrics and queue from 013.
    source = REFERENCE / "runtime"
    files = {rel: source / rel for rel in ref["runtime_sha256"]
             if rel.startswith("trcore/") or rel in {
                 "train.py", "evaluate.py", "requirements.txt", "run_batch010_v2_outputs.py",
                 "run_batch008_v2_noes.py", "run_batch009_v2_equal_rel.py",
                 "run_data_v2_comparison.py", "batch010_report.py"}}
    for rel, path in files.items():
        if digest(path) != ref["runtime_sha256"][rel]:
            raise ValueError(f"013 runtime changed: {rel}")
    for rel in ("trcore/config.py", "trcore/data.py", "run_batch014_v4.py", "batch014_report.py",
                "scripts/data-v4/smoke_014.py", "scripts/data-v4/README.md"):
        files[rel] = ROOT / rel
    files["README.md"] = ROOT / "scripts/data-v4/README.md"
    for version in (2, 3, 4):
        for path in (ROOT / f"scripts/data-v{version}").glob("*.py"):
            files[str(path.relative_to(ROOT))] = path
    hashes = {}
    for rel, path in files.items():
        target = stage / "runtime" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[rel] = digest(target)
    return hashes


def reference_runs(seed):
    folder = REFERENCE / f"seed{seed}"
    state = read(folder / "queue_status.json")
    if state["seed"] != int(seed) or state["gpu"] != GPUS[seed] or state["order"] != list(METHODS):
        raise ValueError(f"013 GPU mapping changed for seed {seed}")
    jobs = {j["method"]: j for j in state["completed"] + state["failed"]}
    jobs.update(state["active_jobs"])
    runs = {}
    for name in METHODS:
        job = jobs[name]
        run, = [p for p in folder.glob(f"[0-9]*_{name}_seed{seed}_*")
                if (p / "device.json").is_file() and read(p / "device.json")["pid"] == job["pid"]]
        if read(run / "device.json")["CUDA_VISIBLE_DEVICES"] != state["gpu_uuid"]:
            raise ValueError("013 GPU UUID changed")
        runs[name] = dict(pid=job["pid"], run=str(run))
    return state["gpu_uuid"], runs


def prepare(batch):
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(batch)
    ref = read(REFERENCE / "group_config.json")
    cfg, _ = parse_config(ref["seeds"]["42"]["commands"][METHODS[0]][3:])
    if (digest(REFERENCE / "group_config.json") != read(REFERENCE / "group_config.sha256.json")["sha256"]
            or str(Path(sys.executable).absolute()) != ref["python_executable"]
            or dependency_info() != ref["library_versions"] or model_fingerprint(cfg) != ref["backbone_sha256"]
            or ref["methods"] != list(METHODS) or set(ref["seeds"]) != set(GPUS)):
        raise ValueError("013 reference, T5 or environment changed")
    plan = {key: ref[key] for key in (
        "protocol", "early_stopping", "keep_checkpoints", "selection_mode", "selection_rul_reference",
        "backbone_sha256", "library_versions", "numeric_rul_values", "numeric_rul_token_ids",
        "python_executable", "launch_cwd", "child_env", "max_gpus", "concurrency_per_gpu",
        "launch_stagger_seconds", "failure_policy", "methods", "output_modes", "expected_runs")}
    plan.update(batch_name=batch.name, batch_dir=str(batch), created=now(), epochs=EPOCHS,
                tasks=list(V4_TASKS), reference_batch=str(REFERENCE), data_root=str(DATA), seeds={},
                reference_sha256=digest(REFERENCE / "group_config.json"),
                idle_policy=dict(poll_seconds=10, min_launch_free_mib=30720,
                                 handoff="same physical GPU after the three 013 runs of this seed"),
                test_sizes={"cwru-v4": 3611, "cmapss-v4": 248, "tep-v4": 42000})
    with TemporaryDirectory(dir=batch.parent, prefix=".batch014-") as tmp:
        stage = Path(tmp) / batch.name
        plan["runtime_sha256"] = freeze(stage, ref)
        for task in V4_TASKS:
            shutil.copy2(DATA / task / "summary.json", stage / f"{task}_summary.json")
        checks = []
        for seed, gpu in GPUS.items():
            uuid, parents = reference_runs(seed)
            folder = stage / f"seed{seed}"
            folder.mkdir()
            manifest = folder / "validation_manifest.json"
            split = build_manifest(DATA, V4_TASKS, cfg.validation_ratio, int(seed))
            write(manifest, split)
            sizes = {t: entry["train_size"] for t, entry in split["tasks"].items()}
            if {t: e["test_size"] for t, e in split["tasks"].items()} != plan["test_sizes"]:
                raise ValueError("Unexpected test size")
            sampler = TaskBatchSampler(list(sizes.values()), cfg.batch_size, int(seed), cfg.sampling)
            commands = {}
            for name, parent in parents.items():
                run = Path(parent["run"])
                if (digest(run / "validation_manifest.json") != ref["seeds"][seed]["split_sha256"]
                        or read(run / "backbone_sha256.json") != plan["backbone_sha256"]):
                    raise ValueError(f"Inconsistent 013 reference {run}")
                commands[name] = command(ref["seeds"][seed]["commands"][name], batch, seed, DATA, uuid)
                checks.append((seed, name, commands[name], run))
            plan["seeds"][seed] = dict(gpu=gpu, gpu_uuid=uuid, parents=parents, order=list(METHODS),
                commands=commands, split_sha256=digest(manifest), steps_per_epoch=len(sampler),
                train_sizes=sizes, task_probabilities=dict(zip(V4_TASKS, sampler.probabilities.tolist())))
            write(folder / "queue_status.json", dict(seed=int(seed), status="prepared", order=list(METHODS),
                  gpu=gpu, gpu_uuid=uuid, active_jobs={}, completed=[], failed=[], updated=now()))
            print(f"GPU{gpu} seed{seed} train={sizes} steps/epoch={len(sampler)}", flush=True)

        def dry_run(item):
            seed, name, cmd, run = item
            dry = [*cmd[:2], str(stage / "runtime/train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, text=True, cwd=ref["launch_cwd"],
                                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                                               "PYTHONDONTWRITEBYTECODE": "1"})
            actual = json.JSONDecoder().raw_decode(out)[0]
            check_config(actual, read(run / "config.json"), batch, seed, name)
            return dict(seed=int(seed), name=name, reference_run=str(run), config=actual)

        with ThreadPoolExecutor(max_workers=4) as pool:
            write(stage / "protocol_checks.json", list(pool.map(dry_run, checks)))
        plan["protocol_checks_sha256"] = digest(stage / "protocol_checks.json")
        write(stage / "group_config.json", plan)
        write(stage / "group_config.sha256.json", {"sha256": digest(stage / "group_config.json")})
        stage.rename(batch)
    verify(batch)
    summarize(batch)
    print(f"Checked all {len(checks)} commands in {batch}")


def verify(batch):
    """Check the immutable inputs, including the exact four precomputed folds."""
    plan = read(batch / "group_config.json")
    ref = Path(plan["reference_batch"])
    if (digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]
            or plan["batch_dir"] != str(batch) or plan["tasks"] != list(V4_TASKS)
            or plan["methods"] != list(METHODS) or set(plan["seeds"]) != set(GPUS)
            or plan["expected_runs"] != 12 or plan["epochs"] != EPOCHS
            or plan["max_gpus"] != 4 or plan["concurrency_per_gpu"] != 3
            or digest(ref / "group_config.json") != plan["reference_sha256"]
            or digest(batch / "protocol_checks.json") != plan["protocol_checks_sha256"]):
        raise ValueError("Invalid 014 plan or protocol")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha:
            raise ValueError(f"Frozen file changed: {rel}")
    original = read(ref / "group_config.json")
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        st = read(folder / "queue_status.json")
        cmds = {m: command(original["seeds"][seed]["commands"][m], batch, seed, plan["data_root"],
                           lane["gpu_uuid"]) for m in METHODS}
        manifest = folder / "validation_manifest.json"
        if (st["seed"] != int(seed) or st["order"] != lane["order"] or lane["order"] != list(METHODS)
                or st["gpu"] != GPUS[seed] or st["gpu"] != lane["gpu"] or st["gpu_uuid"] != lane["gpu_uuid"]
                or cmds != lane["commands"] or digest(manifest) != lane["split_sha256"]):
            raise ValueError(f"014 queue mismatch for seed {seed}")
        validate_manifest(read(manifest), build_manifest(plan["data_root"], V4_TASKS, 0.2, int(seed)))
    return plan


def check_parent(ref, seed, name, parent, job):
    """Accept verified controlled stops only after the 100-epoch test is durable."""
    pid, run = parent["pid"], Path(parent["run"])
    if job["pid"] != pid or read(run / "device.json")["pid"] != pid:
        raise ValueError(f"Unexpected 013 process for {name}")
    def check_test(folder, epochs):
        progress = read(folder / "progress.json")
        test = read(folder / "test_metrics.json")
        if (progress["status"] != "completed" or progress["epochs_completed"] != epochs
                or progress["best"] != test["checkpoint"] or set(test["tasks"]) != {"cwru-v2", "cmapss-full", "tep"}):
            raise ValueError(f"Incomplete 013 test in {folder}")
        return test["checkpoint"]["file"]
    checkpoint = check_test(run / "at_100", 100)
    if job["returncode"] == 0:
        check_test(run, 150)
    elif seed != "42" and job["returncode"] == -15:
        stop = read(ref / f"epoch_limits/{pid}.json")
        result = run / "at_100"
        if (stop["state"] != "stopped_after_test" or stop["pid"] != pid or stop["seed"] != int(seed)
                or stop["method"] != name or stop["result"] != str(result)
                or stop["test_sha256"] != digest(result / "test_metrics.json")
                or stop["checkpoint_sha256"] != digest(result / "checkpoints" / checkpoint)):
            raise ValueError(f"Unverified 013 stop for {name}")
    else:
        raise ValueError(f"Unexpected 013 exit for {name}")


def parent_ready(ref, seed, lane, gpu):
    previous = read(ref / f"seed{seed}/queue_status.json")
    if (previous["gpu_uuid"] != lane["gpu_uuid"] or previous["gpu"] != lane["gpu"]
            or previous["seed"] != int(seed)):
        raise ValueError("013 seed or GPU changed")
    if previous["active_jobs"] or any(p["pid"] in gpu["pids"] for p in lane["parents"].values()):
        return False
    done = {j["method"]: j for j in previous["completed"] + previous["failed"]}
    if set(done) != set(METHODS):
        return False
    for name, parent in lane["parents"].items():
        check_parent(ref, seed, name, parent, done[name])
    return True


def dispatchable(states, snapshot, streaks, plan, elapsed):
    """One lane per original GPU. Never disturb another job or move the seed."""
    batch = Path(plan["batch_dir"])
    for seed, st in states.items():
        jobs, pending = st["active_jobs"], queue.unfinished(st)
        if not pending or len(jobs) >= st.get("parallel_limit", plan["concurrency_per_gpu"]):
            continue
        lane = plan["seeds"][seed]
        gpu = snapshot.get(lane["gpu_uuid"])
        reason = None
        if not gpu or gpu["index"] != lane["gpu"]:
            reason = "waiting_for_assigned_gpu"
        elif not st.get("handoff_verified"):
            try:
                if parent_ready(Path(plan["reference_batch"]), seed, lane, gpu):
                    st["handoff_verified"] = now()
                    print(f"{now()} GPU{lane['gpu']} seed{seed} verified 013 results", flush=True)
                else:
                    reason = "waiting_for_013"
            except (OSError, ValueError, KeyError) as exc:
                reason = f"waiting_for_013_verification: {exc}"
        if not reason:
            if gpu["memory_free_mib"] < plan["idle_policy"]["min_launch_free_mib"]:
                reason = "waiting_for_free_memory"
            elif jobs and (elapsed.get(st["seed"], 0) < plan["launch_stagger_seconds"]
                           or not {j["pid"] for j in jobs.values()}.issubset(gpu["pids"])):
                reason = "waiting_for_startup"
        if st.get("wait_reason") != reason:
            if reason:
                st["wait_reason"] = reason
                print(f"{now()} GPU{lane['gpu']} seed{seed} {reason}", flush=True)
            else:
                st.pop("wait_reason", None)
            queue.sync_state(batch, st)
        if not reason:
            yield st, pending[0]


def run(batch, resume):
    with (batch / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = verify(batch)
        if not Path(__file__).samefile(batch / "runtime/run_batch014_v4.py"):
            raise ValueError("Use the frozen launcher to run this batch")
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
            print(f"GPU{st['gpu']} seed{seed} {st['status']} active={list(st['active_jobs'])} "
                  f"done={len(st['completed'])} failed={len(st['failed'])}")


if __name__ == "__main__":
    main()
