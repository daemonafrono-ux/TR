"""Batch 010: paired numeric-token expectation (A) and integer generation (C).

Prepare from 009's *executed* configurations and splits, then run the frozen
scheduler. Only the C-MAPSS output protocol changes. See README.md.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from batch010_report import summarize
from run_batch009_v2_equal_rel import BATCH as REFERENCE, METHODS_009, SEEDS, query_all_gpus, replace_gpu_flag
from run_data_v2_comparison import ROOT, TASKS, now, read, result_row, write
from trcore.config import parse_config
from trcore.data import digest

BATCH = ROOT / "save/010_DataV2_NoES100_EqualRel_AC_4seeds"
METHODS_010 = ("shared_private_grouped_uv", "lora1", "lora16")
MODES = {"A": "numeric_expectation", "C": "integer_text"}
CHANGED = {"output_mode", "name", "save_root", "split_manifest", "gpu"}


def paired_command(old_cmd, batch, seed, name, python):
    """Preserve all of the original flags including adapter-specific settings."""
    variant = name.split("__")[0]
    folder = batch / f"seed{seed}"
    cmd = [python, "-u", str(batch / "runtime/train.py"), *old_cmd[3:]]
    for flag, value in {
        "--name": name, "--output-mode": MODES[variant], "--gpu": "0",
        "--save-root": folder, "--split-manifest": folder / "validation_manifest.json",
    }.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return cmd


def check_config(cfg, ref, name, seed):
    variant, method = name.split("__")
    allowed = {k for k in CHANGED if k in ref}
    diffs = {k for k in ref.keys() | cfg.keys() if k not in ref or k not in cfg or ref[k] != cfg[k]}
    if diffs - allowed:
        raise ValueError(f"Protocol drift for {seed}/{name}: {sorted(diffs - allowed)}")
    if (ref["name"] != method or ref["output_mode"] != "hybrid"
            or cfg["name"] != name or cfg["output_mode"] != MODES[variant]
            or cfg["seed"] != int(seed) or cfg["split_seed"] != int(seed)
            or tuple(cfg["tasks"]) != TASKS or cfg["device"] != "cuda"
            or cfg["epochs"] != 100 or cfg["early_stopping"] or cfg["keep_checkpoints"] != 20
            or cfg["selection_mode"] != "equal_relative" or cfg["selection_rul_reference"] != 0.0):
        raise ValueError(f"Unexpected reference or output protocol for {seed}/{name}")


def prepare(batch=BATCH):
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info, numeric_rul_token_ids, NUMERIC_RUL_VALUES
    from transformers import T5Tokenizer
    import numpy as np

    batch = Path(batch).absolute()
    if batch.exists():
        raise FileExistsError(f"Batch already exists: {batch}")
    ref = read(REFERENCE / "group_config.json")
    results = read(REFERENCE / "summary.json")
    runs = {(str(row["seed"]), row["method"]): Path(row["run_dir"]) for row in results["runs"]}
    if (not results["complete"] or set(ref["methods"]) != set(METHODS_009)
            or set(runs) != {(str(seed), m) for seed in SEEDS for m in METHODS_009}):
        raise ValueError("Expected 24 completed runs from 009")
    python = str(Path(sys.executable).absolute())
    if dependency_info() != ref["library_versions"] or python != ref["python_executable"]:
        raise ValueError(f"Use the same environment as Batch 009: {ref['python_executable']}")
    for rel, sha in ref["runtime_sha256"].items():
        if rel in ("train.py", "evaluate.py", "requirements.txt") or rel.startswith("trcore/"):
            if rel not in {"trcore/data.py", "trcore/model.py", "trcore/config.py"} and digest(ROOT / rel) != sha:
                raise ValueError(f"Unexpected code change vs 009: {rel}")

    base_cfg, _ = parse_config(ref["seeds"]["7"]["commands"][METHODS_010[0]][3:])
    backbone = model_fingerprint(base_cfg)
    tok = T5Tokenizer.from_pretrained(base_cfg.model_path, local_files_only=True, legacy=True)
    ids = list(numeric_rul_token_ids(tok))
    data = Path(base_cfg.data_root) / "cmapss-v2"
    train_y = np.load(data / "y_train.npy").reshape(-1)
    test_y = np.load(data / "y_test.npy").reshape(-1)
    if not np.array_equal(np.unique(train_y), NUMERIC_RUL_VALUES):
        raise ValueError("C-MAPSS training labels do not match the 26 A candidates")
    labels = np.unique(np.concatenate([train_y, test_y]))
    if not np.equal(labels, np.round(labels)).all():
        raise ValueError("C requires integer C-MAPSS labels")
    strings = [str(int(y)) for y in labels]
    tokens = tok(strings)["input_ids"]
    if (max(map(len, tokens)) > base_cfg.target_length or
            tok.batch_decode(tokens, skip_special_tokens=True) != strings):
        raise ValueError("C integer labels cannot round-trip within target_length")

    methods = [f"{v}__{m}" for m in METHODS_010 for v in MODES]
    plan = {key: ref[key] for key in (
        "protocol", "early_stopping", "epochs", "keep_checkpoints", "selection_mode",
        "selection_rul_reference", "launch_cwd", "python_executable", "data_root",
        "tasks", "library_versions", "max_gpus", "concurrency_per_gpu", "launch_stagger_seconds",
        "idle_policy", "child_env", "gpu_sample_seconds",
    )}
    plan.update(batch_name=batch.name, created=now(), reference_batch=str(REFERENCE),
                methods=methods, base_methods=list(METHODS_010), output_modes=MODES, seeds={},
                numeric_rul_values=list(NUMERIC_RUL_VALUES), numeric_rul_token_ids=ids,
                backbone_sha256=backbone, integer_text_max_tokens=max(map(len, tokens)),
                allowed_config_differences=sorted(CHANGED), expected_runs=len(SEEDS) * len(methods),
                failure_policy="Retry one OOM at lower concurrency. Record other failures and continue.")
    runtime = batch / "runtime"
    batch.mkdir(parents=True)
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt", Path(__file__).name,
                     "run_batch009_v2_equal_rel.py", "run_batch008_v2_noes.py",
                     "run_data_v2_comparison.py", "batch010_report.py"):
        shutil.copy2(ROOT / filename, runtime / filename)
    plan["runtime_sha256"] = {
        p.relative_to(runtime).as_posix(): digest(p) for p in sorted(runtime.rglob("*")) if p.is_file()
    }
    checks = []
    for seed, lane in ref["seeds"].items():
        folder = batch / f"seed{seed}"
        folder.mkdir()
        manifest = folder / "validation_manifest.json"
        shutil.copy2(REFERENCE / folder.name / manifest.name, manifest)
        if digest(manifest) != lane["split_sha256"]:
            raise ValueError(f"009 split checksum mismatch: {seed}")
        split = read(manifest)["tasks"]["cmapss-v2"]
        if not np.array_equal(np.unique(train_y[split["train_indices"]]), NUMERIC_RUL_VALUES):
            raise ValueError(f"Unexpected 009 train grid for seed {seed}")
        order = list(methods)
        commands = {}
        for name in order:
            method = name.split("__")[1]
            run_dir = runs[seed, method]
            if read(run_dir / "backbone_sha256.json") != backbone:
                raise ValueError(f"Backbone changed for {seed}/{method}")
            if digest(run_dir / "validation_manifest.json") != lane["split_sha256"]:
                raise ValueError(f"Split differs from actual run for {seed}/{method}")
            cmd = paired_command(lane["commands"][method], batch, seed, name, python)
            commands[name] = cmd
            checks.append((cmd, run_dir, name, seed))
        plan["seeds"][seed] = dict(order=order, commands=commands, split_sha256=lane["split_sha256"])
        write(folder / "queue_status.json", dict(status="prepared", seed=int(seed), order=order,
              completed=[], failed=[], active_jobs={}, gpu=None, updated=now()))

    def dry_run(item):
        cmd, ref_run, name, seed = item
        out = subprocess.check_output([*cmd, "--dry-run"], cwd=ROOT, text=True,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})
        cfg, _ = json.JSONDecoder().raw_decode(out)
        check_config(cfg, read(ref_run / "config.json"), name, seed)
        return dict(seed=int(seed), name=name, reference_run=str(ref_run), config=cfg)

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = []
        for i, data in enumerate(pool.map(dry_run, checks), 1):
            verified.append(data)
            if i % len(methods) == 0:
                print(f"{i}/{len(checks)} frozen CLI dry runs verified against 009", flush=True)
    write(batch / "protocol_checks.json", verified)
    plan["protocol_checks_sha256"] = digest(batch / "protocol_checks.json")
    write(batch / "group_config.json", plan)
    write(batch / "group_config.sha256.json", {"sha256": digest(batch / "group_config.json")})
    summarize(batch)
    print(f"Prepared {len(checks)} runs in {batch}", flush=True)
    return plan


def verify(batch):
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("Batch 010 plan changed")
    plan = read(batch / "group_config.json")
    if digest(batch / "protocol_checks.json") != plan["protocol_checks_sha256"]:
        raise ValueError("Dry-run verification changed")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha:
            raise ValueError(f"Frozen runtime changed: {rel}")
    names = [f"{variant}__{method}" for method in METHODS_010 for variant in MODES]
    if (plan["methods"] != names or set(plan["seeds"]) != set(map(str, SEEDS))
            or plan["expected_runs"] != len(names) * len(SEEDS)):
        raise ValueError("Unexpected Batch 010 methods or seeds")
    for seed, lane in plan["seeds"].items():
        if lane["order"] != names or set(lane["commands"]) != set(names):
            raise ValueError(f"Unexpected Batch 010 queue for seed {seed}")
        if digest(batch / f"seed{seed}/validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"Prepared split changed: {seed}")
    if not (1 <= plan["max_gpus"] <= 4 and 1 <= plan["concurrency_per_gpu"] <= 3):
        raise ValueError("Invalid concurrency limits")
    return plan


def gpu_snapshot():
    """A GPU with even a small existing compute process is not idle."""
    gpus = query_all_gpus()
    procs = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    owners = {}
    for line in procs.splitlines():
        if line.strip():
            uuid, pid = line.split(",")
            owners.setdefault(uuid.strip(), []).append(int(pid))
    return {g["uuid"]: dict(g, pids=owners.get(g["uuid"], [])) for g in gpus}


def idle(gpu, policy):
    return (not gpu["pids"] and gpu["memory_used_mib"] <= policy["max_used_mib"]
            and gpu["memory_free_mib"] >= policy["min_free_mib"] and gpu["util_pct"] <= policy["max_util_pct"])


def unfinished(state):
    seen = set(state["active_jobs"]) | {j["method"] for j in state["completed"] + state["failed"]}
    return [name for name in state["order"] if name not in seen]


def dispatchable(states, snapshot, streaks, plan, elapsed):
    """Assign one seed per idle card and yield at most one new job per GPU per poll."""
    policy = plan["idle_policy"]
    claimed = {st["gpu_uuid"] for st in states.values() if st["active_jobs"]}
    waiting = [st for st in states.values() if not st["active_jobs"] and unfinished(st)]
    for uuid in list(streaks):
        if uuid not in snapshot:
            streaks.pop(uuid)
    for uuid, gpu in snapshot.items():
        if uuid in claimed or not idle(gpu, policy):
            streaks[uuid] = 0
            continue
        streaks[uuid] = streaks.get(uuid, 0) + 1
        if waiting and len(claimed) < plan["max_gpus"] and streaks[uuid] >= policy["stable_samples"]:
            # Keep all of a seed's runs on one physical card, even across a retry.
            state = next((st for st in waiting if st.get("gpu_uuid") == uuid), None)
            if state is None:
                state = next((st for st in waiting if not st.get("gpu_uuid")), None)
            if state is None:
                continue
            waiting.remove(state)
            state.update(gpu=gpu["index"], gpu_uuid=uuid)
            claimed.add(uuid)
            streaks[uuid] = 0
            yield state, unfinished(state)[0]
    for st in states.values():
        jobs = st["active_jobs"]
        if not jobs or len(jobs) >= st.get("parallel_limit", plan["concurrency_per_gpu"]):
            continue
        gpu = snapshot.get(st["gpu_uuid"])
        if (not gpu or elapsed.get(st["seed"], 0) < plan["launch_stagger_seconds"]
                or gpu["memory_free_mib"] < policy["min_launch_free_mib"]):
            continue
        # An outside job joined or a child is still initializing. Wait for a clean sample.
        if set(gpu["pids"]) != {j["pid"] for j in jobs.values()}:
            continue
        pending = unfinished(st)
        if pending:
            yield st, pending[0]


def sync_state(batch, st):
    jobs = st["active_jobs"]
    if jobs:
        status = "running_parallel" if len(jobs) > 1 else "running"
    elif unfinished(st):
        status = st.get("wait_reason", "waiting_for_idle_gpu")
    else:
        status = "completed_with_failures" if st["failed"] else "completed"
    st.update(status=status, method=",".join(jobs) or None, updated=now(),
              training_pid=next(iter(jobs.values()))["pid"] if jobs else None)
    write(batch / f"seed{st['seed']}/queue_status.json", st)


def launch(batch, plan, state, name):
    seed, uuid = state["seed"], state["gpu_uuid"]
    cmd = replace_gpu_flag(plan["seeds"][str(seed)]["commands"][name], uuid)
    log = batch / f"seed{seed}/{name}.launch.log"
    env = dict(os.environ, **plan["child_env"])
    with log.open("a", encoding="utf-8") as stream:
        print(f"{now()} Starting {name} on {uuid}", file=stream, flush=True)
        proc = subprocess.Popen(cmd, cwd=plan["launch_cwd"], env=env, stdout=stream, stderr=subprocess.STDOUT)
    state["active_jobs"][name] = dict(pid=proc.pid, started=now(), gpu=state["gpu"], gpu_uuid=uuid,
                                      log_path=str(log), gpu_query_errors=0)
    sync_state(batch, state)
    print(f"{now()} GPU{state['gpu']} seed{seed} started {name}, pid={proc.pid}", flush=True)
    return proc


def finish(batch, plan, st, name, returncode):
    seed = st["seed"]
    job = st["active_jobs"].pop(name)
    job.update(method=name, ended=now(), returncode=returncode)
    # An appended queue may keep its own state while writing runs into the
    # original batch's seed directories.
    root = Path(plan.get("result_root", batch))
    dirs = (root / f"seed{seed}").glob(f"[0-9]*_{name}_seed{seed}_*")
    last = max(dirs, key=lambda d: int(d.name.split("_", 1)[0]), default=None)
    try:
        if last is None or returncode not in (0, None):
            raise ValueError(f"Training exited with code {returncode}")
        final = read(last / "experiment_summary.json")
        if final["status"] != "completed" or final["epochs_completed"] != plan["epochs"]:
            raise ValueError("Incomplete training")
        result_row(last, seed, name, job["gpu"])
        job.update(run_dir=str(last), returncode=0)
        st["completed"].append(job)
        print(f"{now()} seed{seed} completed {name}", flush=True)
    except Exception as exc:
        job["error"] = str(exc)
        failure = last / "failure.json" if last else None
        if failure and failure.is_file():
            job["error"] = str(read(failure))
        attempts = st.setdefault("retries", [])
        if "out of memory" in job["error"].lower() and not any(j["method"] == name for j in attempts):
            st["parallel_limit"] = max(1, st.get("parallel_limit", plan["concurrency_per_gpu"]) - 1)
            attempts.append(job)
            print(f"{now()} seed{seed} OOM retry queued for {name}, limit={st['parallel_limit']}", flush=True)
        else:
            st["failed"].append(job)
            print(f"{now()} seed{seed} FAILED {name}: {job['error']}", flush=True)
    sync_state(batch, st)


def live_job(batch, pid, trainer=None):
    """Check identity as well as PID before adopting a child after a restart."""
    try:
        path = trainer or batch / "runtime/train.py"
        return os.fsencode(path) in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False


def schedule(batch, plan, resume=False, *, dispatch=dispatchable, report=summarize, wait=None,
             snapshot_fn=None):
    states = {seed: read(batch / f"seed{seed}/queue_status.json") for seed in plan["seeds"]}
    children, last_launch, streaks = {}, {}, {}
    for seed, st in states.items():
        if st["order"] != plan["seeds"][seed]["order"]:
            raise ValueError(f"Stale {batch.name} queue for seed {seed}")
        if st["status"] != "prepared" and not resume:
            raise RuntimeError(f"seed{seed} already dispatched. Use --resume to continue.")
        if resume and st["failed"]:
            st.setdefault("previous_failures", []).extend(st["failed"])
            st["failed"] = []
        for name, job in list(st["active_jobs"].items()):
            if live_job(batch, job["pid"], plan.get("trainer")):
                last_launch[st["seed"]] = time.monotonic()
            else:
                finish(batch, plan, st, name, None)
        sync_state(batch, st)

    policy = plan["idle_policy"]
    print(f"{now()} {batch.name} scheduler pid={os.getpid()} seeds={list(states)} max_gpus={plan['max_gpus']} "
          f"concurrency_per_gpu={plan['concurrency_per_gpu']} idle_policy={policy}", flush=True)
    next_log = 0
    while any(st["active_jobs"] or unfinished(st) for st in states.values()):
        changed = False
        for st in states.values():
            for name, job in list(st["active_jobs"].items()):
                proc = children.get(job["pid"])
                code = proc.poll() if proc is not None else None
                if code is None and (proc is not None or live_job(batch, job["pid"], plan.get("trainer"))):
                    continue
                children.pop(job["pid"], None)
                finish(batch, plan, st, name, code)
                changed = True
        if changed:
            report(batch)
        try:
            snapshot = (snapshot_fn or gpu_snapshot)()
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            streaks.clear()
            for st in states.values():
                for job in st["active_jobs"].values():
                    job["gpu_query_errors"] += 1
            print(f"{now()} GPU query failed, will retry: {exc}", flush=True)
            time.sleep(policy["poll_seconds"])
            continue
        t = time.monotonic()
        elapsed = {seed: t - stamp for seed, stamp in last_launch.items()}
        launches = list(dispatch(states, snapshot, streaks, plan, elapsed))
        for st, name in launches:
            proc = launch(batch, plan, st, name)
            children[proc.pid] = proc
            last_launch[st["seed"]] = time.monotonic()
        for st in states.values():
            if st["active_jobs"]:
                st["gpu_observation"] = snapshot.get(st["gpu_uuid"])
                sync_state(batch, st)
        waiting = [st["seed"] for st in states.values() if not st["active_jobs"] and unfinished(st)]
        active = {st["gpu"]: st["seed"] for st in states.values() if st["active_jobs"]}
        write(batch / "scheduler.json", dict(updated=now(), pid=os.getpid(), waiting=waiting,
              active=active, idle_streaks=streaks, gpus=list(snapshot.values()), status="running"))
        if t >= next_log or launches or changed:
            usage = " ".join(f"G{g['index']}={g['memory_used_mib']}MiB/{g['util_pct']}%" for g in snapshot.values())
            print(f"{now()} waiting={waiting} active={active} {usage}", flush=True)
            next_log = t + 300
        if waiting or active:
            if wait is None:
                time.sleep(policy["poll_seconds"])
            else:
                wait(states, plan, policy["poll_seconds"])

    result = report(batch)
    status = "completed" if result["complete"] else "completed_with_failures"
    write(batch / "scheduler.json", dict(updated=now(), pid=os.getpid(), status=status, waiting=[], active={}))
    print(f"{now()} {status}: {result['completed_runs']}/{result['expected_runs']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "status", "summarize"))
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "run":
        with (batch / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = schedule(batch, verify(batch), args.resume)
            if not result["complete"]:
                raise SystemExit(2)
    elif args.action == "summarize":
        summarize(batch)
        print((batch / "comparison.md").read_text())
    else:
        if (batch / "scheduler.json").is_file():
            s = read(batch / "scheduler.json")
            print(f"Scheduler {s['status']}, PID {s['pid']}, last update {s['updated']}")
        for seed in read(batch / "group_config.json")["seeds"]:
            st = read(batch / f"seed{seed}/queue_status.json")
            gpu = st["gpu"] if st["gpu"] is not None else "-"
            print(f"seed{seed} GPU{gpu} {st['status']} {len(st['completed'])}/{len(st['order'])} "
                  f"completed, {len(st['failed'])} failed, active={list(st['active_jobs'])}")


if __name__ == "__main__":
    main()
