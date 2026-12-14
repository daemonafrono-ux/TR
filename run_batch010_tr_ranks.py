"""Append A-only TR ranks 2 and 1 to each live Batch 010 seed queue."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from batch010_adapters_report import summarize
import run_batch010_v2_outputs as original
from run_data_v2_comparison import ROOT, now, read, write
from trcore.config import parse_config
from trcore.data import digest

BATCH = original.BATCH / "A_TR_ranks"
BASE = "A__shared_private_grouped_uv"
RANKS = {f"{BASE}_r{r}": r for r in (2, 1)}


def rank_command(template, batch, seed, name, uuid):
    """Keep the actual 010 split path and remove both inherited --tr-rank flags."""
    cmd = list(template)
    cmd[2] = str(batch / "runtime/train.py")
    while "--tr-rank" in cmd:
        pos = cmd.index("--tr-rank")
        del cmd[pos:pos + 2]
    cmd.extend(["--tr-rank", str(RANKS[name])])
    for flag, value in {"--name": name, "--gpu": uuid, "--save-root": batch / f"seed{seed}"}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return cmd


def check_config(cfg, ref, batch, seed, name):
    expected = dict(ref, name=name, save_root=str(batch / f"seed{seed}"), tr_rank=RANKS[name])
    fixed = dict(name=BASE, seed=int(seed), split_seed=int(seed), tr_rank=4, method="matrix_tr",
                 sharing="ffn_cross", compute="grouped_uv", layer_routing="shared_private",
                 output_mode="numeric_expectation", epochs=100, early_stopping=False,
                 selection_mode="equal_relative")
    if any(ref[k] != v for k, v in fixed.items()):
        raise ValueError(f"Unexpected 010 reference for seed {seed}")
    if cfg != expected:
        diff = [k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k)]
        raise ValueError(f"Protocol drift for {seed}/{name}: {diff}")


def prepare(batch):
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(f"Batch already exists: {batch}")
    ref = original.verify(batch.parent)
    if (str(Path(sys.executable).absolute()) != ref["python_executable"]
            or dependency_info() != ref["library_versions"]):
        raise ValueError("Use the original Batch 010 Python environment")
    base, _ = parse_config(ref["seeds"]["7"]["commands"][BASE][3:])
    if model_fingerprint(base) != ref["backbone_sha256"]:
        raise ValueError("Backbone changed since Batch 010")
    plan = {key: ref[key] for key in (
        "protocol", "epochs", "early_stopping", "keep_checkpoints", "selection_mode",
        "selection_rul_reference", "tasks", "data_root", "backbone_sha256", "library_versions",
        "numeric_rul_values", "numeric_rul_token_ids", "python_executable", "launch_cwd",
        "child_env", "max_gpus", "concurrency_per_gpu", "idle_policy", "launch_stagger_seconds",
        "failure_policy", "gpu_sample_seconds")}
    plan.update(batch_name=batch.name, reference_batch=str(batch.parent), created=now(),
                reference_sha256=digest(batch.parent / "group_config.json"), reference_method=BASE,
                output_modes={"A": "numeric_expectation"}, methods=list(RANKS), ranks=RANKS,
                expected_runs=len(ref["seeds"]) * len(RANKS), seeds={})
    # The parent scheduler keeps its original in-memory plan. Never write to its files.
    checks = []
    for seed, lane in ref["seeds"].items():
        src = batch.parent / f"seed{seed}"
        st = read(src / "queue_status.json")
        if not st.get("gpu_uuid") or st["order"] != lane["order"]:
            raise ValueError(f"Missing GPU assignment or unexpected queue for seed {seed}")
        run = max(src.glob(f"[0-9]*_{BASE}_seed{seed}_*"), key=lambda d: int(d.name.split("_", 1)[0]))
        cfg4 = read(run / "config.json")
        if (cfg4["gpu"] != st["gpu_uuid"] or read(run / "backbone_sha256.json") != ref["backbone_sha256"]
                or digest(run / "validation_manifest.json") != lane["split_sha256"]):
            raise ValueError(f"GPU, model or split changed for seed {seed}")
        commands = {}
        for name in RANKS:
            cmd = rank_command(lane["commands"][BASE], batch, seed, name, st["gpu_uuid"])
            # Run the same frozen train.py before creating the supplemental directory.
            dry = [*cmd[:2], lane["commands"][BASE][2], *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, text=True, cwd=plan["launch_cwd"],
                                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            cfg, _ = json.JSONDecoder().raw_decode(out)
            check_config(cfg, cfg4, batch, seed, name)
            checks.append(dict(seed=int(seed), name=name, reference_run=str(run), config=cfg))
            commands[name] = cmd
        plan["seeds"][seed] = dict(gpu=st["gpu"], gpu_uuid=st["gpu_uuid"], commands=commands,
                                   order=list(RANKS), after=lane["order"], split_sha256=lane["split_sha256"])
    if len({lane["gpu_uuid"] for lane in plan["seeds"].values()}) != len(ref["seeds"]):
        raise ValueError("Expected a distinct physical GPU per seed")
    batch.mkdir()
    runtime = batch / "runtime"
    shutil.copytree(batch.parent / "runtime", runtime, ignore=shutil.ignore_patterns("__pycache__"))
    for filename in (Path(__file__).name, "run_batch010_v2_outputs.py", "batch010_adapters_report.py"):
        shutil.copy2(ROOT / filename, runtime / filename)
    plan["runtime_sha256"] = {p.relative_to(runtime).as_posix(): digest(p)
                              for p in sorted(runtime.rglob("*")) if p.is_file()}
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        folder.mkdir()
        write(folder / "queue_status.json", dict(seed=int(seed), status="prepared", order=lane["order"],
              gpu=lane["gpu"], gpu_uuid=lane["gpu_uuid"], active_jobs={}, completed=[], failed=[], updated=now()))
    write(batch / "protocol_checks.json", checks)
    plan["protocol_checks_sha256"] = digest(batch / "protocol_checks.json")
    write(batch / "group_config.json", plan)
    write(batch / "group_config.sha256.json", {"sha256": digest(batch / "group_config.json")})
    verify(batch)
    summarize(batch)
    print(f"Verified {len(checks)} A-only TR rank runs in {batch}")


def verify(batch):
    ref = original.verify(batch.parent)
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("Rank plan changed")
    plan = read(batch / "group_config.json")
    if (plan["reference_sha256"] != digest(batch.parent / "group_config.json")
            or plan["reference_batch"] != str(batch.parent)
            or plan["protocol_checks_sha256"] != digest(batch / "protocol_checks.json")
            or set(plan["seeds"]) != set(ref["seeds"]) or plan["ranks"] != RANKS):
        raise ValueError("Unexpected rank plan or reference")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha:
            raise ValueError(f"Frozen rank runtime changed: {rel}")
        if rel != "run_batch010_v2_outputs.py" and ref["runtime_sha256"].get(rel, sha) != sha:
            raise ValueError(f"Runtime drift vs 010: {rel}")
    return plan


def eligible(states, parents, snapshot, streaks, plan, elapsed, timestamp):
    """Count both queues for GPU safety, but dispatch only supplemental jobs."""
    views, ages = {}, {}
    for seed, st in states.items():
        old = parents[seed]
        lane = plan["seeds"][seed]
        if (st["gpu_uuid"] != lane["gpu_uuid"] or old["gpu_uuid"] != lane["gpu_uuid"]
                or old["order"] != lane["after"] or st["order"] != list(RANKS)):
            raise ValueError(f"Changed queue or GPU for seed {seed}")
        # Existing jobs, including a pending OOM retry, have priority on this GPU.
        if original.unfinished(old):
            continue
        jobs = {**old["active_jobs"], **st["active_jobs"]}
        limit = min(q.get("parallel_limit", plan["concurrency_per_gpu"]) for q in (st, old))
        views[seed] = dict(st, active_jobs=jobs, parallel_limit=limit)
        ages[st["seed"]] = min([elapsed.get(st["seed"], float("inf"))] +
                                [timestamp - datetime.fromisoformat(j["started"]).timestamp() for j in jobs.values()])
    for view, name in original.dispatchable(views, snapshot, streaks, plan, ages):
        st = states[str(view["seed"])]
        st["gpu"] = view["gpu"]
        yield st, name


def run(batch, resume):
    plan = verify(batch)
    previous = None

    def dispatch(states, snapshot, streaks, cfg, elapsed):
        nonlocal previous
        parents = {s: read(batch.parent / f"seed{s}/queue_status.json") for s in states}
        current = [(list(q["active_jobs"]), len(q["completed"]), len(q["failed"]))
                   for q in (*parents.values(), *states.values())]
        if current != previous:
            summarize(batch)
            previous = current
        return eligible(states, parents, snapshot, streaks, cfg, elapsed, time.time())

    def report(folder):
        summary = summarize(folder)
        return {key: summary[f"supplement_{key}"] for key in ("complete", "completed_runs", "expected_runs")}

    with (batch / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = original.schedule(batch, plan, resume, dispatch=dispatch, report=report)
        if not result["complete"]:
            raise SystemExit(2)
        # An earlier A job may still be training when the faster rank runs finish.
        while not summarize(batch)["finished"]:
            time.sleep(plan["idle_policy"]["poll_seconds"])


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
        run(batch, args.resume)
    elif args.action == "summarize":
        summarize(batch)
        print((batch / "comparison.md").read_text())
    else:
        if (batch / "scheduler.json").exists():
            info = read(batch / "scheduler.json")
            print(f"Scheduler {info['status']}, PID {info['pid']}, last update {info['updated']}")
        for seed in read(batch / "group_config.json")["seeds"]:
            old = read(batch.parent / f"seed{seed}/queue_status.json")
            st = read(batch / f"seed{seed}/queue_status.json")
            print(f"seed{seed} GPU{st['gpu']} | {len(st['completed'])}/2 done, {len(st['failed'])} failed "
                  f"| active={list(st['active_jobs'])} | waiting={original.unfinished(old) + original.unfinished(st)}")


if __name__ == "__main__":
    main()
