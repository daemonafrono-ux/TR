"""Append one sparse-routing TR run to each live 011 queue, without editing its frozen plan."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from batch011_sparse_report import summarize
import run_batch010_v2_outputs as scheduler
import run_batch011_v2_adapters as parent
from run_data_v2_comparison import ROOT, now, read, write
from trcore.config import parse_config
from trcore.data import digest
from trcore.layer_routing import SparseBlockRouter


BATCH = parent.BATCH / "A_TR_sparse"
BASE = "A__shared_private_grouped_uv"
METHOD = "A__sparse_routing_grouped_uv"
ROUTING = {"unit": "transformer_block", "top_k_per_stack": SparseBlockRouter.top_k,
           "stacks": ["encoder", "decoder"], "estimator": "straight_through_k_softmax",
           "private_layer_cores": False}
ADDITIONS = {"run_batch011_sparse.py", "batch011_sparse_report.py"}
OVERRIDES = {"trcore/adapters.py", "trcore/config.py", "trcore/layer_routing.py"}
INHERIT = (
    "protocol", "epochs", "early_stopping", "keep_checkpoints", "selection_mode", "selection_rul_reference",
    "tasks", "data_root", "backbone_sha256", "library_versions", "numeric_rul_values", "numeric_rul_token_ids",
    "python_executable", "launch_cwd", "child_env", "max_gpus", "concurrency_per_gpu", "launch_stagger_seconds",
    "failure_policy", "gpu_sample_seconds", "idle_policy", "output_modes",
)


def sparse_command(template, batch, seed):
    # Retain the actual 011 split file, GPU UUID and every training flag.
    cmd = list(template)
    cmd[2] = str(batch / "runtime/train.py")
    for flag, value in {"--name": METHOD, "--save-root": batch / f"seed{seed}",
                        "--layer-routing": "sparse_routing"}.items():
        if cmd.count(flag) != 1:
            raise ValueError(f"Expected one {flag} in the 011 template")
        cmd[cmd.index(flag) + 1] = str(value)
    return cmd


def check_config(cfg, ref, batch, seed):
    fixed = dict(name=BASE, seed=int(seed), split_seed=int(seed), tasks=list(parent.TASKS),
                 method="matrix_tr", tr_rank=4, sharing="ffn_cross", compute="grouped_uv",
                 layer_routing="shared_private", output_mode="numeric_expectation", epochs=100,
                 early_stopping=False, selection_mode="equal_relative", sampling="softmax_size",
                 keep_checkpoints=20, split_manifest=str(batch.parent / f"seed{seed}/validation_manifest.json"))
    if any(ref.get(key) != value for key, value in fixed.items()):
        raise ValueError(f"Unexpected 011 reference for seed {seed}")
    expected = dict(ref, name=METHOD, layer_routing="sparse_routing", sparse_top_k=ROUTING["top_k_per_stack"],
                    save_root=str(batch / f"seed{seed}"))
    if cfg != expected:
        diff = sorted(k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k))
        raise ValueError(f"Protocol drift for seed {seed}: {diff}")


def sparse_lane(lane, batch, seed):
    return dict(gpu=lane["gpu"], gpu_uuid=lane["gpu_uuid"], order=[METHOD], after=lane["order"],
                commands={METHOD: sparse_command(lane["commands"][BASE], batch, seed)},
                split_sha256=lane["split_sha256"], steps_per_epoch=lane["steps_per_epoch"],
                task_probabilities=lane["task_probabilities"])


def prepare(batch):
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(f"Batch already exists: {batch}")
    ref = parent.verify(batch.parent)
    base, _ = parse_config(ref["seeds"]["42"]["commands"][BASE][3:])
    if (str(Path(sys.executable).absolute()) != ref["python_executable"]
            or dependency_info() != ref["library_versions"] or model_fingerprint(base) != ref["backbone_sha256"]):
        raise ValueError("011 environment or model changed")
    plan = {key: ref[key] for key in INHERIT}
    plan.update(batch_name=batch.name, batch_dir=str(batch), reference_batch=str(batch.parent),
                reference_sha256=digest(batch.parent / "group_config.json"), reference_method=BASE,
                methods=[METHOD], routing=ROUTING, created=now(), expected_runs=len(ref["seeds"]), seeds={},
                allowed_config_differences=["layer_routing", "name", "save_root"])
    checks = []
    # Stage a complete queue, including successful dry runs, before it becomes visible.
    with TemporaryDirectory(dir=batch.parent, prefix=".sparse-") as tmp:
        staged = Path(tmp) / batch.name
        runtime = staged / "runtime"
        files = ref["runtime_sha256"].keys() | ADDITIONS
        for rel in sorted(files):
            source = ROOT if rel in ADDITIONS | OVERRIDES else batch.parent / "runtime"
            (runtime / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, runtime / rel)
        plan["runtime_sha256"] = {rel: digest(runtime / rel) for rel in sorted(files)}
        for seed, parent_lane in ref["seeds"].items():
            lane = plan["seeds"][seed] = sparse_lane(parent_lane, batch, seed)
            src = batch.parent / f"seed{seed}"
            run = max(src.glob(f"[0-9]*_{BASE}_seed{seed}_*"), key=lambda d: int(d.name.split("_", 1)[0]))
            config = read(run / "config.json")
            if (config["gpu"] != lane["gpu_uuid"] or read(run / "backbone_sha256.json") != plan["backbone_sha256"]
                    or digest(run / "validation_manifest.json") != lane["split_sha256"]):
                raise ValueError(f"GPU, model or split changed for seed {seed}")
            cmd = lane["commands"][METHOD]
            dry = [*cmd[:2], str(runtime / "train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, cwd=plan["launch_cwd"], text=True,
                                          env={**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "",
                                               "PYTHONDONTWRITEBYTECODE": "1"})
            cfg, _ = json.JSONDecoder().raw_decode(out)
            check_config(cfg, config, batch, seed)
            checks.append(dict(seed=int(seed), name=METHOD, reference_run=str(run), config=cfg))
            folder = staged / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(seed=int(seed), status="prepared", order=[METHOD],
                  gpu=lane["gpu"], gpu_uuid=lane["gpu_uuid"], active_jobs={}, completed=[], failed=[], updated=now()))
        write(staged / "protocol_checks.json", checks)
        plan["protocol_checks_sha256"] = digest(staged / "protocol_checks.json")
        write(staged / "group_config.json", plan)
        write(staged / "group_config.sha256.json", {"sha256": digest(staged / "group_config.json")})
        staged.rename(batch)
    verify(batch)
    summarize(batch)
    print(f"Verified {len(checks)} sparse routing commands against 011 in {batch}")


def verify(batch):
    ref = parent.verify(batch.parent)
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("Sparse plan changed")
    plan = read(batch / "group_config.json")
    if (plan["reference_sha256"] != digest(batch.parent / "group_config.json")
            or plan["reference_batch"] != str(batch.parent) or plan["batch_dir"] != str(batch)
            or plan["protocol_checks_sha256"] != digest(batch / "protocol_checks.json")
            or plan["reference_method"] != BASE or plan["methods"] != [METHOD] or plan["routing"] != ROUTING
            or plan["expected_runs"] != len(ref["seeds"]) or set(plan["seeds"]) != set(ref["seeds"])
            or any(plan[k] != ref[k] for k in INHERIT)
            or set(plan["runtime_sha256"]) != ref["runtime_sha256"].keys() | ADDITIONS):
        raise ValueError("Unexpected sparse plan or reference")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha:
            raise ValueError(f"Frozen sparse runtime changed: {rel}")
        if rel not in OVERRIDES | ADDITIONS and sha != ref["runtime_sha256"][rel]:
            raise ValueError(f"Runtime drift vs 011: {rel}")
    for seed, lane in plan["seeds"].items():
        st = read(batch / f"seed{seed}/queue_status.json")
        if (lane != sparse_lane(ref["seeds"][seed], batch, seed)
                or st["seed"] != int(seed) or any(st[k] != lane[k] for k in ("order", "gpu", "gpu_uuid"))):
            raise ValueError(f"Unexpected sparse queue or GPU for seed {seed}")
    return plan


def eligible(states, parents, snapshot, plan, elapsed, timestamp):
    """Count both queues on each pinned GPU. Pending parent jobs (including retries) have priority."""
    for seed, st in states.items():
        old = parents[seed]
        lane = plan["seeds"][seed]
        if (old["order"] != lane["after"] or st["order"] != [METHOD]
                or any(q[k] != lane[k] for q in (old, st) for k in ("gpu_uuid", "gpu"))):
            raise ValueError(f"Changed queue or GPU for seed {seed}")
        if not scheduler.unfinished(st):
            continue
        jobs = list(old["active_jobs"].values()) + list(st["active_jobs"].values())
        limit = min(plan["concurrency_per_gpu"], *(q.get("parallel_limit", plan["concurrency_per_gpu"])
                                                   for q in (st, old)))
        gpu = snapshot.get(lane["gpu_uuid"])
        if scheduler.unfinished(old) or len(jobs) >= limit:
            reason = "waiting_for_011_slot"
        elif not gpu or gpu["index"] != lane["gpu"]:
            reason = "waiting_for_pinned_gpu"
        elif gpu["memory_free_mib"] < plan["idle_policy"]["min_launch_free_mib"]:
            reason = "waiting_for_free_memory"
        elif (not {j["pid"] for j in jobs}.issubset(gpu["pids"])
              or elapsed.get(st["seed"], float("inf")) < plan["launch_stagger_seconds"]
              or any(timestamp - datetime.fromisoformat(j["started"]).timestamp() < plan["launch_stagger_seconds"]
                     for j in jobs)):
            reason = "waiting_for_startup"
        else:
            st.pop("wait_reason", None)
            yield st, METHOD
            continue
        if st.get("wait_reason") != reason:
            st["wait_reason"] = reason
            scheduler.sync_state(Path(plan["batch_dir"]), st)


def run(batch, resume):
    plan = verify(batch)
    previous = None

    def dispatch(states, snapshot, streaks, cfg, elapsed):
        nonlocal previous
        parents = {s: read(batch.parent / f"seed{s}/queue_status.json") for s in states}
        current = [(len(q["completed"]), len(q["failed"])) for q in parents.values()]
        if current != previous:
            summarize(batch)
            previous = current
        return eligible(states, parents, snapshot, cfg, elapsed, time.time())

    def report(folder):
        summary = summarize(folder)
        return {key: summary[f"supplement_{key}"] for key in ("complete", "completed_runs", "expected_runs")}

    with (batch / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = scheduler.schedule(batch, plan, resume, dispatch=dispatch, report=report)
        # Keep the combined report current even if the parent finishes last.
        while not summarize(batch)["finished"]:
            time.sleep(plan["idle_policy"]["poll_seconds"])
        if not result["complete"]:
            raise SystemExit(2)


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
        print(f"Verified {verify(batch)['expected_runs']} sparse routing runs")
    elif args.action == "run":
        run(batch, args.resume)
    elif args.action == "summarize":
        summarize(batch)
        print((batch / "comparison.md").read_text())
    else:
        if (batch / "scheduler.json").is_file():
            info = read(batch / "scheduler.json")
            print(f"Scheduler {info['status']}, PID {info['pid']}, last update {info['updated']}")
        for seed in read(batch / "group_config.json")["seeds"]:
            old = read(batch.parent / f"seed{seed}/queue_status.json")
            st = read(batch / f"seed{seed}/queue_status.json")
            print(f"GPU{st['gpu']} seed{seed} {st['status']} | 011 active={list(old['active_jobs'])} "
                  f"| sparse active={list(st['active_jobs'])} | waiting={scheduler.unfinished(st)}")


if __name__ == "__main__":
    main()
