"""Reproduce 010 A on the same four cards with task-specific sparse TR routing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from batch010_sparse_report import SPARSE, summarize
import run_batch010_v2_outputs as original
from run_data_v2_comparison import ROOT, now, read, write
from trcore.config import parse_config
from trcore.data import digest

BATCH = original.BATCH / "A_TR_sparse"
BASE = "A__shared_private_grouped_uv"
GPUS = {"42": 3, "3407": 4, "7": 5, "2025": 6}
TOP_K = {name: int(name.rsplit("_k", 1)[1]) for name in SPARSE}
OVERRIDES = {"trcore/config.py", "trcore/adapters.py", "trcore/layer_routing.py",
             "run_batch010_v2_outputs.py", "run_batch010_sparse.py", "batch010_sparse_report.py"}


def command(template, batch, seed, uuid, name):
    cmd = list(template)
    cmd[2] = str(batch / "runtime/train.py")
    for flag, value in {"--layer-routing": "sparse_routing", "--gpu": uuid, "--name": name,
                        "--save-root": batch / f"seed{seed}"}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return [*cmd, "--sparse-top-k", str(TOP_K[name])]


def prepare(batch):
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(batch)
    ref = original.verify(batch.parent)
    base, _ = parse_config(ref["seeds"]["42"]["commands"][BASE][3:])
    if (str(Path(sys.executable).absolute()) != ref["python_executable"]
            or dependency_info() != ref["library_versions"] or model_fingerprint(base) != ref["backbone_sha256"]):
        raise ValueError("010 environment or backbone changed")
    plan = {k: v for k, v in ref.items() if k not in ("base_methods", "integer_text_max_tokens")}
    plan.update(batch_name=batch.name, batch_dir=str(batch), created=now(), reference_batch=str(batch.parent),
                reference_sha256=digest(batch.parent / "group_config.json"), reference_method=BASE,
                methods=list(TOP_K), top_k_per_stack=TOP_K, expected_runs=len(TOP_K)*len(GPUS), seeds={},
                output_modes={"A": "numeric_expectation"},
                allowed_config_differences=["name", "save_root", "layer_routing", "sparse_top_k"])
    snapshot = original.gpu_snapshot()
    with TemporaryDirectory(dir=batch.parent, prefix=".sparse-") as tmp:
        staged = Path(tmp) / batch.name
        runtime = staged / "runtime"
        files = ref["runtime_sha256"].keys() | OVERRIDES
        for rel in sorted(files):
            source = ROOT if rel in OVERRIDES else batch.parent / "runtime"
            (runtime / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, runtime / rel)
        plan["runtime_sha256"] = {rel: digest(runtime / rel) for rel in sorted(files)}
        dry = []
        for seed, gpu in GPUS.items():
            parent = ref["seeds"][seed]
            state = read(batch.parent / f"seed{seed}/queue_status.json")
            run = Path(next(j["run_dir"] for j in state["completed"] if j["method"] == BASE))
            cfg = read(run / "config.json")
            uuid = state["gpu_uuid"]
            if (snapshot[uuid]["index"] != gpu or cfg["gpu"] != uuid or cfg["tr_rank"] != 4
                    or cfg["layer_routing"] != "shared_private" or cfg["output_mode"] != "numeric_expectation"
                    or cfg["tasks"] != ["cwru-v2", "cmapss-v2", "psm-old"]
                    or digest(run / "validation_manifest.json") != parent["split_sha256"]
                    or read(run / "backbone_sha256.json") != ref["backbone_sha256"]):
                raise ValueError(f"Unexpected 010 reference for seed {seed}")
            commands = {n: command(parent["commands"][BASE], batch, seed, uuid, n) for n in TOP_K}
            plan["seeds"][seed] = dict(gpu=gpu, gpu_uuid=uuid, order=list(TOP_K), commands=commands,
                                        split_sha256=parent["split_sha256"])
            folder = staged / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(seed=int(seed), gpu=gpu, gpu_uuid=uuid, order=list(TOP_K),
                  status="prepared", active_jobs={}, completed=[], failed=[], updated=now()))
            for name, cmd in commands.items():
                expected = dict(cfg, name=name, layer_routing="sparse_routing", sparse_top_k=TOP_K[name],
                                save_root=str(batch / f"seed{seed}"))
                dry.append((cmd, expected, run))

        def check(item):
            cmd, expected, run = item
            out = subprocess.check_output([*cmd[:2], str(runtime / "train.py"), *cmd[3:], "--dry-run"],
                                          cwd=plan["launch_cwd"], text=True)
            got, _ = json.JSONDecoder().raw_decode(out)
            if got != expected:
                raise ValueError(f"Configuration drift from {run}: {got}")
            return dict(seed=got["seed"], name=got["name"], reference_run=str(run), config=got)

        with ThreadPoolExecutor(max_workers=4) as pool:
            write(staged / "protocol_checks.json", list(pool.map(check, dry)))
        plan["protocol_checks_sha256"] = digest(staged / "protocol_checks.json")
        write(staged / "group_config.json", plan)
        write(staged / "group_config.sha256.json", {"sha256": digest(staged / "group_config.json")})
        staged.rename(batch)
    verify(batch)
    summarize(batch)
    print(f"Checked {len(dry)} sparse runs against 010 A")


def verify(batch):
    ref = original.verify(batch.parent)
    plan = read(batch / "group_config.json")
    if (digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]
            or digest(batch / "protocol_checks.json") != plan["protocol_checks_sha256"]
            or digest(batch.parent / "group_config.json") != plan["reference_sha256"]
            or plan["top_k_per_stack"] != TOP_K or plan["batch_dir"] != str(batch)):
        raise ValueError("Sparse plan or reference changed")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha or (rel not in OVERRIDES and ref["runtime_sha256"][rel] != sha):
            raise ValueError(f"Runtime drift: {rel}")
    for seed, gpu in GPUS.items():
        lane = plan["seeds"][seed]
        state = read(batch / f"seed{seed}/queue_status.json")
        if (lane["gpu"] != gpu or lane["split_sha256"] != ref["seeds"][seed]["split_sha256"]
                or any(state[k] != lane[k] for k in ("gpu", "gpu_uuid", "order"))):
            raise ValueError(f"Unexpected queue for seed {seed}")
    return plan


def pinned(states, snapshot, streaks, plan, elapsed):
    for st in states.values():
        pending = original.unfinished(st)
        gpu = snapshot.get(st["gpu_uuid"])
        jobs = st["active_jobs"]
        if (pending and gpu and gpu["index"] == st["gpu"]
                and len(jobs) < st.get("parallel_limit", plan["concurrency_per_gpu"])
                and {j["pid"] for j in jobs.values()}.issubset(gpu["pids"])
                and gpu["memory_free_mib"] >= plan["idle_policy"]["min_launch_free_mib"]
                and elapsed.get(st["seed"], float("inf")) >= plan["launch_stagger_seconds"]):
            yield st, pending[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "status", "summarize"))
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "run":
        with (batch / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            original.schedule(batch, verify(batch), args.resume, dispatch=pinned, report=summarize)
    elif args.action == "summarize":
        summarize(batch)
        print((batch / "comparison.md").read_text())
    elif args.action == "verify":
        print(f"Verified {verify(batch)['expected_runs']} runs")
    else:
        for seed in GPUS:
            st = read(batch / f"seed{seed}/queue_status.json")
            print(f"GPU{st['gpu']} seed{seed} {st['status']} active={list(st['active_jobs'])} "
                  f"completed={len(st['completed'])} failed={len(st['failed'])}")


if __name__ == "__main__":
    main()
