"""Batch 011: Batch 010 A with chronological supervised PSM-v2 on four fixed GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import run_batch010_v2_outputs as original
from batch011_report import summarize
from run_data_v2_comparison import ROOT, now, read, write
from trcore.config import parse_config
from trcore.data import build_manifest, digest, load_data, TaskBatchSampler

BATCH = ROOT / "save/011_AllV2_NoES100_EqualRel_A_4seeds"
REFERENCE = original.BATCH
TASKS = ("cwru-v2", "cmapss-v2", "psm-v2")
METHODS = ("A__shared_private_grouped_uv", "A__lora1", "A__lora16")
GPU_BY_SEED = {"42": 3, "3407": 4, "7": 5, "2025": 6}
PSM_COUNTS = (5261, 1747, 1747)
PRIOR_RANKS = {"A__shared_private_grouped_uv_r2", "A__shared_private_grouped_uv_r1"}


def command(template, batch, seed, uuid):
    cmd = list(template)
    cmd[2] = str(batch / "runtime/train.py")
    cmd[cmd.index("psm-old")] = "psm-v2"
    folder = batch / f"seed{seed}"
    for flag, value in {"--save-root": folder, "--split-manifest": folder / "validation_manifest.json",
                        "--gpu": uuid}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return cmd


def check_config(cfg, ref, batch, seed, name):
    folder = batch / f"seed{seed}"
    if (name not in METHODS or ref["name"] != name or ref["seed"] != int(seed)
            or ref["split_seed"] != int(seed) or ref["tasks"] != [*TASKS[:2], "psm-old"]
            or ref["output_mode"] != "numeric_expectation" or ref["epochs"] != 100
            or ref["early_stopping"] or ref["selection_mode"] != "equal_relative"
            or ref["keep_checkpoints"] != 20 or ref["sampling"] != "softmax_size"):
        raise ValueError(f"Unexpected 010 protocol for {seed}/{name}")
    if name == METHODS[0] and (ref["method"], ref["layer_routing"], ref["compute"], ref["tr_rank"]) != (
            "matrix_tr", "shared_private", "grouped_uv", 4):
        raise ValueError("Expected shared-private grouped UV rank 4")
    expected = dict(ref, tasks=list(TASKS), save_root=str(folder),
                    split_manifest=str(folder / "validation_manifest.json"))
    if cfg != expected:
        diff = sorted(k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k))
        raise ValueError(f"Protocol drift for {seed}/{name}: {diff}")


def freeze(batch, ref):
    runtime = batch / "runtime"
    # All training and evaluation code other than the three PSM integration files must match 010.
    for rel, sha in ref["runtime_sha256"].items():
        if rel.startswith("trcore/") or rel in ("train.py", "evaluate.py", "requirements.txt"):
            if rel not in ("trcore/data.py", "trcore/metrics.py", "trcore/config.py") and digest(ROOT / rel) != sha:
                raise ValueError(f"Unexpected training code change since 010: {rel}")
        (runtime / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, runtime / rel)
    for rel in (Path(__file__).name, "batch011_report.py", "scripts/data-v2/common.py",
                "scripts/data-v2/prepare_psm_v2.py"):
        (runtime / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, runtime / rel)
    return {p.relative_to(runtime).as_posix(): digest(p) for p in sorted(runtime.rglob("*")) if p.is_file()}


def prepare(batch):
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info
    if batch.exists():
        raise FileExistsError(f"Batch already exists: {batch}")
    ref = original.verify(REFERENCE)
    summary = read(REFERENCE / "summary.json")
    runs = {(str(r["seed"]), r["method"]): Path(r["run_dir"]) for r in summary["runs"]}
    if not summary["complete"] or set(ref["seeds"]) != set(GPU_BY_SEED):
        raise ValueError("Expected completed 010 A/C runs")
    cfg, _ = parse_config(ref["seeds"]["7"]["commands"][METHODS[0]][3:])
    if (str(Path(sys.executable).absolute()) != ref["python_executable"]
            or dependency_info() != ref["library_versions"] or model_fingerprint(cfg) != ref["backbone_sha256"]):
        raise ValueError("010 environment or model changed")
    snapshot = original.gpu_snapshot()
    plan = {key: ref[key] for key in (
        "protocol", "epochs", "early_stopping", "keep_checkpoints", "selection_mode",
        "selection_rul_reference", "data_root", "backbone_sha256", "library_versions",
        "numeric_rul_values", "numeric_rul_token_ids", "python_executable", "launch_cwd",
        "child_env", "max_gpus", "concurrency_per_gpu", "launch_stagger_seconds",
        "failure_policy", "gpu_sample_seconds")}
    plan.update(batch_name=batch.name, batch_dir=str(batch), reference_batch=str(REFERENCE), created=now(),
                reference_sha256=digest(REFERENCE / "group_config.json"), tasks=list(TASKS),
                methods=list(METHODS), output_modes={"A": "numeric_expectation"},
                expected_runs=len(METHODS)*len(GPU_BY_SEED), seeds={},
                allowed_config_differences=["tasks", "split_manifest", "save_root"],
                idle_policy={k: ref["idle_policy"][k] for k in ("poll_seconds", "min_launch_free_mib")},
                gpu6_predecessor=str(REFERENCE / "A_TR_ranks/seed2025/queue_status.json"))
    psm = Path(plan["data_root"]) / "psm-v2"
    metadata = read(psm / "summary.json")
    if set(metadata["raw_sha256"]) != {"test.csv", "test_label.csv"} or any(
            digest(Path(metadata["raw_dir"]) / k) != v for k, v in metadata["raw_sha256"].items()):
        raise ValueError("PSM-v2 must use only the two labeled-stream source files")
    batch.mkdir()
    plan["runtime_sha256"] = freeze(batch, ref)
    shutil.copy2(psm / "summary.json", batch / "psm_v2_summary.json")
    checks = []
    for seed, gpu in GPU_BY_SEED.items():
        folder = batch / f"seed{seed}"
        folder.mkdir()
        lane = ref["seeds"][seed]
        uuid = read(REFERENCE / folder.name / "queue_status.json")["gpu_uuid"]
        if snapshot[uuid]["index"] != gpu:
            raise ValueError(f"GPU assignment changed for seed {seed}")
        commands = {m: command(lane["commands"][m], batch, seed, uuid) for m in METHODS}
        config, _ = parse_config(commands[METHODS[0]][3:])
        split = build_manifest(config.data_root, TASKS, config.validation_ratio, int(seed))
        old = read(REFERENCE / folder.name / "validation_manifest.json")
        if any(split["tasks"][task] != old["tasks"][task] for task in TASKS[:2]):
            raise ValueError(f"CWRU or C-MAPSS drift for seed {seed}")
        entry = split["tasks"]["psm-v2"]
        if (entry["source_sha256"] != metadata["array_sha256"]
                or tuple(entry[f"{k}_size"] for k in ("train", "validation", "test")) != PSM_COUNTS):
            raise ValueError("Unexpected PSM-v2 files or split counts")
        write(config.split_manifest, split)
        datasets, _, classes, width = load_data(config)
        if width != 28 or classes["psm-v2"] != ["0", "1"]:
            raise ValueError("Unexpected PSM-v2 classes or width")
        sizes = [len(datasets["train"][task]) for task in TASKS]
        sampler = TaskBatchSampler(sizes, config.batch_size, config.seed, config.sampling)
        plan["seeds"][seed] = dict(order=list(METHODS), commands=commands, gpu=gpu, gpu_uuid=uuid,
                                   split_sha256=digest(config.split_manifest), steps_per_epoch=len(sampler),
                                   task_probabilities=dict(zip(TASKS, sampler.probabilities.tolist())))
        write(folder / "queue_status.json", dict(seed=int(seed), status="prepared", order=list(METHODS),
              gpu=gpu, gpu_uuid=uuid, active_jobs={}, completed=[], failed=[], updated=now()))
        for name, cmd in commands.items():
            run = runs[seed, name]
            if (digest(run / "validation_manifest.json") != lane["split_sha256"]
                    or read(run / "backbone_sha256.json") != plan["backbone_sha256"]):
                raise ValueError(f"Wrong 010 reference run: {run}")
            checks.append((seed, name, run, cmd))
        print(f"GPU {gpu} seed {seed}: train {sizes}, steps/epoch {len(sampler)}", flush=True)

    def dry_run(item):
        seed, name, run, cmd = item
        out = subprocess.check_output([*cmd, "--dry-run"], cwd=plan["launch_cwd"], text=True,
                                      env={**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "",
                                           "PYTHONDONTWRITEBYTECODE": "1"})
        cfg, _ = json.JSONDecoder().raw_decode(out)
        check_config(cfg, read(run / "config.json"), batch, seed, name)
        return dict(seed=int(seed), name=name, reference_run=str(run), config=cfg)

    with ThreadPoolExecutor(max_workers=4) as pool:
        write(batch / "protocol_checks.json", list(pool.map(dry_run, checks)))
    plan["protocol_checks_sha256"] = digest(batch / "protocol_checks.json")
    write(batch / "group_config.json", plan)
    write(batch / "group_config.sha256.json", {"sha256": digest(batch / "group_config.json")})
    verify(batch)
    summarize(batch)
    print(f"Verified all {len(checks)} frozen commands against 010 A in {batch}")


def verify(batch):
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("011 plan changed")
    plan = read(batch / "group_config.json")
    if (plan["batch_dir"] != str(batch) or plan["methods"] != list(METHODS) or set(plan["seeds"]) != set(GPU_BY_SEED)
            or plan["tasks"] != list(TASKS) or plan["expected_runs"] != 12
            or digest(batch / "protocol_checks.json") != plan["protocol_checks_sha256"]):
        raise ValueError("Unexpected 011 plan or CLI verification")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha:
            raise ValueError(f"Frozen runtime changed: {rel}")
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        st = read(folder / "queue_status.json")
        if (lane["gpu"] != GPU_BY_SEED[seed] or st["gpu"] != lane["gpu"] or st["gpu_uuid"] != lane["gpu_uuid"]
                or lane["order"] != list(METHODS) or st["order"] != lane["order"]
                or digest(folder / "validation_manifest.json") != lane["split_sha256"]):
            raise ValueError(f"Invalid GPU binding, order or manifest for seed {seed}")
    return plan


def predecessor_done(path):
    previous = read(path)
    ended = {j["method"] for j in previous["completed"] + previous["failed"]}
    return (previous["status"] in {"completed", "completed_with_failures"} and not previous["active_jobs"]
            and PRIOR_RANKS <= ended)


def dispatch(states, snapshot, streaks, plan, elapsed):
    """Pinned cards may be shared. Check free memory and prior jobs before every start."""
    for seed, st in states.items():
        pending = original.unfinished(st)
        if not pending:
            continue
        jobs = st["active_jobs"]
        if len(jobs) >= st.get("parallel_limit", plan["concurrency_per_gpu"]):
            continue
        gpu = snapshot.get(st["gpu_uuid"])
        if not gpu or gpu["index"] != GPU_BY_SEED[seed]:
            continue
        if not jobs:
            blocked = st["gpu"] == 6 and not predecessor_done(plan["gpu6_predecessor"])
            reason = "waiting_for_010" if blocked else "waiting_for_free_memory"
            if st.get("wait_reason") != reason:
                st["wait_reason"] = reason
                original.sync_state(Path(plan["batch_dir"]), st)
            if blocked:
                continue
        if gpu["memory_free_mib"] < plan["idle_policy"]["min_launch_free_mib"]:
            continue
        if jobs and (elapsed.get(st["seed"], 0) < plan["launch_stagger_seconds"]
                     or not {j["pid"] for j in jobs.values()}.issubset(gpu["pids"])):
            continue
        st.pop("wait_reason", None)
        yield st, pending[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "status", "summarize"))
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.batch.absolute()
    supplement = batch / "A_TR_sparse"
    include_sparse = (supplement / "group_config.json").is_file()
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "run":
        with (batch / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = original.schedule(batch, verify(batch), args.resume, dispatch=dispatch, report=summarize)
            if not result["complete"]:
                raise SystemExit(2)
    elif args.action == "verify":
        plan = verify(batch)
        print(f"Verified {plan['expected_runs']} runs. GPU 6 predecessor finished: "
              f"{predecessor_done(plan['gpu6_predecessor'])}")
    elif args.action == "summarize":
        if include_sparse:
            from batch011_sparse_report import summarize as combined_report
            combined_report(supplement)
        else:
            summarize(batch)
        print(((supplement if include_sparse else batch) / "comparison.md").read_text())
    else:
        for seed in GPU_BY_SEED:
            st = read(batch / f"seed{seed}/queue_status.json")
            queues = [st]
            if include_sparse:
                queues.append(read(supplement / f"seed{seed}/queue_status.json"))
            completed = sum(len(q["completed"]) for q in queues)
            total = sum(len(q["order"]) for q in queues)
            failed = sum(len(q["failed"]) for q in queues)
            active = [name for q in queues for name in q["active_jobs"]]
            status = ", ".join(q["status"] for q in queues)
            print(f"GPU{st['gpu']} seed{seed} {status} {completed}/{total} completed, "
                  f"{failed} failed, active={active}")


if __name__ == "__main__":
    main()
