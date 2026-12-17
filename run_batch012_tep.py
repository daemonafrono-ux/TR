"""Batch 012 uses the 010 A protocol with TEP and a per-GPU handover from sparse TR."""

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

import run_batch010_v2_outputs as original
from run_data_v2_comparison import ROOT, now, read, write
from trcore.config import parse_config
from trcore.data import TaskBatchSampler, build_manifest, digest, load_data


REFERENCE = original.BATCH
PREDECESSOR = REFERENCE / "A_TR_sparse"
BATCH = ROOT / "save/012_TEP_NoES100_EqualRel_A_4seeds"
TASKS = ("cwru-v2", "cmapss-v2", "tep")
METHODS = ("A__shared_private_grouped_uv", "A__lora1", "A__lora16")
GPU_BY_SEED = {"42": 3, "3407": 4, "7": 5, "2025": 6}
SPARSE = tuple(f"A__sparse_routing_grouped_uv_k{k}" for k in (4, 6, 8))

# Keep the original 010 adapters, training loop, T5 model and evaluation entry point.
# Its supplement contributes the dispatch hook and ROUTING_MODES for the new CLI.
FROM_SUPPLEMENT = {"run_batch010_v2_outputs.py", "trcore/layer_routing.py"}
FROM_PROJECT = {"trcore/config.py", "trcore/data.py", "trcore/metrics.py",
                "run_batch012_tep.py", "batch012_report.py", "scripts/data-v2/common.py",
                "scripts/data-v2/download_tep.py", "scripts/data-v2/prepare_tep.py",
                "scripts/data-v2/check_tep_cpu.py", "README.md"}


def command(template, batch, seed, uuid):
    cmd = list(template)
    cmd[2] = str(batch / "runtime/train.py")
    cmd[cmd.index("psm-old")] = "tep"
    folder = batch / f"seed{seed}"
    for flag, value in {"--save-root": folder, "--split-manifest": folder / "validation_manifest.json",
                        "--gpu": uuid}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return cmd


def check_config(cfg, ref, batch, seed, name):
    """Compare the dry run to the actual completed A run including its physical GPU."""
    folder = batch / f"seed{seed}"
    fixed = dict(name=name, seed=int(seed), split_seed=int(seed), tasks=[*TASKS[:2], "psm-old"],
                 output_mode="numeric_expectation", epochs=100, early_stopping=False,
                 keep_checkpoints=20, selection_mode="equal_relative", sampling="softmax_size")
    if name == METHODS[0]:
        fixed.update(method="matrix_tr", tr_rank=4, sharing="ffn_cross", layer_routing="shared_private",
                     compute="grouped_uv")
    else:
        fixed.update(method=name.split("__", 1)[-1])
    if name not in METHODS or any(ref[k] != v for k, v in fixed.items()):
        raise ValueError(f"Unexpected 010 reference for {seed}/{name}")
    expected = dict(ref, tasks=list(TASKS), save_root=str(folder),
                    split_manifest=str(folder / "validation_manifest.json"))
    if cfg != expected:
        diff = sorted(k for k in cfg.keys() | expected.keys()
                      if k not in cfg or k not in expected or cfg[k] != expected[k])
        raise ValueError(f"Protocol drift for {seed}/{name}: {diff}")


def freeze(runtime, ref, prior):
    hashes = {}
    for rel in sorted(ref["runtime_sha256"].keys() | FROM_PROJECT):
        if rel in FROM_PROJECT:
            source = ROOT / rel
        elif rel in FROM_SUPPLEMENT:
            source = PREDECESSOR / "runtime" / rel
            if digest(source) != prior["runtime_sha256"][rel]:
                raise ValueError(f"010 supplement runtime changed: {rel}")
        else:
            source = REFERENCE / "runtime" / rel
        (runtime / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, runtime / rel)
        hashes[rel] = digest(runtime / rel)
    return hashes


def prepare(batch):
    from batch012_report import summarize
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(batch)
    ref = original.verify(REFERENCE)
    summary = read(REFERENCE / "summary.json")
    runs = {(str(r["seed"]), r["method"]): Path(r["run_dir"]) for r in summary["runs"]}
    prior = read(PREDECESSOR / "group_config.json")
    if (not summary["complete"] or set(ref["seeds"]) != set(GPU_BY_SEED)
            or digest(PREDECESSOR / "group_config.json") != read(PREDECESSOR / "group_config.sha256.json")["sha256"]
            or prior["methods"] != list(SPARSE) or set(prior["seeds"]) != set(GPU_BY_SEED)):
        raise ValueError("Expected complete 010 A results and the frozen sparse supplement")
    cfg, _ = parse_config(ref["seeds"]["7"]["commands"][METHODS[0]][3:])
    if (str(Path(sys.executable).absolute()) != ref["python_executable"]
            or dependency_info() != ref["library_versions"] or model_fingerprint(cfg) != ref["backbone_sha256"]):
        raise ValueError("010 environment or model changed")
    plan = {key: ref[key] for key in (
        "protocol", "epochs", "early_stopping", "keep_checkpoints", "selection_mode",
        "selection_rul_reference", "data_root", "backbone_sha256", "library_versions",
        "numeric_rul_values", "numeric_rul_token_ids", "python_executable", "launch_cwd",
        "child_env", "max_gpus", "concurrency_per_gpu", "launch_stagger_seconds",
        "failure_policy", "gpu_sample_seconds")}
    plan.update(batch_name=batch.name, batch_dir=str(batch), created=now(), reference_batch=str(REFERENCE),
                reference_sha256=digest(REFERENCE / "group_config.json"), predecessor_batch=str(PREDECESSOR),
                predecessor_sha256=digest(PREDECESSOR / "group_config.json"), tasks=list(TASKS),
                methods=list(METHODS), output_modes={"A": "numeric_expectation"},
                expected_runs=len(METHODS)*len(GPU_BY_SEED), seeds={},
                allowed_config_differences=["tasks", "split_manifest", "save_root"],
                idle_policy={k: ref["idle_policy"][k] for k in ("poll_seconds", "min_launch_free_mib")})
    # Only publish the batch after all four manifests and twelve frozen CLI runs pass.
    with TemporaryDirectory(dir=batch.parent, prefix=".tep-") as tmp:
        staged = Path(tmp) / batch.name
        runtime = staged / "runtime"
        plan["runtime_sha256"] = freeze(runtime, ref, prior)
        shutil.copy2(Path(plan["data_root"]) / "tep/summary.json", staged / "tep_summary.json")
        metadata = read(staged / "tep_summary.json")
        plan["tep_summary_sha256"] = digest(staged / "tep_summary.json")
        checks = []
        for seed, gpu in GPU_BY_SEED.items():
            folder = staged / f"seed{seed}"
            folder.mkdir()
            lane = ref["seeds"][seed]
            previous = prior["seeds"][seed]
            uuid = previous["gpu_uuid"]
            if previous["gpu"] != gpu or previous["order"] != list(SPARSE):
                raise ValueError(f"Unexpected 010 sparse queue for seed {seed}")
            commands = {m: command(lane["commands"][m], batch, seed, uuid) for m in METHODS}
            config, _ = parse_config(commands[METHODS[0]][3:])
            split = build_manifest(config.data_root, TASKS, config.validation_ratio, int(seed))
            old = read(REFERENCE / folder.name / "validation_manifest.json")
            if any(split["tasks"][task] != old["tasks"][task] for task in TASKS[:2]):
                raise ValueError(f"CWRU or C-MAPSS drift for seed {seed}")
            if split["tasks"]["tep"]["source_sha256"] != metadata["array_sha256"]:
                raise ValueError("TEP arrays differ from preparation metadata")
            manifest = folder / "validation_manifest.json"
            write(manifest, split)
            datasets, _, classes, width = load_data(config, saved_manifest=manifest)
            if width != 28 or classes["tep"] != ["0", "1"]:
                raise ValueError("Unexpected TEP classes or feature width")
            sizes = [len(datasets["train"][task]) for task in TASKS]
            sampler = TaskBatchSampler(sizes, config.batch_size, config.seed, config.sampling)
            plan["seeds"][seed] = dict(order=list(METHODS), commands=commands, gpu=gpu, gpu_uuid=uuid,
                                       split_sha256=digest(manifest), steps_per_epoch=len(sampler),
                                       train_sizes=dict(zip(TASKS, sizes)),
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
            dry = [*cmd[:2], str(runtime / "train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, cwd=plan["launch_cwd"], text=True,
                                          env={**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "",
                                               "PYTHONDONTWRITEBYTECODE": "1"})
            actual, _ = json.JSONDecoder().raw_decode(out)
            check_config(actual, read(run / "config.json"), batch, seed, name)
            return dict(seed=int(seed), name=name, reference_run=str(run), config=actual)

        with ThreadPoolExecutor(max_workers=4) as pool:
            write(staged / "protocol_checks.json", list(pool.map(dry_run, checks)))
        plan["protocol_checks_sha256"] = digest(staged / "protocol_checks.json")
        write(staged / "group_config.json", plan)
        write(staged / "group_config.sha256.json", {"sha256": digest(staged / "group_config.json")})
        staged.rename(batch)
    verify(batch)
    summarize(batch)
    print(f"Verified all {len(checks)} frozen commands against 010 A in {batch}")


def verify(batch):
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("012 plan changed")
    plan = read(batch / "group_config.json")
    if (plan["batch_dir"] != str(batch) or plan["methods"] != list(METHODS) or set(plan["seeds"]) != set(GPU_BY_SEED)
            or plan["tasks"] != list(TASKS) or plan["expected_runs"] != 12
            or digest(batch / "protocol_checks.json") != plan["protocol_checks_sha256"]
            or digest(batch / "tep_summary.json") != plan["tep_summary_sha256"]
            or digest(Path(plan["data_root"]) / "tep/summary.json") != plan["tep_summary_sha256"]
            or digest(Path(plan["reference_batch"]) / "group_config.json") != plan["reference_sha256"]
            or digest(Path(plan["predecessor_batch"]) / "group_config.json") != plan["predecessor_sha256"]):
        raise ValueError("Unexpected 012 plan, reference, TEP metadata or CLI verification")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha:
            raise ValueError(f"Frozen runtime changed: {rel}")
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        st = read(folder / "queue_status.json")
        if (st["seed"] != int(seed) or lane["gpu"] != GPU_BY_SEED[seed]
                or any(st[k] != lane[k] for k in ("gpu", "gpu_uuid", "order"))
                or lane["order"] != list(METHODS) or digest(folder / "validation_manifest.json") != lane["split_sha256"]):
            raise ValueError(f"Invalid GPU binding, order or manifest for seed {seed}")
    return plan


def predecessor_done(plan, st):
    previous = read(Path(plan["predecessor_batch"]) / f"seed{st['seed']}/queue_status.json")
    if any(previous[k] != st[k] for k in ("seed", "gpu", "gpu_uuid")) or previous["order"] != list(SPARSE):
        raise ValueError(f"Unexpected predecessor queue for seed {st['seed']}")
    # The 010 scheduler moves retryable OOMs to retries, outside the terminal lists.
    ended = previous["completed"] + previous["failed"]
    return (previous["status"] in {"completed", "completed_with_failures"} and not previous["active_jobs"]
            and len(ended) == len(SPARSE) and {j["method"] for j in ended} == set(SPARSE))


def dispatch(states, snapshot, streaks, plan, elapsed):
    """Each pinned seed waits for its three K runs to finish, including any OOM retry."""
    for seed, st in states.items():
        pending = original.unfinished(st)
        jobs = st["active_jobs"]
        if not pending or len(jobs) >= st.get("parallel_limit", plan["concurrency_per_gpu"]):
            continue
        gpu = snapshot.get(st["gpu_uuid"])
        if not predecessor_done(plan, st):
            reason = "waiting_for_010_sparse"
        elif not gpu or gpu["index"] != GPU_BY_SEED[seed]:
            reason = "waiting_for_pinned_gpu"
        elif gpu["memory_free_mib"] < plan["idle_policy"]["min_launch_free_mib"]:
            reason = "waiting_for_free_memory"
        elif jobs and (elapsed.get(st["seed"], 0) < plan["launch_stagger_seconds"]
                       or not {j["pid"] for j in jobs.values()}.issubset(gpu["pids"])):
            reason = "waiting_for_startup"
        else:
            st.pop("wait_reason", None)
            yield st, pending[0]
            continue
        if st.get("wait_reason") != reason:
            st["wait_reason"] = reason
            original.sync_state(Path(plan["batch_dir"]), st)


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
        from batch012_report import summarize
        with (batch / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            original.schedule(batch, verify(batch), args.resume, dispatch=dispatch, report=summarize)
    elif args.action == "verify":
        plan = verify(batch)
        print(f"Verified {plan['expected_runs']} runs")
    elif args.action == "summarize":
        from batch012_report import summarize
        summarize(batch)
        print((batch / "comparison.md").read_text())
    else:
        plan = read(batch / "group_config.json")
        for seed in plan["seeds"]:
            st = read(batch / f"seed{seed}/queue_status.json")
            print(f"GPU{st['gpu']} seed{seed} {st['status']} 010_done={predecessor_done(plan, st)} "
                  f"completed={len(st['completed'])}/{len(METHODS)} failed={len(st['failed'])} "
                  f"active={list(st['active_jobs'])}")


if __name__ == "__main__":
    main()
