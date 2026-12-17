"""Batch 013. Run 012's A methods on the full 006 C-MAPSS data for 150 epochs."""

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

import numpy as np

from batch013_report import summarize
import run_batch010_v2_outputs as queue
import run_batch012_tep as reference
from run_data_v2_comparison import ROOT, now, read, write
from trcore.data import TaskBatchSampler, build_manifest, digest

BATCH = ROOT / "save/013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds"
FULL = ROOT / "save/006_FullCMAPSS_5methods_4seeds"
DATA = ROOT / "data/013_full_tep"
TASKS = ("cwru-v2", "cmapss-full", "tep")
METHODS = reference.METHODS
EPOCHS, INTERIM = 150, 100
# Use the original frozen 012 model, adapter implementation, data loader and metrics.
UPDATES = {"run_batch013_full.py", "batch013_report.py", "run_batch010_v2_outputs.py",
           "trcore/config.py", "trcore/engine.py", "trcore/initialization.py", "README.md"}


def data_links(root, full, ref):
    """Link the exact source arrays and their metadata without changing either input directory."""
    root.mkdir(parents=True, exist_ok=True)
    sources = {}
    for task in TASKS:
        src = Path((full if task == "cmapss-full" else ref)["data_root"]) / task
        link = root / task
        if not src.is_dir():
            raise FileNotFoundError(src)
        if not link.is_symlink() and not link.exists():
            link.symlink_to(src, target_is_directory=True)
        if not link.is_symlink() or not link.samefile(src):
            raise ValueError(f"Unexpected data source: {link}")
        sources[task] = str(src)
    return sources


def command(old, batch, seed, data):
    cmd = list(old)
    cmd[2] = str(batch / "runtime/train.py")
    cmd[cmd.index("cmapss-v2")] = "cmapss-full"
    folder = batch / f"seed{seed}"
    for flag, value in {"--epochs": EPOCHS, "--gpu": "auto", "--save-root": folder,
                        "--split-manifest": folder / "validation_manifest.json", "--data-root": data}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    return [*cmd, "--interim-test-epoch", str(INTERIM)]


def check_config(cfg, old, batch, seed, data, name):
    folder = batch / f"seed{seed}"
    if (old["name"] != name or old["seed"] != int(seed) or old["split_seed"] != int(seed)
            or old["tasks"] != list(reference.TASKS) or old["epochs"] != 100 or old["early_stopping"]
            or old["output_mode"] != "numeric_expectation" or old["selection_mode"] != "equal_relative"
            or old["sampling"] != "softmax_size" or old["teacher"]):
        raise ValueError(f"Unexpected original 012 run {name}/{seed}")
    expected = dict(old, tasks=list(TASKS), data_root=str(data), save_root=str(folder), gpu="auto",
                    split_manifest=str(folder / "validation_manifest.json"), epochs=EPOCHS, interim_test_epoch=INTERIM)
    if cfg != expected:
        changed = sorted(k for k in cfg.keys() | expected.keys() if k not in cfg or k not in expected or cfg[k] != expected[k])
        raise ValueError(f"013 configuration drift for {seed}/{name}: {changed}")


def check_manifest(manifest, full, ref):
    for task in TASKS:
        if manifest["tasks"][task] != (full if task == "cmapss-full" else ref)["tasks"][task]:
            raise ValueError(f"Changed data, normalization or split for {task}")
    old, new = ref["tasks"]["cmapss-v2"], manifest["tasks"]["cmapss-full"]
    if (any(old[key] != new[key] for key in ("train_engine_ids", "validation_engine_ids", "test_size"))
            or any(old["source_sha256"][k] != new["source_sha256"][k] for k in ("x_test.npy", "y_test.npy"))):
        raise ValueError("C-MAPSS engine membership or held-out test data changed")


def prepare(batch):
    from trcore.config import parse_config
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(batch)
    ref = reference.verify(reference.BATCH)
    full = read(FULL / "group_config.json")
    summary = read(reference.BATCH / "summary.json")
    runs = {(str(r["seed"]), r["method"]): Path(r["run_dir"]) for r in summary["runs"]}
    if not summary["complete"] or len(runs) != 12 or set(full["seeds"]) != set(ref["seeds"]):
        raise ValueError("Expected the four matching seeds of 006 and all 12 tests of 012")
    cfg, _ = parse_config(ref["seeds"]["42"]["commands"][METHODS[0]][3:])
    if (str(Path(sys.executable).absolute()) != ref["python_executable"]
            or dependency_info() != ref["library_versions"] or model_fingerprint(cfg) != ref["backbone_sha256"]):
        raise ValueError("012 environment or T5 changed")
    sources = data_links(DATA, full, ref)
    meta = read(DATA / "cmapss-full/summary.json")
    labels = np.load(DATA / "cmapss-full/y_train.npy").reshape(-1)
    if (meta["stride"] != 1 or len(labels) != 139798 or not np.array_equal(np.unique(labels), np.arange(126))
            or ref["numeric_rul_values"] != list(range(0, 126, 5))):
        raise ValueError("Expected 006 full windows, integer labels 0..125 and the 012 output grid")

    plan = {k: ref[k] for k in (
        "protocol", "early_stopping", "keep_checkpoints", "selection_mode", "selection_rul_reference",
        "backbone_sha256", "library_versions", "numeric_rul_values", "numeric_rul_token_ids",
        "python_executable", "launch_cwd", "child_env", "max_gpus", "concurrency_per_gpu",
        "launch_stagger_seconds", "failure_policy", "methods", "output_modes", "expected_runs", "tep_summary_sha256")}
    plan.update(batch_name=batch.name, batch_dir=str(batch), created=now(), epochs=EPOCHS,
                interim_test_epoch=INTERIM, tasks=list(TASKS), reference_batch=str(reference.BATCH),
                reference_sha256=digest(reference.BATCH / "group_config.json"), full_batch=str(FULL),
                full_sha256=digest(FULL / "group_config.json"), data_root=str(DATA), data_sources=sources,
                full_summary_sha256=digest(DATA / "cmapss-full/summary.json"), seeds={}, runtime_sha256={},
                idle_policy=dict(stable_samples=1, poll_seconds=10, max_used_mib=1024, min_free_mib=90000,
                                 max_util_pct=5, min_launch_free_mib=ref["idle_policy"]["min_launch_free_mib"]),
                allowed_config_differences=["tasks", "epochs", "interim_test_epoch", "data_root",
                                            "save_root", "split_manifest", "gpu"])

    with TemporaryDirectory(dir=batch.parent, prefix=".batch013-") as tmp:
        stage = Path(tmp) / batch.name
        for rel in sorted(ref["runtime_sha256"].keys() | UPDATES):
            source = (ROOT if rel in UPDATES else reference.BATCH / "runtime") / rel
            file = stage / "runtime" / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, file)
            plan["runtime_sha256"][rel] = digest(file)
        shutil.copy2(DATA / "tep/summary.json", stage / "tep_summary.json")
        shutil.copy2(DATA / "cmapss-full/summary.json", stage / "cmapss_full_summary.json")
        checks = []
        for seed, lane in ref["seeds"].items():
            folder = stage / f"seed{seed}"
            folder.mkdir()
            old = reference.BATCH / folder.name / "validation_manifest.json"
            original = FULL / folder.name / "validation_manifest.json"
            if digest(original) != full["seeds"][seed]["split_sha256"] or digest(old) != lane["split_sha256"]:
                raise ValueError(f"Reference split changed for {seed}")
            split = build_manifest(DATA, TASKS, cfg.validation_ratio, int(seed))
            check_manifest(split, read(original), read(old))
            manifest = folder / "validation_manifest.json"
            write(manifest, split)
            sizes = [split["tasks"][task]["train_size"] for task in TASKS]
            sampler = TaskBatchSampler(sizes, cfg.batch_size, int(seed), cfg.sampling)
            commands = {}
            for name in METHODS:
                run = runs[seed, name]
                if (digest(run / "validation_manifest.json") != lane["split_sha256"]
                        or read(run / "backbone_sha256.json") != plan["backbone_sha256"]):
                    raise ValueError(f"Inconsistent 012 reference {run}")
                commands[name] = command(lane["commands"][name], batch, seed, DATA)
                checks.append((seed, name, commands[name], run))
            plan["seeds"][seed] = dict(order=list(METHODS), commands=commands, split_sha256=digest(manifest),
                                       steps_per_epoch=len(sampler), train_sizes=dict(zip(TASKS, sizes)),
                                       task_probabilities=dict(zip(TASKS, sampler.probabilities.tolist())))
            write(folder / "queue_status.json", dict(seed=int(seed), status="prepared", order=list(METHODS),
                  gpu=None, gpu_uuid=None, active_jobs={}, completed=[], failed=[], updated=now()))
            print(f"Seed {seed} train={sizes} steps/epoch={len(sampler)}", flush=True)

        def dry_run(item):
            seed, name, cmd, run = item
            dry = [*cmd[:2], str(stage / "runtime/train.py"), *cmd[3:], "--dry-run"]
            out = subprocess.check_output(dry, text=True, cwd=ref["launch_cwd"],
                                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                                               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"})
            actual = json.JSONDecoder().raw_decode(out)[0]
            check_config(actual, read(run / "config.json"), batch, seed, DATA, name)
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
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("013 plan changed")
    plan = read(batch / "group_config.json")
    data = Path(plan["data_root"])
    ref = Path(plan["reference_batch"])
    full = Path(plan["full_batch"])
    if (plan["batch_dir"] != str(batch) or plan["tasks"] != list(TASKS) or plan["methods"] != list(METHODS)
            or set(plan["seeds"]) != {"7", "42", "3407", "2025"} or plan["expected_runs"] != 12
            or plan["epochs"] != EPOCHS or plan["interim_test_epoch"] != INTERIM
            or plan["max_gpus"] != 4 or plan["concurrency_per_gpu"] != 3
            or digest(ref / "group_config.json") != plan["reference_sha256"]
            or digest(full / "group_config.json") != plan["full_sha256"]
            or digest(batch / "protocol_checks.json") != plan["protocol_checks_sha256"]
            or digest(data / "tep/summary.json") != plan["tep_summary_sha256"]
            or digest(data / "cmapss-full/summary.json") != plan["full_summary_sha256"]):
        raise ValueError("Invalid 013 reference, protocol or dataset")
    for task, path in plan["data_sources"].items():
        if not (data / task).samefile(path):
            raise ValueError(f"Data link changed for {task}")
    for rel, expected in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != expected:
            raise ValueError(f"Frozen file changed: {rel}")
    old = read(ref / "group_config.json")
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        st = read(folder / "queue_status.json")
        commands = {m: command(old["seeds"][seed]["commands"][m], batch, seed, data) for m in METHODS}
        if (st["seed"] != int(seed) or st["order"] != lane["order"] or lane["order"] != list(METHODS)
                or lane["commands"] != commands or digest(folder / "validation_manifest.json") != lane["split_sha256"]):
            raise ValueError(f"Invalid 013 queue for seed {seed}")
    return plan


def run(batch, resume):
    with (batch / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = verify(batch)
        markers = set()

        def refresh_interim(states, plan, seconds):
            # Publish each 100-epoch report while the original process continues to epoch 150.
            found = set(batch.glob("seed*/[0-9]*/at_100/progress.json"))
            if found != markers:
                try:
                    result = summarize(batch)
                except (OSError, ValueError) as error:
                    print(f"{now()} Interim report will retry: {error}", flush=True)
                else:
                    markers.clear()
                    markers.update(found)
                    print(f"{now()} 100-epoch tests: {result['at_100']['completed_runs']}/12", flush=True)
            time.sleep(seconds)

        result = queue.schedule(batch, plan, resume, report=summarize, wait=refresh_interim)
        if not (result["complete"] and result["at_100"]["complete"]):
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
    elif args.action == "run":
        run(batch, args.resume)
    elif args.action == "verify":
        print(f"Verified {verify(batch)['expected_runs']} runs")
    elif args.action == "summarize":
        summarize(batch)
        print((batch / "comparison.md").read_text())
    else:
        for seed in read(batch / "group_config.json")["seeds"]:
            st = read(batch / f"seed{seed}/queue_status.json")
            print(f"seed{seed} GPU={st['gpu']} {st['status']} active={list(st['active_jobs'])} "
                  f"completed={len(st['completed'])} failed={len(st['failed'])}")
        for horizon in (INTERIM, EPOCHS):
            summary = read(batch / f"at_{horizon}/summary.json")
            print(f"Through epoch {horizon}: {summary['completed_runs']}/12 tests")


if __name__ == "__main__":
    main()
