"""005: shared-private vs. core-bank UV; four paired, counterbalanced GPU lanes."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import shutil
from statistics import mean, stdev

from run_four_seed_comparison import BATCH as REFERENCE, COMMON, ROOT, now, read, smi, worker, write
from trcore.config import Config, parse_config
from trcore.data import digest

BATCH = ROOT / "save/005_LayerRouting_SharedPrivate_vs_CoreBank_UV_4seeds"
SHARED_PRIVATE, CORE_BANK = "shared_private_uv", "core_bank_uv"
BASELINE = "ffn_cross_uv"
METHODS = {method: ("--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "uv",
                    "--layer-routing", mode)
           for method, mode in ((SHARED_PRIVATE, "shared_private"), (CORE_BANK, "core_bank"))}
LANES = {7: (3, (SHARED_PRIVATE, CORE_BANK)), 42: (4, (CORE_BANK, SHARED_PRIVATE)),
         3407: (5, (SHARED_PRIVATE, CORE_BANK)), 2025: (6, (CORE_BANK, SHARED_PRIVATE))}
LOCATION_KEYS = {"name", "gpu", "save_root", "split_manifest"}
PAIR_KEY = "paired_core_bank_uv_minus_shared_private_uv"


def validate_alignment(config, reference):
    previous, current = Config(**reference).validate().to_dict(), config.to_dict()
    drift = sorted(k for k in previous.keys() | current.keys()
                   if k not in LOCATION_KEYS | {"layer_routing"} and previous.get(k) != current.get(k))
    if drift:
        raise ValueError(f"seed{config.seed} {config.name} would drift from 001 ffn_cross_uv: {drift}")


def prepare(batch=BATCH, gpus=(3, 4, 5, 6)):
    from trcore.data import load_data
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(f"Refusing to replace {batch}")
    if len(gpus) != len(LANES) or len(set(gpus)) != len(gpus) or any(gpu < 0 for gpu in gpus):
        raise ValueError("Specify four distinct nonnegative GPU indices")
    runtime = batch / "runtime"
    plan = {"protocol": "tr-clean-v1", "created": now(), "launch_cwd": str(ROOT),
            "reference_batch": str(REFERENCE), "reference_method": BASELINE,
            "library_versions": dependency_info(),
            "allowed_config_differences": sorted(LOCATION_KEYS | {"layer_routing"}),
            "idle_policy": {"stable_samples": 3, "poll_seconds": 15, "max_used_mib": 128, "util_pct": 0},
            "seeds": {}}
    for (seed, (_, order)), gpu in zip(LANES.items(), gpus, strict=True):
        [(uuid,)] = smi(gpu, "--query-gpu=uuid")
        prior, folder = REFERENCE / f"seed{seed}", batch / f"seed{seed}"
        references = list(prior.glob(f"[0-9]*_{BASELINE}_seed{seed}_*/config.json"))
        if len(references) != 1:
            raise ValueError(f"Expected exactly one 001 ffn_cross_uv config for seed{seed}, got {references}")
        reference = references[0]
        manifest = prior / "validation_manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        common = [*COMMON, "--seed", str(seed), "--split-seed", str(seed),
                  "--split-manifest", str(folder / manifest.name),
                  "--data-root", str(ROOT / "data"), "--model-path", str(ROOT / "models/t5-base"),
                  "--save-root", str(folder), "--gpu", uuid]
        commands = {}
        for method in order:
            flags = [*common, *METHODS[method], "--name", method]
            config, _ = parse_config(flags)
            validate_alignment(config, read(reference))
            if method == order[0]:
                load_data(config, manifest)  # Validate membership and source hashes before creating anything.
            commands[method] = [str(ROOT / ".venv/bin/python"), "-u", str(runtime / "train.py"), *flags]
        plan["seeds"][str(seed)] = {"gpu": gpu, "gpu_uuid": uuid, "order": order,
                                   "source_split": str(manifest), "split_sha256": digest(manifest),
                                   "reference_config": str(reference), "reference_config_sha256": digest(reference),
                                   "reference_run": str(reference.parent), "commands": commands}
    if len({lane["gpu_uuid"] for lane in plan["seeds"].values()}) != len(LANES):
        raise ValueError("GPU lanes must resolve to four distinct UUIDs")
    batch.mkdir(parents=True)
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt",
                     "run_four_seed_comparison.py", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)
    plan["runtime_sha256"] = {str(path.relative_to(runtime)): digest(path)
                              for path in sorted(runtime.rglob("*")) if path.is_file()}
    for seed, lane in plan["seeds"].items():
        folder = batch / f"seed{seed}"
        folder.mkdir()
        copied = folder / "validation_manifest.json"
        shutil.copy2(lane["source_split"], copied)
        if digest(copied) != lane["split_sha256"]:
            raise ValueError(f"Manifest changed during prepare: seed{seed}")
        write(folder / "queue_status.json", {"status": "prepared", "seed": int(seed), "gpu": lane["gpu"],
                                             "order": lane["order"], "completed": [], "updated": now()})
    write(batch / "group_config.json", plan)
    print(f"Prepared {batch}; no training started by prepare.")
    return plan


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def result_row(run, seed, method, gpu, **monitor):
    summary = read(run / "experiment_summary.json")
    row = {"seed": int(seed), "gpu": gpu, "method": method, "run_dir": str(run),
           "early_stopped": summary["early_stopped"], "best_epoch": summary["best_checkpoint"]["epoch"],
           "best_step": summary["best_checkpoint"]["step"], "epochs": summary["epochs_completed"],
           "steps": summary["optimizer_steps"], **monitor}
    for key in ("trainable_parameters", "peak_allocated_gib", "training_seconds",
                "mean_training_seconds_per_epoch", "mean_training_seconds_per_step",
                "training_loop_including_eval_save_seconds", "test_seconds", "total_experiment_seconds"):
        row[key] = summary[key]
    profile_path = run / "compute_profile.json"
    if profile_path.is_file():
        profile = read(profile_path)["tasks"]
        row["supported_fwd_bwd_gflops_per_step"] = sum(
            profile[task]["supported_forward_backward_flops"] * count
            for task, count in summary["task_steps"].items()) / row["steps"] / 1e9
    for task, metrics in summary["test_metrics"].items():
        row.update({f"{task}_{key}": value for key, value in metrics.items()})
    return row


def paired_delta(candidate, baseline):
    excluded = {"seed", "gpu", "external_gpu_samples", "gpu_query_errors"}
    return {"seed": candidate["seed"], **{
        key: value - baseline[key] for key, value in candidate.items()
        if key not in excluded and type(value) in (int, float) and type(baseline.get(key)) in (int, float)}}


def aggregate(rows):
    keys = sorted(set.intersection(*(set(row) for row in rows)) - {"seed", "gpu"})
    return {"n_seeds": len(rows), **{
        key: {"mean": mean(row[key] for row in rows),
              "sample_sd": stdev(row[key] for row in rows) if len(rows) > 1 else None}
        for key in keys if all(type(row[key]) in (int, float) for row in rows)}}


def summarize(plan, batch=BATCH):
    rows, pairs = [], []
    reference_pairs = {method: [] for method in METHODS}
    reference_rows, missing_reference = [], []
    for seed, lane in plan["seeds"].items():
        state = read(batch / f"seed{seed}/queue_status.json")
        seed_rows = {}
        for job in state["completed"]:
            row = result_row(Path(job["run_dir"]), seed, job["method"], state["gpu"],
                             external_gpu_samples=job["external_gpu_samples"], gpu_query_errors=job["gpu_query_errors"])
            rows.append(row)
            seed_rows[job["method"]] = row
        if set(seed_rows) == set(METHODS):
            pairs.append(paired_delta(seed_rows[CORE_BANK], seed_rows[SHARED_PRIVATE]))
        reference = Path(lane["reference_run"])
        if (reference / "experiment_summary.json").is_file():
            baseline = result_row(reference, seed, BASELINE, None)
            reference_rows.append(baseline)
            for method, row in seed_rows.items():
                reference_pairs[method].append(paired_delta(row, baseline))
        else:
            missing_reference.append(int(seed))
    if rows:
        write_csv(batch / "per_seed.csv", rows)
    if pairs:
        write_csv(batch / f"{PAIR_KEY}.csv", pairs)
    write(batch / "summary.json", {
        "complete": len(pairs) == len(plan["seeds"]), "runs": rows,
        "aggregate": {method: aggregate(values) for method in METHODS
                      if (values := [row for row in rows if row["method"] == method])},
        PAIR_KEY: {"per_seed": pairs, "aggregate": aggregate(pairs) if pairs else {}},
        "reference_001_ffn_cross_uv": {
            "scope": "Cross-batch reference only; paired by seed, GPUs and collection times may differ. Batch 001 is read-only.",
            "batch": plan["reference_batch"], "runs": reference_rows, "missing_seeds": missing_reference,
            "deltas": {f"{method}_minus_reference": {
                "per_seed": values, "aggregate": aggregate(values) if values else {}}
                for method, values in reference_pairs.items()}},
        "timing_note": "Within-seed methods share a GPU. Check co-tenancy samples and query errors; total time also depends on early stopping."})


def run(batch=BATCH):
    plan = read(batch / "group_config.json")
    for relative, expected in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / relative) != expected:
            raise ValueError(f"Frozen runtime changed: {relative}")
    for seed, lane in plan["seeds"].items():
        if read(batch / f"seed{seed}/queue_status.json")["status"] != "prepared":
            raise RuntimeError(f"Refusing to relaunch seed{seed}; all lanes must be prepared")
        if digest(batch / f"seed{seed}/validation_manifest.json") != lane["split_sha256"]:
            raise ValueError(f"Prepared manifest changed: seed{seed}")
        reference = Path(lane["reference_config"])
        if digest(reference) != lane["reference_config_sha256"]:
            raise ValueError(f"Reference config changed: seed{seed}")
        for command in lane["commands"].values():
            config, _ = parse_config(command[3:])
            validate_alignment(config, read(reference))
    failures = []
    with ThreadPoolExecutor(max_workers=len(plan["seeds"])) as pool:
        jobs = {pool.submit(worker, batch, int(seed), None): seed for seed in plan["seeds"]}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as error:
                failures.append((jobs[job], str(error)))
            summarize(plan, batch)
    if failures:
        raise RuntimeError(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run", "status", "summarize"):
        command = commands.add_parser(action)
        command.add_argument("--batch", type=Path, default=BATCH)
        if action == "prepare":
            command.add_argument("--gpus", type=int, nargs=4, default=[3, 4, 5, 6])
    args = parser.parse_args()
    batch = args.batch.absolute()
    if args.action == "prepare":
        prepare(batch, args.gpus)
    elif args.action == "run":
        run(batch)
    else:
        plan = read(batch / "group_config.json")
        if args.action == "summarize":
            summarize(plan, batch)
        else:
            for seed in plan["seeds"]:
                state = read(batch / f"seed{seed}/queue_status.json")
                print(f"seed{seed} GPU{state['gpu']} | {state['status']} | {state.get('method') or '-'} | "
                      f"{len(state['completed'])}/2 done | {state['updated']} | "
                      f"GPU: {state.get('gpu_observation', {})}")


if __name__ == "__main__":
    main()
