"""003: near-matched parameter budgets; paired sequential runs on four GPUs."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import shutil
from statistics import mean, stdev
import sys

from run_four_seed_comparison import BATCH as REFERENCE, COMMON, ROOT, now, read, smi, worker, write
from trcore.config import Config, parse_config

BATCH = ROOT / "save/003_LoRA1_vs_FFNcross_GroupedUV_4seeds"
LORA, TR = "lora1", "ffn_cross_grouped_uv"
METHODS = {LORA: ("--method", "lora1", "--lora-alpha", "2"),
           TR: ("--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv")}
LANES = {7: (3, (LORA, TR)), 42: (4, (TR, LORA)), 3407: (5, (LORA, TR)), 2025: (6, (TR, LORA))}
LOCATION_KEYS = {"name", "gpu", "save_root", "split_manifest"}


def prepare():
    runtime = BATCH / "runtime"
    plan = {"protocol": "tr-clean-v1", "created": now(), "launch_cwd": str(ROOT),
            "reference_batch": str(REFERENCE),
            "idle_policy": {"stable_samples": 3, "poll_seconds": 15, "max_used_mib": 128},
            "seeds": {}}
    for seed, (gpu, order) in LANES.items():
        [(uuid,)] = smi(gpu, "--query-gpu=uuid")
        prior = REFERENCE / f"seed{seed}"
        folder = BATCH / prior.name
        [reference] = prior.glob(f"[0-9]*_{TR}_seed{seed}_*/config.json")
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
            commands[method] = [sys.executable, "-u", str(runtime / "train.py"), *flags]
            if method == TR:
                previous, current = Config(**read(reference)).validate().to_dict(), config.to_dict()
                drift = [k for k in previous.keys() | current.keys()
                         if k not in LOCATION_KEYS and previous.get(k) != current.get(k)]
                if drift:
                    raise ValueError(f"seed{seed} grouped UV would drift from 001: {drift}")
        plan["seeds"][str(seed)] = {"gpu": gpu, "gpu_uuid": uuid, "order": order,
                                   "source_split": str(manifest), "commands": commands}
    BATCH.mkdir()
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "evaluate.py", "README.md", "requirements.txt",
                     "run_four_seed_comparison.py", Path(__file__).name):
        shutil.copy2(ROOT / filename, runtime / filename)
    for seed, lane in plan["seeds"].items():
        folder = BATCH / f"seed{seed}"
        folder.mkdir()
        shutil.copy2(lane["source_split"], folder / "validation_manifest.json")
        write(folder / "queue_status.json", {"status": "prepared", "seed": int(seed), "gpu": lane["gpu"],
                                             "order": lane["order"], "completed": [], "updated": now()})
    write(BATCH / "group_config.json", plan)
    return plan


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def summarize(plan, batch=BATCH, baseline=LORA, candidate=TR):
    methods = (baseline, candidate)
    pair_key = "paired_grouped_uv_minus_lora1" if methods == (LORA, TR) else f"paired_{candidate}_minus_{baseline}"
    rows, pairs = [], []
    for seed in plan["seeds"]:
        state = read(batch / f"seed{seed}/queue_status.json")
        seed_rows = {}
        for job in state["completed"]:
            run = Path(job["run_dir"])
            s = read(run / "experiment_summary.json")
            row = {"seed": int(seed), "gpu": state["gpu"], "method": job["method"],
                   "run_dir": str(run), "best_epoch": s["best_checkpoint"]["epoch"],
                   "best_step": s["best_checkpoint"]["step"], "epochs": s["epochs_completed"],
                   "steps": s["optimizer_steps"], "external_gpu_samples": job["external_gpu_samples"],
                   "gpu_query_errors": job["gpu_query_errors"]}
            for k in ("trainable_parameters", "peak_allocated_gib", "training_seconds",
                      "mean_training_seconds_per_epoch", "mean_training_seconds_per_step",
                      "training_loop_including_eval_save_seconds", "test_seconds", "total_experiment_seconds"):
                row[k] = s[k]
            profile = read(run / "compute_profile.json")["tasks"]
            row["supported_fwd_bwd_gflops_per_step"] = sum(
                profile[t]["supported_forward_backward_flops"] * count
                for t, count in s["task_steps"].items()) / row["steps"] / 1e9
            for task, metrics in s["test_metrics"].items():
                row.update({f"{task}_{k}": v for k, v in metrics.items()})
            rows.append(row)
            seed_rows[job["method"]] = row
        if set(seed_rows) == set(methods):
            a, b = seed_rows[candidate], seed_rows[baseline]
            excluded = {"seed", "gpu", "method", "external_gpu_samples", "gpu_query_errors"}
            pairs.append({"seed": int(seed), "gpu": state["gpu"], **{
                k: a[k] - b[k] for k in a if k not in excluded and isinstance(a[k], (int, float))}})
    if rows:
        write_csv(batch / "per_seed.csv", rows)
    if pairs:
        write_csv(batch / f"{pair_key}.csv", pairs)
    if len(pairs) != len(plan["seeds"]):
        return
    aggregate = {}
    for method in methods:
        values = [r for r in rows if r["method"] == method]
        aggregate[method] = {"n_seeds": len(values), **{
            k: {"mean": mean(r[k] for r in values), "sample_sd": stdev(r[k] for r in values)}
            for k, v in values[0].items() if isinstance(v, (int, float)) and k not in {"seed", "gpu"}}}
    write(batch / "summary.json", {"runs": rows, "aggregate": aggregate, pair_key: pairs,
                                  "timing_note": "Paired on the same GPU. Lower training time per step is better; total time also depends on early stopping. Check co-tenancy samples."})


def main():
    plan = prepare()
    failures = []
    with ThreadPoolExecutor(max_workers=len(LANES)) as pool:
        jobs = {pool.submit(worker, BATCH, seed, None): seed for seed in LANES}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as error:
                failures.append((jobs[job], str(error)))
            summarize(plan)
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
