"""Full paired 002 runs. One independent worker per physical GPU."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time

from run_four_seed_comparison import BATCH as REFERENCE, COMMON, ROOT, now, read, sample, smi, write

BATCH = ROOT / "save/002_SublayerTR_vs_BlockCross_UV_2seeds"
FLAGS = {"sublayer_uv": ("--method", "sublayer_tr"),
         "block_cross_uv": ("--method", "block_tr", "--block-sharing", "block_cross")}
JOBS = ((7, "sublayer_uv", 3), (7, "block_cross_uv", 4),
        (3407, "block_cross_uv", 5), (3407, "sublayer_uv", 6))


def run(seed, method, gpu):
    folder = BATCH / f"seed{seed}" / method
    folder.mkdir()
    [(uuid,)] = smi(gpu, "--query-gpu=uuid")
    lane = {"gpu": gpu, "gpu_uuid": uuid}
    cmd = [sys.executable, "-u", str(BATCH / "runtime/train.py"), *COMMON, *FLAGS[method],
           "--compute", "uv", "--seed", str(seed), "--split-seed", str(seed),
           "--split-manifest", str(folder.parent / "validation_manifest.json"),
           "--model-path", str(ROOT / "models/t5-base"), "--data-root", str(ROOT / "data"),
           "--name", method, "--save-root", str(folder), "--gpu", uuid]
    write(folder / "command.json", {"argv": cmd, **lane})
    status = folder / "status.json"
    write(status, {"status": "waiting", "time": now(), **lane})
    with (folder / "gpu_samples.jsonl").open("x") as log:
        idle = 0
        while idle < 3:
            obs = sample(lane, log, "wait", method)
            ok = "error" not in obs and not obs["pids"] and obs["memory_mib"] <= 128 and obs["util_pct"] == 0
            idle = idle + 1 if ok else 0
            if idle < 3:
                time.sleep(5)
        with (folder / "launch.log").open("x") as stream:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            write(status, {"status": "running", "pid": proc.pid, "time": now(), **lane})
            foreign = errors = 0
            while True:
                try:
                    code = proc.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    obs = sample(lane, log, "run", method, proc.pid)
                    foreign += bool(obs.get("external_pids"))
                    errors += "error" in obs
    if code:
        raise RuntimeError(f"{folder}: training exited {code}; see launch.log")
    [result] = folder.glob("[0-9]*_*/experiment_summary.json")
    s = read(result)
    row = {"seed": seed, "method": method, "gpu": gpu, "best_epoch": s["best_checkpoint"]["epoch"],
           "epochs": s["epochs_completed"], "steps": s["optimizer_steps"],
           "external_gpu_samples": foreign, "gpu_query_errors": errors}
    for key in ("trainable_parameters", "training_seconds", "mean_training_seconds_per_epoch",
                "mean_training_seconds_per_step", "total_experiment_seconds", "peak_allocated_gib"):
        row[key] = s[key]
    for task, metrics in s["test_metrics"].items():
        row.update({f"{task}_{key}": value for key, value in metrics.items()})
    write(status, {"status": "completed", "time": now(), "result": str(result), **lane})
    return row


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    BATCH.mkdir()  # Never overwrite a previous batch.
    runtime = BATCH / "runtime"
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("train.py", "evaluate.py", "requirements.txt", "README.md", "run_four_seed_comparison.py", Path(__file__).name):
        shutil.copy2(ROOT / name, runtime / name)
    for seed in {job[0] for job in JOBS}:
        target = BATCH / f"seed{seed}"
        target.mkdir()
        shutil.copy2(REFERENCE / target.name / "validation_manifest.json", target)
    rows, failed = [], []
    with ThreadPoolExecutor(max_workers=len(JOBS)) as pool:
        futures = {pool.submit(run, *job): job for job in JOBS}
        for future in as_completed(futures):
            seed, method, gpu = futures[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                failed.append(str(exc))
                write(BATCH / f"seed{seed}" / method / "status.json",
                      {"status": "failed", "gpu": gpu, "time": now(), "error": str(exc)})
            if rows:
                table(BATCH / "per_seed.csv", sorted(rows, key=lambda r: (r["seed"], r["method"])))
    if failed:
        raise RuntimeError(failed)
    aggregate = []
    for method in FLAGS:
        paired = [row for row in rows if row["method"] == method]
        aggregate.append({"method": method, "n_seeds": len(paired), **{
            key: mean(row[key] for row in paired) for key in paired[0] if key not in {"method", "seed", "gpu"}}})
    table(BATCH / "two_seed_mean.csv", aggregate)


if __name__ == "__main__":
    main()
