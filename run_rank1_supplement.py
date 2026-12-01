"""Append grouped TR rank1 to frozen batch 003, serially on GPUs 5 and 6."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
from threading import Lock

from run_budget_comparison import write_csv
from run_four_seed_comparison import ROOT, now, read, smi, worker, write

BATCH = ROOT / "save/003_LoRA1_vs_FFNcross_GroupedUV_4seeds"
METHOD = "ffn_cross_grouped_uv_rank1"
BASE = "ffn_cross_grouped_uv"
PLAN = "rank1_group_config.json"
STATUS = "rank1_queue_status.json"
LANES = {5: (3407, 7), 6: (2025, 42)}
SUMMARY_LOCK = Lock()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_flag(command, flag, value):
    result = list(command)
    if result.count(flag) != 1:
        raise ValueError(f"Expected exactly one {flag}")
    result[result.index(flag) + 1] = str(value)
    return result


def prepare():
    if (BATCH / PLAN).exists():
        raise FileExistsError(f"Already prepared: {BATCH / PLAN}")
    original = read(BATCH / "group_config.json")
    runtime = BATCH / "runtime"
    files = sorted(runtime.glob("*.py")) + sorted((runtime / "trcore").glob("*.py"))
    plan = {"protocol": original["protocol"], "created": now(), "launch_cwd": str(ROOT),
            "reference_plan": str(BATCH / "group_config.json"), "method": METHOD,
            "gpu_seed_order": {str(g): list(seeds) for g, seeds in LANES.items()},
            "idle_policy": original["idle_policy"],
            "runtime_sha256": {str(p): digest(p) for p in files}, "seeds": {},
            "note": "Existing 003 frozen runtime and manifests. Only tr_rank changes from 4 to 1; name/GPU identify supplemental jobs. Width=1, expected trainables=49345. Original jobs/results are retained."}
    for gpu, seeds in LANES.items():
        [(uuid,)] = smi(gpu, "--query-gpu=uuid")
        for seed in seeds:
            folder = BATCH / f"seed{seed}"
            state = read(folder / "queue_status.json")
            if state["status"] != "completed":
                raise RuntimeError(f"Original seed{seed} is not completed")
            [job] = [j for j in state["completed"] if j["method"] == BASE]
            previous = read(Path(job["run_dir"]) / "config.json")
            if (folder / STATUS).exists() or list(folder.glob(f"*_{METHOD}_seed{seed}_*")):
                raise FileExistsError(f"Rank1 artifacts already exist for seed{seed}")
            command = original["seeds"][str(seed)]["commands"][BASE]
            for flag, value in (("--tr-rank", 1), ("--name", METHOD), ("--gpu", uuid)):
                command = replace_flag(command, flag, value)
            output = subprocess.check_output([*command, "--dry-run"], cwd=ROOT, text=True)
            current, _ = json.JSONDecoder().raw_decode(output)
            differences = {k: {"before": previous.get(k), "after": current.get(k)}
                           for k in previous.keys() | current.keys() if previous.get(k) != current.get(k)}
            if set(differences) - {"tr_rank", "name", "gpu"} or current["tr_rank"] != 1:
                raise ValueError(f"Unexpected protocol change: {differences}")
            manifest = folder / "validation_manifest.json"
            if manifest.read_bytes() != (Path(job["run_dir"]) / "validation_manifest.json").read_bytes():
                raise ValueError(f"seed{seed} manifest differs from completed baseline")
            plan["seeds"][str(seed)] = {"gpu": gpu, "gpu_uuid": uuid, "order": [METHOD],
                "commands": {METHOD: command}, "reference_run": job["run_dir"],
                "config_differences": differences, "manifest": str(manifest),
                "manifest_sha256": digest(manifest), "original_gpu": state["gpu"]}
    # Validate all four jobs before writing any supplemental state.
    for seed, lane in plan["seeds"].items():
        write(BATCH / f"seed{seed}" / STATUS, {"status": "prepared", "seed": int(seed),
              "gpu": lane["gpu"], "order": [METHOD], "completed": [], "updated": now()})
    write(BATCH / PLAN, plan)
    print(f"Prepared four TR rank1 jobs in {BATCH}", flush=True)
    return plan


def verify(plan, seed):
    for path, expected in plan["runtime_sha256"].items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f"Frozen runtime changed: {path}")
    lane = plan["seeds"][str(seed)]
    if digest(Path(lane["manifest"])) != lane["manifest_sha256"]:
        raise RuntimeError(f"Split changed for seed{seed}")


def rank1_row(seed, state, job):
    run = Path(job["run_dir"])
    s = read(run / "experiment_summary.json")
    if s["status"] != "completed" or s["trainable_parameters"] != 49345:
        raise ValueError(f"Unexpected rank1 result: {run}")
    row = {"seed": int(seed), "gpu": state["gpu"], "method": METHOD, "run_dir": str(run),
           "best_epoch": s["best_checkpoint"]["epoch"], "best_step": s["best_checkpoint"]["step"],
           "epochs": s["epochs_completed"], "steps": s["optimizer_steps"],
           "external_gpu_samples": job["external_gpu_samples"], "gpu_query_errors": job["gpu_query_errors"]}
    for k in ("trainable_parameters", "peak_allocated_gib", "training_seconds",
              "mean_training_seconds_per_epoch", "mean_training_seconds_per_step",
              "training_loop_including_eval_save_seconds", "test_seconds", "total_experiment_seconds"):
        row[k] = s[k]
    profile = read(run / "compute_profile.json")["tasks"]
    row["supported_fwd_bwd_gflops_per_step"] = sum(
        profile[t]["supported_forward_backward_flops"] * n for t, n in s["task_steps"].items()
    ) / row["steps"] / 1e9
    for task, metrics in s["test_metrics"].items():
        row.update({f"{task}_{k}": v for k, v in metrics.items()})
    return row


def summarize():
    summary = read(BATCH / "summary.json")
    rows = [r for r in summary["runs"] if r["method"] != METHOD]
    plan = read(BATCH / PLAN)
    for seed in plan["seeds"]:
        state = read(BATCH / f"seed{seed}" / STATUS)
        rows.extend(rank1_row(seed, state, j) for j in state["completed"])
    summary["runs"] = rows
    values = [r for r in rows if r["method"] == METHOD]
    if values:
        summary["aggregate"][METHOD] = {"n_seeds": len(values), **{
            k: {"mean": mean(r[k] for r in values),
                "sample_sd": stdev(r[k] for r in values) if len(values) > 1 else None}
            for k, v in values[0].items() if isinstance(v, (int, float)) and k not in {"seed", "gpu"}}}
    summary["rank1_supplement"] = {"completed_seeds": len(values), "planned_seeds": 4,
        "method": METHOD, "plan": PLAN,
        "timing_note": "Rank1 runs later on GPUs 5/6; seed3407/2025 keep their original GPU, seed7/42 change GPU. Report each job's GPU; this is not an interleaved timing trial. Incomplete rank1 means are not matched four-seed comparisons."}
    summary["timing_note"] = ("Original LoRA1/TR4 pairs share a GPU. "
        "Rank1 supplement uses the per-run GPU shown in runs; see rank1_supplement for timing limitations. "
        "Lower time per step is better; total time also depends on early stopping. Check co-tenancy samples.")
    excluded = {"seed", "gpu", "external_gpu_samples", "gpu_query_errors"}
    for baseline in ("lora1", BASE):
        pairs = []
        for a in values:
            [b] = [r for r in rows if r["seed"] == a["seed"] and r["method"] == baseline]
            pairs.append({"seed": a["seed"], "baseline_gpu": b["gpu"], "candidate_gpu": a["gpu"],
                **{k: a[k] - b[k] for k in a if k not in excluded and isinstance(a[k], (int, float))}})
        key = f"paired_{METHOD}_minus_{baseline}"
        summary[key] = pairs
        if pairs:
            write_csv(BATCH / f"{key}.csv", pairs)
    write_csv(BATCH / "per_seed.csv", rows)
    write(BATCH / "summary.json", summary)


def run():
    with (BATCH / ".rank1_launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read(BATCH / PLAN)
        for seed in plan["seeds"]:
            if read(BATCH / f"seed{seed}" / STATUS)["status"] != "prepared":
                raise RuntimeError(f"Refusing to restart non-prepared seed{seed}")

        def lane_run(gpu, seeds):
            for seed in seeds:
                verify(plan, seed)
                worker(BATCH, seed, finalize=None, plan_filename=PLAN,
                       status_filename=STATUS, gpu_log_filename="rank1_gpu_samples.jsonl")
                with SUMMARY_LOCK:
                    summarize()

        failures = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(lane_run, int(g), seeds): g for g, seeds in plan["gpu_seed_order"].items()}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as error:
                    failures.append({"gpu": futures[future], "error": str(error)})
                    print(f"Rank1 lane failed: {failures[-1]}", flush=True)
        if failures:
            raise RuntimeError(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summarize", "status"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "run":
        run()
    elif args.action == "summarize":
        summarize()
    else:
        plan = read(BATCH / PLAN)
        for seed in plan["seeds"]:
            state = read(BATCH / f"seed{seed}" / STATUS)
            print(f"seed{seed} GPU{state['gpu']}: {state['status']} PID={state.get('training_pid')}")


if __name__ == "__main__":
    main()
