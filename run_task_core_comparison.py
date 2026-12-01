"""004: task-specific layer cores vs shared layer cores, serially on GPU 2."""
import shutil
import sys
from pathlib import Path

from run_budget_comparison import LOCATION_KEYS, summarize
from run_four_seed_comparison import BATCH as REFERENCE, COMMON, ROOT, now, read, smi, worker, write
from trcore.config import Config, parse_config

BATCH = ROOT / "save/004_TaskLayerCores_vs_Shared_GroupedUV_2seeds"
BASE, TASK = "shared_grouped_uv", "task_layer_grouped_uv"
ORDERS = {7: (BASE, TASK), 3407: (TASK, BASE)}


def prepare():
    [(uuid,)] = smi(2, "--query-gpu=uuid")
    runtime = BATCH / "runtime"
    plan = {"protocol": "tr-clean-v1", "created": now(), "launch_cwd": str(ROOT),
            "reference_batch": str(REFERENCE),
            "note": "One GPU, one job at a time. Only task_layer_cores differs within each seed.",
            "idle_policy": {"stable_samples": 3, "poll_seconds": 15, "max_used_mib": 128},
            "seeds": {}}
    for seed, order in ORDERS.items():
        prior = REFERENCE / f"seed{seed}"
        folder = BATCH / prior.name
        [reference] = prior.glob("*_ffn_cross_grouped_uv_seed*/config.json")
        previous = Config(**read(reference)).validate().to_dict()
        manifest = prior / "validation_manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        commands = {}
        for method in order:
            flags = [*COMMON, "--method", "matrix_tr", "--sharing", "ffn_cross", "--compute", "grouped_uv",
                     "--seed", str(seed), "--split-seed", str(seed), "--gpu", uuid,
                     "--split-manifest", str(folder / manifest.name),
                     "--model-path", str(ROOT / "models/t5-base"), "--data-root", str(ROOT / "data"),
                     "--save-root", str(folder), "--name", method,
                     "--task-layer-cores" if method == TASK else "--no-task-layer-cores"]
            config, _ = parse_config(flags)
            current = config.to_dict()
            differences = {k for k in previous.keys() | current.keys()
                           if k not in LOCATION_KEYS and previous.get(k) != current.get(k)}
            if differences != ({"task_layer_cores"} if method == TASK else set()):
                raise ValueError(f"Unexpected protocol drift: {differences}")
            commands[method] = [sys.executable, "-u", str(runtime / "train.py"), *flags]
        plan["seeds"][str(seed)] = {"gpu": 2, "gpu_uuid": uuid, "order": order,
                                   "source_split": str(manifest), "commands": commands}
    BATCH.mkdir()
    shutil.copytree(ROOT / "trcore", runtime / "trcore", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("train.py", "evaluate.py", "requirements.txt", "README.md",
                 "run_four_seed_comparison.py", "run_budget_comparison.py", Path(__file__).name):
        shutil.copy2(ROOT / name, runtime / name)
    for seed, lane in plan["seeds"].items():
        folder = BATCH / f"seed{seed}"
        folder.mkdir()
        shutil.copy2(lane["source_split"], folder / "validation_manifest.json")
        write(folder / "queue_status.json", {"status": "prepared", "seed": int(seed), "gpu": 2,
                                            "order": lane["order"], "completed": [], "updated": now()})
    write(BATCH / "group_config.json", plan)
    return plan


def main():
    plan = prepare()
    for seed in ORDERS:
        try:
            worker(BATCH, seed, finalize=None)
        finally:
            summarize(plan, BATCH, BASE, TASK)


if __name__ == "__main__":
    main()
