"""Run the 016 joint small-model supplement in an isolated, reproducible directory."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from batch016_small_report import METHODS, SEEDS, summarize
from run_data_v2_comparison import now, read, smi, write
from trcore.config import Config, SMALL_METHODS, SMALL_TASKS, parse_config
from trcore.data import digest, load_data, TaskBatchSampler

ROOT = Path(__file__).absolute().parent
BATCH = (ROOT.parents[1] if ROOT.name == "runtime" and ROOT.parent.name == "small_models"
         else ROOT / "save/016_CWRUv4_FullCMAPSS_TEPv4_BF16_P24_NoES100_EqualRel_A_4seeds")
TREE = "small_xgboost"
REFERENCE = "A__ffn_cross_grouped_uv"
ORDER = ("small_ipo_vit", "small_transformer", "small_lstm", "small_1dcnn",
         "small_cnn", "small_mlp", "small_stat_mlp")
PARAMS = dict(zip(SMALL_METHODS, (35694, 225486, 92398, 408430, 601710, 118926, 32046)))
GPUS = {7: 3, 2025: 4, 3407: 5, 42: 6}


def source_plan(batch):
    if digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]:
        raise ValueError("Original 016 group configuration changed")
    src = read(batch / "group_config.json")
    if (set(src["seeds"]) != set(map(str, SEEDS))
            or digest(batch / "protocol_checks.json") != src["protocol_checks_sha256"]):
        raise ValueError("Invalid reference plan")
    return src


def configs(batch, src):
    """Change architecture and input handling only. Use the reference split and sampler."""
    checks = {row["seed"]: row["config"] for row in read(batch / "protocol_checks.json")
              if row["name"] == REFERENCE}
    result = {}
    for seed in SEEDS:
        lane = src["seeds"][str(seed)]
        cfg, _ = parse_config(lane["commands"][REFERENCE][3:])
        if (json.loads(json.dumps(cfg.to_dict())) != checks[seed] or cfg.seed != seed
                or cfg.split_seed != seed or cfg.gpu != lane["gpu_uuid"] or lane["gpu"] != GPUS[seed]
                or cfg.epochs != 100 or cfg.prompt_length != 24 or tuple(cfg.tasks) != SMALL_TASKS
                or cfg.early_stopping or cfg.selection_mode != "equal_relative"
                or cfg.train_precision != "bf16" or cfg.output_mode != "numeric_expectation"
                or cfg.batch_size != 64 or cfg.eval_batch_size != 128 or cfg.learning_rate != 3e-4
                or cfg.sampling != "softmax_size" or cfg.keep_checkpoints != 20
                or digest(cfg.split_manifest) != lane["split_sha256"]):
            raise ValueError(f"Reference configuration mismatch for seed {seed}")
        variants = {}
        for method in METHODS:
            args = dict(cfg.to_dict(), method=method, name=method, prompt_length=0,
                        save_root=str(batch / "small_models" / f"seed{seed}"))
            if method == TREE:
                args.update(device="cpu", gpu=None, train_precision="fp32", learning_rate=.03,
                            warmup_ratio=0., weight_decay=0., profile_flops=False)
            variants[method] = Config(**args).validate().to_dict()
        result[str(seed)] = variants
    return json.loads(json.dumps(result))


def preflight(src, jobs):
    """Run on real training and validation folds only. Do not score any test sample."""
    import torch
    import xgboost
    from torch.utils.data import Subset
    from trcore.engine import evaluate, seed_everything, training_autocast
    from trcore.data import Collator
    from trcore.model import dependency_info, load_model
    from trcore.small_xgb import tree_params

    if dependency_info() != src["library_versions"] or xgboost.__version__ != "3.2.0":
        raise ValueError("Use TR/.venv with the 016 dependencies and xgboost-cpu 3.2.0")
    for seed, variants in jobs.items():
        ref = src["seeds"][seed]
        cfg = Config(**variants[ORDER[0]])
        data, _, classes, width = load_data(cfg)
        sizes = {task: len(ds) for task, ds in data["train"].items()}
        sampler = TaskBatchSampler(list(sizes.values()), cfg.batch_size, cfg.seed, cfg.sampling)
        if (sizes != ref["train_sizes"] or len(sampler) != ref["steps_per_epoch"]
                or dict(zip(cfg.tasks, sampler.probabilities.tolist())) != ref["task_probabilities"]):
            raise ValueError(f"Sampling mismatch for seed {seed}")
        print(f"seed{seed} split and sampler verified {sizes}", flush=True)
    report = {}
    cpu = torch.device("cpu")
    for method in ORDER:
        cfg = Config(**dict(jobs["42"][method], device="cpu", gpu=None))
        seed_everything(cfg.seed)
        model, tokenizer = load_model(cfg, width)
        params = model.parameter_report()["trainable"]
        if params != PARAMS[method] or tokenizer is not None:
            raise ValueError(f"Unexpected model {method}, {params} parameters")
        collate = Collator(None, cfg)
        for ds in data["train"].values():
            model.zero_grad(set_to_none=True)
            with training_autocast(cpu, cfg.train_precision):
                loss = model(collate([ds[i] for i in range(8)]))["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        state = model.trainable_state()
        model.load_trainable_state(state)
        val = {task: Subset(ds, range(4)) for task, ds in data["validation"].items()}
        metrics = evaluate(model, val, collate, None, classes, cfg, cpu)
        if not all(metrics[t]["samples"] == 4 for t in cfg.tasks):
            raise ValueError("Incomplete validation smoke test")
        report[method] = {"params": params, "architecture": model.adapter_report}
        print(f"{method} {params:,} BF16 forward/backward, FP32 validation passed", flush=True)
    report[TREE] = tree_params(Config(**jobs["42"][TREE]))
    return report


def prepare(batch):
    src = source_plan(batch)
    folder = batch / "small_models"
    if folder.exists():
        raise FileExistsError(folder)
    jobs = configs(batch, src)
    check = preflight(src, jobs)
    files = [Path("trcore") / p.name for p in (ROOT / "trcore").glob("*.py")]
    files += [Path(name) for name in ("requirements.txt", "train.py", "evaluate.py", "batch015_report.py",
              "batch016_report.py", "run_data_v2_comparison.py", "batch016_small_report.py", Path(__file__).name)]
    with TemporaryDirectory(dir=batch, prefix=".small-") as tmp:
        staged = Path(tmp) / "small_models"
        runtime = staged / "runtime"
        (runtime / "trcore").mkdir(parents=True)
        for rel in files:
            shutil.copy2(ROOT / rel, runtime / rel)
        plan = dict(created=now(), expected_runs=len(METHODS) * len(SEEDS), configs=jobs,
                    original_plan_sha256=digest(batch / "group_config.json"),
                    reference_sha256=digest(batch / "tr3/per_seed.csv"),
                    runtime_sha256={str(p): digest(runtime / p) for p in files},
                    hardware={s: dict(gpu=v["gpu"], gpu_uuid=v["gpu_uuid"]) for s, v in src["seeds"].items()},
                    policy=src["idle_policy"], stagger=src["launch_stagger_seconds"],
                    max_neural_per_card=src["concurrency_per_gpu"], max_gpu6=4, order=ORDER)
        write(staged / "preflight.json", check)
        write(staged / "group_config.json", plan)
        write(staged / "group_config.sha256.json", {"sha256": digest(staged / "group_config.json")})
        staged.rename(folder)
    summarize(batch)


def verify(batch):
    root = batch / "small_models"
    src = source_plan(batch)
    plan = read(root / "group_config.json")
    if (digest(root / "group_config.json") != read(root / "group_config.sha256.json")["sha256"]
            or digest(batch / "group_config.json") != plan["original_plan_sha256"]
            or digest(batch / "tr3/per_seed.csv") != plan["reference_sha256"]
            or plan["configs"] != configs(batch, src) or tuple(plan["order"]) != ORDER
            or set(ORDER) != set(SMALL_METHODS) or set(METHODS) != {*ORDER, TREE}):
        raise ValueError("Inconsistent 016 or small model plan")
    for key, sha in plan["runtime_sha256"].items():
        if digest(root / "runtime" / key) != sha:
            raise ValueError(f"Frozen source changed {key}")
    return plan

def worker(batch, seed, method):
    plan = verify(batch)
    cfg = Config(**plan["configs"][seed][method]).validate()
    run = Path(cfg.save_root) / method
    if os.environ.get("CUDA_VISIBLE_DEVICES") != (cfg.gpu or ""):
        raise RuntimeError("Worker must expose exactly the assigned GPU or run on CPU")
    from trcore.engine import train
    write(run / "config.json", cfg.to_dict())
    write(run / "command.json", dict(argv=sys.argv, cwd=os.getcwd(), pid=os.getpid()))
    try:
        train(cfg, run)
    except BaseException as err:
        write(run / "failure.json", dict(type=type(err).__name__, message=str(err)))
        raise


def devices():
    rows = smi("3,4,5,6", "--query-gpu=index,uuid,memory.free")
    return {int(index): (uuid, int(free)) for index, uuid, free in rows}


def gpu_ready(obs, lane, policy, active, last, streak, plan):
    gpu = lane["gpu"]
    uuid, free = obs.get(gpu, ("", 0))
    if uuid != lane["gpu_uuid"] or free < policy["min_launch_free_mib"]:
        return 0, False
    cap = plan["max_neural_per_card"]
    if gpu == 6:
        cap = min(cap, plan["max_gpu6"])
    if (len(active) >= cap or time.time() - last < plan["stagger"]
            or any(not (p / "compute_profile.json").is_file() for p in active)):
        return 0, False
    return streak + 1, streak + 1 >= policy["stable_samples"]


def start(root, seed, method, plan, free=None):
    folder = root / f"seed{seed}"
    run = folder / method
    run.mkdir(parents=True)
    cfg = plan["configs"][seed][method]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=cfg["gpu"] or "",
               TR_CUDA_MEMORY_FRACTION="0.16", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               OMP_NUM_THREADS="4" if method == TREE else "1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    cmd = [sys.executable, "-Bu", str(root / "runtime" / Path(__file__).name),
           "worker", "--batch", str(root.parent), "--seed", seed, "--method", method]
    with (run / "train.log").open("a") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    write(run / "launch.json", dict(pid=proc.pid, started=time.time(), date=now(), free_mib=free, cmd=cmd))
    print(now(), seed, method, "started", proc.pid, "free MiB", free, flush=True)
    return proc


def live(run):
    if not (run / "launch.json").exists():
        return False
    launch = read(run / "launch.json")
    try:
        args = Path(f"/proc/{launch['pid']}/cmdline").read_bytes().decode().split("\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return args[1:len(launch["cmd"])] == launch["cmd"][1:]


def schedule(batch, plan):
    root = batch / "small_models"
    policy = plan["policy"]
    lanes = plan["hardware"]
    last = {s: 0. for s in lanes}
    good = {s: 0 for s in lanes}
    handles = {}
    previous = None
    for seed in lanes:
        for method in ORDER:
            launch = root / f"seed{seed}" / method / "launch.json"
            if launch.exists():
                last[seed] = max(last[seed], read(launch)["started"])
    while True:
        snapshot = {}
        try:
            obs = devices()
        except (subprocess.SubprocessError, ValueError, OSError) as exc:
            print(now(), "GPU check unavailable, holding GPU starts", exc, flush=True)
            obs = {}
        for seed, lane in lanes.items():
            folder = root / f"seed{seed}"
            folder.mkdir(exist_ok=True)
            pending, active, completed, failed = [], {}, [], []
            for method in (*ORDER, TREE):
                run = folder / method
                if not run.exists():
                    pending.append(method)
                    continue
                if run in handles and handles[run].poll() is not None:
                    del handles[run]
                if run in handles or live(run):
                    active[method] = read(run / "launch.json")["pid"]
                elif (run / "experiment_summary.json").is_file():
                    completed.append(method)
                else:
                    reason = read(run / "failure.json") if (run / "failure.json").exists() else {}
                    if "outofmemory" in reason.get("type", "").lower() and not (folder / (method + ".oom")).exists():
                        # Keep the whole first attempt and retry under lower concurrency.
                        run.rename(folder / (method + ".oom"))
                        pending.append(method)
                        last[seed] = time.time()
                    else:
                        if not reason:
                            write(run / "failure.json", dict(type="LostWorker", message="See train.log"))
                        failed.append(method)
            if TREE in pending:
                handles[folder / TREE] = start(root, seed, TREE, plan)
                active[TREE] = handles[folder / TREE].pid
                pending.remove(TREE)
            running = [folder / name for name in active if name != TREE]
            reduced = any(folder.glob("*.oom"))
            local = dict(plan, max_neural_per_card=1) if reduced else plan
            good[seed], ready = gpu_ready(obs, lane, policy, running, last[seed], good[seed], local)
            free = obs.get(lane["gpu"], ("", None))[1]
            if pending and ready:
                method = pending.pop(0)
                handles[folder / method] = start(root, seed, method, plan, free)
                active[method] = handles[folder / method].pid
                good[seed] = 0
                last[seed] = time.time()
            snapshot[seed] = dict(**lane, seed=int(seed), pending=pending, active_jobs=active,
                                  completed=completed, failed=failed, free_mib=free, updated=now())
            write(folder / "queue_status.json", snapshot[seed])
        finished = sum(len(x["completed"]) + len(x["failed"]) for x in snapshot.values())
        if previous != finished:
            result = summarize(batch)
            print(now(), "validated", result["completed_runs"], "failed", result["failed"], flush=True)
            previous = finished
        write(root / "scheduler.json", dict(pid=os.getpid(), updated=now(), lanes=snapshot,
                                           finished=finished == plan["expected_runs"]))
        if finished == plan["expected_runs"]:
            if not result["complete"]:
                raise RuntimeError("Some runs failed or did not pass the result checks")
            return
        time.sleep(policy["poll_seconds"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("prepare", "verify", "run", "worker", "status"))
    ap.add_argument("--batch", type=Path, default=BATCH)
    ap.add_argument("--seed", choices=[str(s) for s in SEEDS])
    ap.add_argument("--method", choices=METHODS)
    args = ap.parse_args()
    batch = args.batch.absolute()
    root = batch / "small_models"
    if args.action == "prepare":
        prepare(batch)
    elif args.action == "worker":
        worker(batch, args.seed, args.method)
    elif args.action == "run":
        script = root / "runtime" / Path(__file__).name
        if ROOT != script.parent:
            verify(batch)
            os.execv(sys.executable, [sys.executable, "-Bu", str(script), "run", "--batch", str(batch)])
        with (root / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            schedule(batch, verify(batch))
    elif args.action == "verify":
        print("Verified", verify(batch)["expected_runs"], "jobs")
    elif args.action == "status":
        if not (root / "scheduler.json").exists():
            print("Scheduler has not started")
            return
        for seed, lane in read(root / "scheduler.json")["lanes"].items():
            print(f"seed{seed} GPU{lane['gpu']} completed={lane['completed']} "
                  f"pending={lane['pending']} failed={lane['failed']}")
            for method, pid in lane["active_jobs"].items():
                p = root / f"seed{seed}" / method / "progress.json"
                record = read(p).get("last_epoch", {}) if p.exists() else {}
                print(" ", method, pid, "epoch", record.get("epoch", 0))


if __name__ == "__main__":
    main()
