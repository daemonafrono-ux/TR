"""Pinned 010 A supplements: one job per GPU per model, alongside live jobs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import run_batch010_v2_outputs as original
from run_data_v2_comparison import ROOT, aggregate, now, read, result_row, write, write_csv
from trcore.data import digest

BASE = "A__shared_private_grouped_uv"
# Keep the original two seed-7 jobs in place. Seeds are paired by ID, not device.
CARDS = {"r3": {"7": 3, "42": 5, "3407": 4, "2025": 6},
         "shared_only": {"7": 3, "42": 6, "3407": 5, "2025": 4},
         "lstm": {"7": 5, "42": 3, "3407": 4, "2025": 6}}
EXTRAS = {"r3": ("A_TR_r3", BASE + "_r3", 3, 26000),
          "shared_only": ("A_TR_shared_only", "A__ffn_cross_grouped_uv", 3, 26000),
          "lstm": ("A_LSTM", "A__lstm", 5, 4096)}


def command(template, batch, seed, kind, uuid):
    cmd = list(template)
    cmd[2] = str(batch / "runtime/train.py")
    # 010 has two --tr-rank options. Always emit one unambiguous value.
    while "--tr-rank" in cmd:
        pos = cmd.index("--tr-rank")
        del cmd[pos:pos+2]
    if kind == "r3":
        cmd.extend(["--tr-rank", "3"])
    elif kind == "shared_only":
        cmd.extend(["--tr-rank", "4"])
        cmd[cmd.index("--layer-routing")+1] = "none"
    else:
        cmd[cmd.index("--method")+1] = "lstm"
        cmd[cmd.index("--layer-routing")+1] = "none"
    for flag, value in {"--name": EXTRAS[kind][1], "--gpu": uuid,
                        "--save-root": batch / f"seed{seed}"}.items():
        cmd[cmd.index(flag)+1] = str(value)
    return cmd


def check_config(cfg, ref, batch, seed, kind, uuid):
    fixed = dict(name=BASE, seed=int(seed), split_seed=int(seed), tr_rank=4, method="matrix_tr",
                 sharing="ffn_cross", compute="grouped_uv", layer_routing="shared_private",
                 output_mode="numeric_expectation", epochs=100, early_stopping=False,
                 selection_mode="equal_relative", tasks=["cwru-v2", "cmapss-v2", "psm-old"])
    if any(ref[k] != v for k, v in fixed.items()):
        raise ValueError(f"Unexpected 010 reference for seed {seed}")
    expected = dict(ref, name=EXTRAS[kind][1], save_root=str(batch / f"seed{seed}"), gpu=uuid)
    if kind == "r3":
        expected.update(tr_rank=3)
    elif kind == "shared_only":
        expected.update(layer_routing="none", task_layer_cores=False)
    else:
        expected.update(method="lstm", layer_routing="none")
    if cfg != expected:
        diff = [k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k)]
        raise ValueError(f"Configuration drift from 010 for {kind}/{seed}: {diff}")


def prepare(batch, kind):
    from trcore.config import parse_config
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info

    if batch.exists():
        raise FileExistsError(batch)
    ref = original.verify(batch.parent)
    if str(Path(sys.executable).absolute()) != ref["python_executable"] or dependency_info() != ref["library_versions"]:
        raise ValueError("Use the Batch 010 environment")
    if kind in ("r3", "shared_only"):
        cfg, _ = parse_config(ref["seeds"]["7"]["commands"][BASE][3:])
        if model_fingerprint(cfg) != ref["backbone_sha256"]:
            raise ValueError("Backbone changed from 010")
    _, name, _, min_free = EXTRAS[kind]
    devices = {g["index"]: g["uuid"] for g in original.query_all_gpus()}
    plan = {k: ref[k] for k in ("protocol", "epochs", "early_stopping", "keep_checkpoints",
            "selection_mode", "selection_rul_reference", "tasks", "data_root", "python_executable",
            "launch_cwd", "child_env", "library_versions", "numeric_rul_values", "gpu_sample_seconds")}
    plan.update(kind=kind, batch_name=batch.name, batch_dir=str(batch), created=now(),
                reference_batch=str(batch.parent), reference_sha256=digest(batch.parent / "group_config.json"),
                reference_method=BASE, methods=[name], output_modes={"A": "numeric_expectation"},
                expected_runs=len(ref["seeds"]), seeds={}, gpu_map=CARDS[kind], max_gpus=4,
                concurrency_per_gpu=1, idle_policy=dict(poll_seconds=20, min_launch_free_mib=min_free))
    if kind in ("r3", "shared_only"):
        plan.update(tr_rank=3 if kind == "r3" else 4, backbone_sha256=ref["backbone_sha256"],
                    numeric_rul_token_ids=ref["numeric_rul_token_ids"])
    else:
        plan.update(model="Shared two-layer LSTM trained from scratch, no T5",
                    classification="4/2 logits, cross-entropy and argmax")
    if kind == "shared_only":
        # ~22 GiB for the PyTorch allocator on a 95,830 MiB H100 NVL.
        plan["child_env"] = dict(ref["child_env"], TR_CUDA_MEMORY_FRACTION="0.235")
        plan.update(launch_order=[6, 4, 3, 5], launch_stagger_seconds=25)
        plan["idle_policy"].update(poll_seconds=10, stable_samples=2)
    with TemporaryDirectory(dir=batch.parent, prefix=".prepare-010-") as tmp:
        stage = Path(tmp) / batch.name
        runtime = stage / "runtime"
        shutil.copytree(batch.parent / "runtime", runtime, ignore=shutil.ignore_patterns("__pycache__"))
        for filename in ("run_batch010_v2_outputs.py", Path(__file__).name):
            shutil.copy2(ROOT / filename, runtime / filename)
        if kind == "lstm":
            for src in [ROOT / "train.py", ROOT / "evaluate.py", *(ROOT / "trcore").glob("*.py")]:
                shutil.copy2(src, runtime / src.relative_to(ROOT))
        checks = []
        for seed, lane in ref["seeds"].items():
            gpu = CARDS[kind][seed]
            uuid = devices[gpu]
            state = read(batch.parent / f"seed{seed}/queue_status.json")
            run = Path(next(j["run_dir"] for j in state["completed"] if j["method"] == BASE))
            cfg4 = read(run / "config.json")
            if (digest(run / "validation_manifest.json") != lane["split_sha256"]
                    or read(run / "backbone_sha256.json") != ref["backbone_sha256"]):
                raise ValueError(f"Changed reference model or split for {seed}")
            cmd = command(lane["commands"][BASE], batch, seed, kind, uuid)
            out = subprocess.check_output([*cmd[:2], str(runtime / "train.py"), *cmd[3:], "--dry-run"],
                text=True, cwd=plan["launch_cwd"], env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
            cfg, _ = json.JSONDecoder().raw_decode(out)
            check_config(cfg, cfg4, batch, seed, kind, uuid)
            checks.append(dict(seed=int(seed), name=name, reference_run=str(run), config=cfg))
            plan["seeds"][seed] = dict(gpu=gpu, gpu_uuid=uuid, order=[name], commands={name: cmd},
                                       split_sha256=lane["split_sha256"])
            folder = stage / f"seed{seed}"
            folder.mkdir()
            write(folder / "queue_status.json", dict(seed=int(seed), status="prepared", order=[name],
                  gpu=gpu, gpu_uuid=uuid, active_jobs={}, completed=[], failed=[], updated=now(),
                  wait_reason="queued_on_fixed_gpu"))
        write(stage / "protocol_checks.json", checks)
        plan["protocol_checks_sha256"] = digest(stage / "protocol_checks.json")
        plan["runtime_sha256"] = {f.relative_to(runtime).as_posix(): digest(f)
                                  for f in sorted(runtime.rglob("*")) if f.is_file()}
        write(stage / "group_config.json", plan)
        write(stage / "group_config.sha256.json", {"sha256": digest(stage / "group_config.json")})
        stage.rename(batch)
    verify(batch)
    local_report(batch)
    print(f"Verified {len(checks)} runs of {name} on {CARDS[kind]}")


def verify(batch):
    ref = original.verify(batch.parent)
    plan = read(batch / "group_config.json")
    folder, name, initial, _ = EXTRAS[plan["kind"]]
    parallel = "gpu_map" in plan
    if (digest(batch / "group_config.json") != read(batch / "group_config.sha256.json")["sha256"]
            or digest(batch / "protocol_checks.json") != plan["protocol_checks_sha256"]
            or digest(batch.parent / "group_config.json") != plan["reference_sha256"]
            or plan["batch_dir"] != str(batch) or batch.name != folder
            or set(plan["seeds"]) != set(ref["seeds"]) or plan["methods"] != [name]):
        raise ValueError("Changed 010 supplement or parent")
    for rel, sha in plan["runtime_sha256"].items():
        if digest(batch / "runtime" / rel) != sha:
            raise ValueError(f"Frozen file changed: {rel}")
        if plan["kind"] in ("r3", "shared_only") and (rel.startswith("trcore/") or rel == "train.py"):
            if sha != ref["runtime_sha256"][rel]:
                raise ValueError(f"TR training code differs from 010: {rel}")
    if parallel and (plan["gpu_map"] != CARDS[plan["kind"]] or plan["max_gpus"] != 4
                     or len({s["gpu_uuid"] for s in plan["seeds"].values()}) != 4):
        raise ValueError("Unexpected multi-GPU plan")
    checks = {str(row["seed"]): row for row in read(batch / "protocol_checks.json")}
    for seed, lane in plan["seeds"].items():
        state = read(batch / f"seed{seed}/queue_status.json")
        gpu = plan["gpu_map"][seed] if parallel else initial
        uuid = lane["gpu_uuid"] if parallel else plan["gpu_uuid"]
        check = checks[seed]
        check_config(check["config"], read(Path(check["reference_run"]) / "config.json"),
                     batch, seed, plan["kind"], uuid)
        if (state["seed"] != int(seed) or lane["split_sha256"] != ref["seeds"][seed]["split_sha256"]
                or state["order"] != [name] or lane["gpu"] != gpu or lane["gpu_uuid"] != uuid
                or lane["commands"][name] != command(ref["seeds"][seed]["commands"][BASE],
                                                     batch, seed, plan["kind"], uuid)
                or any(state[k] != lane[k] for k in ("gpu", "gpu_uuid", "order"))):
            raise ValueError(f"Unexpected queue for {seed}")
    return plan


def dispatch(states, snapshot, streaks, plan, elapsed):
    """One job per physical card within this method, including adopted jobs."""
    busy = {st.get("gpu_uuid", plan.get("gpu_uuid")) for st in states.values() if st["active_jobs"]}
    policy = plan["idle_policy"]
    lanes = states.values()
    if "launch_order" in plan:
        lanes = sorted(lanes, key=lambda st: plan["launch_order"].index(st["gpu"]))
    for st in lanes:
        pending = original.unfinished(st)
        uuid = st.get("gpu_uuid", plan.get("gpu_uuid"))
        gpu = snapshot.get(uuid)
        if (not pending or uuid in busy or not gpu or gpu["index"] != st.get("gpu", plan.get("gpu"))
                or gpu["memory_free_mib"] < policy["min_launch_free_mib"]):
            streaks.pop(uuid, None)
            continue
        if "launch_order" in plan:
            streaks[uuid] = streaks.get(uuid, 0) + 1
            if (streaks[uuid] < policy["stable_samples"]
                    or min(elapsed.values(), default=float("inf")) < plan["launch_stagger_seconds"]):
                continue
        busy.add(uuid)
        yield st, pending[0]
        if "launch_order" in plan:
            return


def local_report(batch):
    plan = read(batch / "group_config.json")
    rows, failed = [], []
    for entry in read(batch / "protocol_checks.json"):
        seed = entry["seed"]
        state = read(batch / f"seed{seed}/queue_status.json")
        for job in state["completed"]:
            run = Path(job["run_dir"])
            if (read(run / "config.json") != entry["config"]
                    or digest(run / "validation_manifest.json") != plan["seeds"][str(seed)]["split_sha256"]
                    or read(run / "sampling.json") != read(Path(entry["reference_run"]) / "sampling.json")):
                raise ValueError(f"Protocol mismatch in {run}")
            rows.append(result_row(run, seed, job["method"], job["gpu"],
                                   gpu_query_errors=job.get("gpu_query_errors", 0)))
        failed.extend(dict(j, seed=seed) for j in state["failed"])
    total = plan["expected_runs"]
    result = dict(complete=len(rows) == total, finished=len(rows)+len(failed) == total,
                  completed_runs=len(rows), expected_runs=total, failed_runs=len(failed),
                  methods=plan["methods"], runs=rows, failed=failed, aggregate={plan["methods"][0]: aggregate(rows)})
    write_csv(batch / "per_seed.csv", rows)
    write(batch / "summary.json", result)
    return result


def report(batch):
    result = local_report(batch)
    # Cross-queue reporting is independent of the frozen training environment.
    plan = read(batch / "group_config.json")
    root = Path(plan["launch_cwd"])
    try:
        subprocess.run([plan["python_executable"], "-B", str(root / "refresh_batch010.py"),
                        str(batch.parent)], check=True, cwd=root, timeout=180,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Combined report needs refresh; per-seed results are safe: {exc}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify", "status", "summarize"))
    parser.add_argument("kind", choices=EXTRAS)
    parser.add_argument("--parent", type=Path, default=original.BATCH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = args.parent.absolute() / EXTRAS[args.kind][0]
    if args.action == "prepare":
        prepare(batch, args.kind)
    elif args.action == "verify":
        print(f"Verified {verify(batch)['expected_runs']} configs for {batch}")
    elif args.action == "status":
        for seed in read(batch / "group_config.json")["seeds"]:
            st = read(batch / f"seed{seed}/queue_status.json")
            print(f"GPU{st['gpu']} seed{seed} {st['status']} {st.get('training_pid')}")
    else:
        with (batch / ".scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = verify(batch)
            if args.action == "run":
                result = original.schedule(batch, plan, args.resume, dispatch=dispatch, report=report)
                if not result["complete"]:
                    raise SystemExit(2)
            else:
                print(report(batch)["completed_runs"], "completed")


if __name__ == "__main__":
    main()
