"""Read-only CPU audit of the prepared 015 data against archived 013/014 folds."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


FULL = "013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds"
V4 = "014_DataV4_NoES100_EqualRel_A_4seeds"
SOURCES = {"cwru-v4": V4, "cmapss-full": FULL, "tep-v4": V4}
TEST_SIZES = {"cwru-v4": 3611, "cmapss-full": 707, "tep-v4": 42000}
GPUS = {"7": 3, "2025": 4, "3407": 5, "42": 6}
SP = "A__shared_private_grouped_uv"
CODED = "A__shared_private_grouped_uv_coded"
METHODS = [SP, "A__lora1", "A__lora16", "A__ffn_cross_grouped_uv", "A__shared_private_grouped_uv_r3"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_hash(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    require(h.hexdigest() == expected, f"SHA256 mismatch for {path}")


def plan_at(batch):
    path = batch / "group_config.json"
    check_hash(path, read(batch / "group_config.sha256.json")["sha256"])
    return read(path)


def split_at(batch, plan, seed):
    path = batch / f"seed{seed}/validation_manifest.json"
    check_hash(path, plan["seeds"][seed]["split_sha256"])
    split = read(path)
    require(split["mode"] == "train_holdout" and split["seed"] == int(seed)
            and split["validation_ratio"] == 0.2
            and Path(split["data_root"]).resolve() == Path(plan["data_root"]).resolve(),
            f"Wrong split identity for {path}")
    return split["tasks"]


def check_files(folder, task, entry, full_summary_sha):
    """Hash the exact data consumed by training, once across all four seeds."""
    check_hash(folder / "summary.json", full_summary_sha if task == "cmapss-full" else entry["summary_sha256"])
    summary = read(folder / "summary.json")
    require(summary["array_sha256"] == entry["source_sha256"], f"{task} array hashes differ")
    for split, count in (("train", entry["source_size"]), ("test", entry["test_size"])):
        for prefix, shape in (("x", (count, 30, 28)), ("y", (count,))):
            path = folder / f"{prefix}_{split}.npy"
            check_hash(path, entry["source_sha256"][path.name])
            require(np.load(path, mmap_mode="r").shape == shape, f"Unexpected shape for {path}")
    if task == "cmapss-full":
        require(summary["stride"] == 1 and summary["subsets"] == ["FD001", "FD002", "FD003", "FD004"],
                "Expected full, stride-one FD001–004")
        for name, sha in summary["raw_sha256"].items():
            check_hash(Path(summary["raw_dir"]) / name, sha)
    else:
        check_hash(folder / "windows.csv", entry["windows_sha256"])
        if task == "tep-v4":
            check_hash(folder / "transform.npz", entry["transform_sha256"])


def check_fold(folder, task, seed, actual, source):
    # Full entry equality includes index order, omitted windows, scalers, engine
    # memberships and simulation IDs, even when two folds have identical sizes.
    tag = f"seed{seed}/{task}"
    if actual != source:
        diff = [k for k in actual.keys() | source.keys() if k not in actual or k not in source
                or actual[k] != source[k]]
        raise ValueError(f"{tag} differs from {SOURCES[task]} in {sorted(diff)}")
    if task != "cmapss-full":
        check_hash(folder / f"splits/seed{seed}.json", actual["split_sha256"])
    train, val = actual["train_indices"], actual["validation_indices"]
    omitted = actual.get("dropped_indices", [])
    require(sorted(train + val + omitted) == list(range(actual["source_size"]))
            and len(train) == actual["train_size"] and len(val) == actual["validation_size"]
            and actual["test_size"] == TEST_SIZES[task], f"{tag} invalid partition or size")
    labels = np.load(folder / "y_train.npy", mmap_mode="r")
    if task == "cmapss-full":
        r0 = float(np.std(labels[train], dtype=np.float64))
        require(math.isfinite(r0) and r0 > 0, f"{tag} invalid training RUL reference")
        return r0
    classes = 10 if task == "cwru-v4" else 21
    for y in (labels[train], labels[val], np.load(folder / "y_test.npy", mmap_mode="r")):
        values, counts = np.unique(y, return_counts=True)
        require(np.array_equal(values, np.arange(classes)), f"{tag} class labels changed")
        require(task != "tep-v4" or len(set(counts)) == 1, f"{tag} unbalanced TEP fold")


def verify(batch):
    batch = Path(batch).absolute()
    extended = (batch / "coded/group_config.json").is_file()
    plan = plan_at(batch / "coded" if extended else batch)
    methods = [*METHODS, CODED] if extended else METHODS
    original = plan_at(batch) if extended else plan
    root = Path(plan["data_root"])
    refs = {name: plan_at(batch.parent / name) for name in (FULL, V4)}
    require(plan["tasks"] == list(SOURCES) and plan["test_sizes"] == TEST_SIZES
            and set(plan["seeds"]) == set(GPUS) and plan["methods"] == methods
            and plan["expected_runs"] == len(methods) * len(GPUS) and plan["epochs"] == 100
            and plan["concurrency_per_gpu"] == 5
            and plan["selection_rul_reference"] == 0, "Unexpected 015 experiment design")
    results = {}
    for seed, gpu in GPUS.items():
        lane = plan["seeds"][seed]
        tasks = split_at(batch, plan, seed)
        parent = {name: split_at(batch.parent / name, ref, seed) for name, ref in refs.items()}
        require(set(tasks) == set(SOURCES) and set(lane["commands"]) == set(methods)
                and lane["gpu"] == gpu and lane["gpu_uuid"] == refs[V4]["seeds"][seed]["gpu_uuid"],
                f"Unexpected tasks, methods or GPU for seed{seed}")
        if extended:
            commands = original["seeds"][seed]["commands"]
            coded = list(commands[SP])
            coded[2] = str(batch / "runtime_coded/train.py")
            coded[coded.index("--name") + 1] = CODED
            coded.extend(["--ffn-closure-code", "stack_sign"])
            require(lane["commands"] == {**commands, CODED: coded},
                    f"Extended 015 command drift for seed{seed}")
        for task, name in SOURCES.items():
            source = parent[name][task]
            if not results:
                check_files(root / task, task, source, refs[FULL]["full_summary_sha256"])
            value = check_fold(root / task, task, seed, tasks[task], source)
            if task == "cmapss-full":
                r0 = value
        for name, cmd in lane["commands"].items():
            options = {"--batch-size": "64", "--split-seed": seed, "--seed": seed,
                       "--sampling": "softmax_size", "--epochs": "100", "--name": name}
            start = cmd.index("--tasks") + 1
            require(all(cmd[cmd.index(k) + 1] == v for k, v in options.items())
                    and cmd[start:start + 3] == list(SOURCES)
                    and root.samefile(cmd[cmd.index("--data-root") + 1])
                    and (batch / f"seed{seed}/validation_manifest.json").samefile(
                        cmd[cmd.index("--split-manifest") + 1]), f"Wrong data command seed{seed}/{name}")
        sizes = {t: tasks[t]["train_size"] for t in SOURCES}
        total = sum(sizes.values())
        steps = math.ceil(total / 64)
        weights = {t: math.exp(n / total) for t, n in sizes.items()}
        probs = {t: w / sum(weights.values()) for t, w in weights.items()}
        require(lane["train_sizes"] == sizes and lane["steps_per_epoch"] == steps
                and lane["task_probabilities"].keys() == probs.keys()
                and all(math.isclose(lane["task_probabilities"][t], p, rel_tol=1e-12)
                        for t, p in probs.items()), f"Sampling mismatch for seed{seed}")
        results[seed] = dict(train_sizes=sizes, validation_sizes={t: tasks[t]["validation_size"] for t in SOURCES},
                             steps_per_epoch=steps, task_probabilities=probs, rul_reference=r0)
    return dict(verified=True, batch=batch.name, sources=SOURCES, test_sizes=TEST_SIZES, seeds=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    print(json.dumps(verify(parser.parse_args().batch), indent=2, allow_nan=False))
