"""Build TEP v3 21-class labels from the verified 012 window plan (CPU only).

Run from TR with .venv/bin/python -B data/data_processed_v3/scripts/prepare_tep_v3.py
Use --from-raw to reconstruct the 012 windows from local Rieth RData in scratch space.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from v3_common import digest as sha256, project_root as find_root, publish, SEEDS
import numpy as np

# Source file, index interval [lo, hi), distinct simulation IDs
SPLITS = {
    "train": ("train", 0, 12800, 400),
    "validation": ("train", 12800, 16000, 100),
    "test": ("test", 0, 2000, 500),
}
COPY = ("x_train.npy", "x_test.npy", "transform.npz", "windows.csv")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_labels(src, meta):
    """Check each window's file-local index, source trajectory and binary label."""
    labels = {"train": np.full(16000, -1, dtype=np.int64), "test": np.full(2000, -1, dtype=np.int64)}
    runs = {name: set() for name in SPLITS}
    pairs = {name: Counter() for name in SPLITS}
    faults = {name: set() for name in SPLITS}
    with (src / "windows.csv").open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            split = r["split"]
            target, lo, hi, _ = SPLITS[split]
            i, fault, run, start, end = (
                int(r[k]) for k in ("index", "faultNumber", "simulationRun", "start", "end")
            )
            if not (lo <= i < hi and labels[target][i] == -1 and 0 <= fault <= 20 and 1 <= run <= 500):
                raise ValueError(f"Invalid or duplicated window in {split}: {r}")
            if target == "train":
                valid_window = start in range(21, 501, 30)
            else:
                valid_window = 161 <= start <= 531 or 561 <= start <= 931
            if not valid_window or end != start + 29:
                raise ValueError(f"Unexpected window bounds in {split}: {r}")
            labels[target][i] = fault
            runs[split].add(run)
            # Exactly one normal and one fault for a given (simulation ID, start).
            pairs[split][run, start, fault > 0] += 1
            if fault:
                faults[split].add((run, fault))

    for split, (target, lo, hi, n_runs) in SPLITS.items():
        s = meta["splits"][split]
        n = hi - lo
        counts = Counter(labels[target][lo:hi].tolist())
        expected = {i: n // 40 for i in range(1, 21)}
        if (
            counts != {0: n // 2, **expected}
            or s["windows"] != n
            or s["positive"] != n // 2
            or s["negative"] != n // 2
            or s["fault_counts"] != {str(i): v for i, v in expected.items()}
            or s["simulation_runs"] != sorted(runs[split])
            or len(runs[split]) != n_runs
            or len(faults[split]) != n // 2
        ):
            raise ValueError(f"Incorrect 21-class counts or trajectory IDs in {split}")
        slots = pairs[split]
        if any(k != 1 or slots[r, t, not is_fault] != 1 for (r, t, is_fault), k in slots.items()):
            raise ValueError(f"Unpaired windows in {split}")
        if split == "test" and len({(r, t >= 561) for r, t, _ in slots}) != n_runs * 2:
            raise ValueError("Missing first- or second-half test windows")
        s["class_counts"] = {str(i): counts[i] for i in range(21)}
    if runs["train"] & runs["validation"]:
        raise ValueError("Shared training and validation simulation IDs")
    for target, y in labels.items():
        binary = np.load(src / f"y_{target}.npy", mmap_mode="r")
        if not np.array_equal(binary, y > 0):
            raise ValueError(f"Original labels disagree with faultNumber at {target} indices")
    return labels


def build(src, dst):
    meta = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    if (
        meta["dataset"] != "TEP Rieth 2017"
        or meta["preparation_seed"] != 42
        or meta["window_size"] != 30
        or meta["feature_count"] != 28
        or meta["audit"]["fit"] != "training_windows_only"
        or any(
            meta["audit"][k]
            for k in (
                "cross_split_duplicate_windows",
                "overlapping_windows_within_trajectory",
                "shared_training_validation_runs",
            )
        )
    ):
        raise ValueError(f"Unexpected input TEP protocol in {src}")
    hashes = dict(meta["array_sha256"])
    hashes.update({"windows.csv": meta["windows_sha256"], "transform.npz": meta["transform_sha256"]})
    if set(hashes) != set(COPY) | {"y_train.npy", "y_test.npy"}:
        raise ValueError("Unexpected TEP source files")
    for fn, expected in hashes.items():
        if sha256(src / fn) != expected:
            raise ValueError(f"Source checksum mismatch: {src / fn}")

    labels = read_labels(src, meta)
    dst.mkdir()
    meta.update(
        dataset="TEP Rieth 2017 v3",
        task="tep_v3",
        num_classes=21,
        class_names={str(i): "Normal" if i == 0 else f"Fault {i}" for i in range(21)},
        label_rule="Use faultNumber directly. 0 is normal, 1 through 20 are distinct faults.",
        primary_metric="macro_f1",
        source_binary_sha256=hashes,
        split_seeds=list(SEEDS),
        storage="Train and validation share x_train/y_train in this order.",
        test_policy="Official Testing. Two matched normal/fault pairs per simulation ID.",
        class_counts={s: stats["class_counts"] for s, stats in meta["splits"].items()},
    )
    meta["audit"]["binary_projection_matches_v2"] = True
    for fn in COPY:
        shutil.copyfile(src / fn, dst / fn)
        if sha256(dst / fn) != hashes[fn]:
            raise ValueError(f"Copy checksum mismatch: {fn}")
    for part, y in labels.items():
        x = np.load(dst / f"x_{part}.npy", mmap_mode="r")
        if x.dtype != np.float32 or x.shape != (len(y), 30, 28) or not np.isfinite(x).all():
            raise ValueError(f"Unexpected TEP features in {part}")
        filename = f"y_{part}.npy"
        np.save(dst / filename, y)
        meta["array_sha256"][filename] = sha256(dst / filename)
        meta[f"y_{part}_range"] = [0, 20]
        meta[f"y_{part}_dtype"] = str(y.dtype)
    save(dst / "summary.json", meta)
    manifest = dict(
        source_size=16000,
        train_indices=list(range(12800)),
        validation_indices=list(range(12800, 16000)),
        train_size=12800,
        validation_size=3200,
        test_size=2000,
        source_sha256=meta["array_sha256"],
        normalization=None,
        strategy="fixed_tep_simulation_run_holdout",
        window_size=30,
        summary_sha256=sha256(dst / "summary.json"),
        transform_sha256=meta["transform_sha256"],
        windows_sha256=meta["windows_sha256"],
        train_run_ids=meta["splits"]["train"]["simulation_runs"],
        validation_run_ids=meta["splits"]["validation"]["simulation_runs"],
        audit=meta["audit"],
    )
    (dst / "splits").mkdir()
    for seed in SEEDS:
        save(dst / "splits" / f"seed{seed}.json", dict(manifest, seed=seed))
    return meta


def prepare(project_root, output_dir=None, from_raw=False):
    root = find_root(project_root)
    target = Path(output_dir).absolute() if output_dir else root / "data/data_processed_v3/tep_v3"
    src = root / "data/data_processed_v2/tep"
    if target.is_symlink() or target.resolve() == src.resolve():
        raise ValueError(f"Expected a distinct TEP v3 output directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".tep-v3-") as scratch:
        if from_raw:
            src = Path(scratch) / "tep"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(root / "scripts/data-v2/prepare_tep.py"),
                    "--raw-dir",
                    str(root / "data/raw/tep_raw"),
                    "--output-dir",
                    str(src),
                ],
                check=True,
            )
        stage = Path(scratch) / "tep_v3"
        result = build(src, stage)
        publish(stage, target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--from-raw", action="store_true", help="Recreate the v2 window plan from local RData"
    )
    args = parser.parse_args()
    result = prepare(args.project_root, args.output_dir, args.from_raw)
    print("TEP v3  21 classes  [N, 30, 28]")
    for split, stats in result["splits"].items():
        print(
            f"{split}: {stats['windows']} windows, {stats['negative']} normal, "
            f"{stats['class_counts']['1']} per fault"
        )


if __name__ == "__main__":
    main()
