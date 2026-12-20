"""Build the balanced 21-class TEP v4 benchmark from the four Rieth RData files.

From TR, run .venv/bin/python -B scripts/data-v4/prepare_tep_v4.py
Add --check-only for a read-only audit of the prepared files and input hashes.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

# v3_common hides CUDA and limits numerical libraries to one thread before NumPy.
ROOT = next(p for p in (*Path(__file__).absolute().parents, Path.cwd())
            if (p / "scripts/data-v2/prepare_tep.py").is_file())
sys.path[:0] = [str(ROOT / "scripts/data-v2"), str(ROOT / "scripts/data-v3")]
from v3_common import SEEDS, digest, publish, require
from common import verify_arrays, write_json
from prepare_tep import (DOI, FEATURES, FILES, LENGTH, PREFIX, SPLITS, WIDTH, WINDOW,
                         check_file, collect, cross_duplicates, project)
del sys.path[:2]
import numpy as np


TASK = "tep-v4"
SEED, CLASSES, QUARTERS = 42, 21, 4
RUN_COUNTS = {"train": 400, "validation": 100, "test": 500}
FIELDS = ["split", "index", "faultNumber", "simulationRun", "start", "end", "quarter", "source"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bounds(split):
    source = "Testing" if split == "test" else "Training"
    width = (LENGTH[source] - PREFIX[source]) // QUARTERS
    return source, PREFIX[source] + 1, width


def window_plan():
    """Use the v2/v3 run partition. Draw each start before accessing any measurements."""
    rng = np.random.default_rng(SEED)
    dev = rng.permutation(np.arange(1, 501))
    groups = {"train": dev[:400], "validation": dev[400:], "test": rng.permutation(np.arange(1, 501))}
    plans = {}
    for split, ids in groups.items():
        _, first, width = bounds(split)
        # All 21 trajectories of a run have identical offsets, including the normal control.
        starts = first + width * np.arange(QUARTERS) + rng.integers(
            0, width - WINDOW + 1, size=(len(ids), QUARTERS))
        rows = np.column_stack((np.tile(np.arange(CLASSES), len(ids) * QUARTERS),
                                np.repeat(ids, QUARTERS * CLASSES),
                                np.repeat(starts.ravel(), CLASSES)))
        plans[split] = rng.permutation(rows)
    return plans


def audit_plan(plans):
    stats = {}
    for split, count in RUN_COUNTS.items():
        source, first, width = bounds(split)
        rows = plans[split]
        require(rows.shape == (count * QUARTERS * CLASSES, 3), f"Incorrect window count for {split}")
        fault, run, start = rows.T
        q, offset = np.divmod(start - first, width)
        require(np.all((q >= 0) & (q < QUARTERS) & (offset + WINDOW <= width)),
                f"Out-of-bounds window in {split}")
        ids = np.unique(run)
        require(len(ids) == count and ids.min() >= 1 and ids.max() <= 500, f"Invalid {split} run IDs")
        # One window per (run, quarter, class), contained wholly in its quarter.
        # This also proves disjointness on each physical trajectory.
        ordered = rows[np.lexsort((fault, q, run))].reshape(count, QUARTERS, CLASSES, 3)
        require(np.all(ordered[..., 0] == np.arange(CLASSES))
                and np.all(ordered[..., 1] == ids[:, None, None])
                and np.all((ordered[..., 2] - first) // width == np.arange(QUARTERS)[:, None])
                and np.all(ordered[..., 2] == ordered[:, :, :1, 2]),
                f"Missing, overlapping or unmatched trajectory windows in {split}")
        counts = {str(i): int(v) for i, v in enumerate(np.bincount(fault))}
        stats[split] = dict(source=source, windows=len(rows), simulation_runs=ids.tolist(),
                            class_counts=counts, trajectories=count * CLASSES,
                            quarter_bounds=[[first + i * width, first + (i + 1) * width - 1]
                                            for i in range(QUARTERS)])
    require(not set(stats["train"]["simulation_runs"]) & set(stats["validation"]["simulation_runs"]),
            "Validation shares Training simulation IDs with train")
    return stats


def window_rows(plans):
    yield FIELDS
    for split in SPLITS:
        source, first, width = bounds(split)
        offset = len(plans["train"]) if split == "validation" else 0
        for i, (fault, run, start) in enumerate(plans[split], offset):
            yield [split, i, fault, run, start, start + WINDOW - 1, 1 + (start - first) // width, source]


def manifest(meta, summary_hash):
    n, v = meta["train_windows"], meta["validation_windows"]
    return dict(source_size=n + v, train_indices=list(range(n)), validation_indices=list(range(n, n + v)),
                train_size=n, validation_size=v, test_size=meta["test_windows"], normalization=None,
                source_sha256=meta["array_sha256"], summary_sha256=summary_hash,
                windows_sha256=meta["windows_sha256"], transform_sha256=meta["transform_sha256"],
                train_run_ids=meta["splits"]["train"]["simulation_runs"],
                validation_run_ids=meta["splits"]["validation"]["simulation_runs"],
                strategy="fixed_tep_simulation_run_holdout", window_size=WINDOW, audit=meta["audit"])


def describe(root, out, hashes, plans):
    """Recreate all metadata from the deterministic plan and the on-disk features."""
    stats = audit_plan(plans)
    prior = root / "data/data_processed_v3/tep_v3/summary.json"
    if prior.is_file():
        old = read(prior)
        require(old["raw_sha256"] == hashes and all(
            old["splits"][s]["simulation_runs"] == stats[s]["simulation_runs"] for s in SPLITS),
            "Raw data or simulation run partition differs from TEP v3")
    with (out / "windows.csv").open(newline="", encoding="utf-8") as f:
        for row, expected in zip(csv.reader(f), window_rows(plans), strict=True):
            require(row == list(map(str, expected)), f"Window mismatch at {expected[:2]}")
    arrays = verify_arrays(out, classes=set(range(CLASSES)))
    features = {}
    for split in SPLITS:
        part = "test" if split == "test" else "train"
        start = len(plans["train"]) if split == "validation" else 0
        stop = start + len(plans[split])
        x, y = (np.load(out / f"{k}_{part}.npy", mmap_mode="r") for k in ("x", "y"))
        size = len(plans["test"]) if part == "test" else len(plans["train"]) + len(plans["validation"])
        require(x.shape == (size, WINDOW, WIDTH) and x.dtype == np.float32 and y.dtype == np.int64
                and np.array_equal(y[start:stop], plans[split][:, 0]), f"Incorrect array or labels in {split}")
        features[split] = x[start:stop]
    require(cross_duplicates(features) == 0, "Duplicate projected windows across splits")
    with np.load(out / "transform.npz", allow_pickle=False) as transform:
        ratio, basis = transform["explained_variance_ratio"], transform["components"]
        require(transform["columns"].tolist() == FEATURES and basis.shape == (WIDTH, len(FEATURES))
                and np.allclose(basis @ basis.T, np.eye(WIDTH), atol=1e-10)
                and all(transform[k].shape == (len(FEATURES),) and np.isfinite(transform[k]).all()
                        for k in ("mean", "std")) and np.all(transform["std"] > 0)
                and ratio.shape == (WIDTH,) and np.all(ratio > 0) and np.all(np.diff(ratio) <= 0)
                and ratio.sum() <= 1, "Invalid training transform")
        train = features["train"].reshape(-1, WIDTH)
        require(np.allclose(train.mean(0, dtype=np.float64), 0, atol=1e-6)
                and np.allclose(train.var(0, dtype=np.float64), ratio * len(FEATURES), rtol=1e-6),
                "Projected training statistics disagree with unwhitened PCA")
    return dict(
        task=TASK, dataset="TEP Rieth 2017 v4", source_doi=DOI, raw_sha256=hashes,
        num_classes=CLASSES, class_names={str(i): f"Fault {i}" if i else "Normal" for i in range(CLASSES)},
        label_rule="faultNumber directly, normal=0 and known faults=1..20", primary_metric="macro_f1",
        window_size=WINDOW, feature_count=WIDTH, sampling_minutes=3, excluded_prefix_samples=PREFIX,
        preparation_seed=SEED, split_seeds=list(SEEDS), numpy_version=np.__version__,
        sampling="One uniform 30-point window per post-onset quarter. All classes share starts within a run.",
        windows_per_trajectory=QUARTERS, index_rule="File index zero-based. Raw sample bounds one-based inclusive.",
        storage="Train then validation in *_train.npy. Official Testing is an independent simulation pool.",
        feature_transform="Standardize 52 channels using training means and population SDs, then unwhitened PCA.",
        explained_variance=float(ratio.sum()), splits=stats,
        class_counts={s: stats[s]["class_counts"] for s in SPLITS},
        train_windows=len(plans["train"]), validation_windows=len(plans["validation"]),
        test_windows=len(plans["test"]), windows_sha256=digest(out / "windows.csv"),
        transform_sha256=digest(out / "transform.npz"),
        audit=dict(fit="training_windows_only", fit_samples=len(train), shared_training_validation_runs=0,
                   overlapping_windows_within_trajectory=0, cross_split_duplicate_windows=0,
                   cross_split_duplicate_raw_windows=0, matched_starts_across_classes=True),
        **arrays)


def prepare(project_root=ROOT, output_dir=None, check_only=False):
    root = Path(project_root).absolute()
    target = Path(output_dir).absolute() if output_dir else root / "data/data_processed_v4" / TASK
    require(not target.is_symlink(), f"Unexpected output symlink: {target}")
    raw = root / "data/raw/tep_raw"
    hashes = {name: check_file(raw / name, name) for name in FILES}
    plans = window_plan()
    if check_only:
        meta = describe(root, target, hashes, plans)
        require(read(target / "summary.json") == meta, "TEP v4 summary or hashes differ")
        split = manifest(meta, digest(target / "summary.json"))
        for seed in SEEDS:
            require(read(target / "splits" / f"seed{seed}.json") == dict(split, seed=seed),
                    f"TEP split mismatch for seed {seed}")
        return meta

    audit_plan(plans)
    values = collect(raw, plans)
    require(cross_duplicates(values) == 0, "Duplicate raw windows across splits")
    features, transform = project(values)
    del values
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".tep-v4-") as tmp:
        out = Path(tmp) / TASK
        (out / "splits").mkdir(parents=True)
        for part, keys in (("train", SPLITS[:2]), ("test", SPLITS[2:])):
            np.save(out / f"x_{part}.npy", np.concatenate([features[k] for k in keys]))
            np.save(out / f"y_{part}.npy", np.concatenate([plans[k][:, 0] for k in keys]).astype(np.int64))
        np.savez(out / "transform.npz", **transform)
        with (out / "windows.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(window_rows(plans))
        meta = describe(root, out, hashes, plans)
        write_json(out / "summary.json", meta)
        split = manifest(meta, digest(out / "summary.json"))
        for seed in SEEDS:
            write_json(out / "splits" / f"seed{seed}.json", dict(split, seed=seed))
        print(f"{target}: {publish(out, target)}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    info = prepare(args.project_root, args.output_dir, args.check_only)
    for split, values in info["splits"].items():
        print(f"{split}: {values['windows']} windows ({values['class_counts']['0']} per class)")
    print(f"TEP v4 OK, training variance retained {info['explained_variance']:.4%}")
