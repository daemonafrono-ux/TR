"""Build source-only FD001--003 training/validation and FD004 held-out test windows.

Arrays contain raw float32 features; each seed's split supplies the train-only
affine normalization to apply to training, validation and test alike. This file
never opens train_FD004.txt, nor the FD001--003 official test files.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (7, 42, 3407, 2025)
SOURCE_SUBSETS = ("FD001", "FD002", "FD003")
TARGET_SUBSET = "FD004"
WINDOW, DIM, RAW_DIM, CAP = 30, 28, 24, 125
SOURCE_SIZE, TEST_SIZE = 85770, 248
ARRAYS = ("x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy")
RAW_FILES = tuple(f"train_{s}.txt" for s in SOURCE_SUBSETS) + ("test_FD004.txt", "RUL_FD004.txt")
EXPECTED_ENGINES = {"FD001": 100, "FD002": 260, "FD003": 100, "FD004": 248}
DEFAULT_REFERENCE = ROOT / "save/013_FullCMAPSS_TEP_NoES150_EqualRel_A_4seeds"
CSV_FIELDS = ("split", "index", "subset", "engine_id", "start_cycle", "end_cycle",
              "padding_left", "raw_rul", "rul", "source_file")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def load_sources(raw_dir, reference_summary):
    """Allowlist five raw files; the target training trajectory is never read."""
    reference = read_json(reference_summary)
    require(reference["dataset"] == "C-MAPSS FULL (FD001-FD004)", "Expected the 013 FULL source")
    require([reference[k] for k in ("window_size", "stride", "rul_cap", "target_dim")]
            == [WINDOW, 1, CAP, DIM], "Reference FULL preprocessing protocol changed")
    hashes = {name: digest(raw_dir / name) for name in RAW_FILES}
    require(all(reference["raw_sha256"][name] == value for name, value in hashes.items()),
            "Raw files differ from the FULL reference")
    tracks = {"train": {}, "test": {}}
    for split, subsets in (("train", SOURCE_SUBSETS), ("test", (TARGET_SUBSET,))):
        for subset in subsets:
            raw = np.loadtxt(raw_dir / f"{split}_{subset}.txt", dtype=np.float32)
            require(raw.ndim == 2 and raw.shape[1] == 26 and np.isfinite(raw).all(),
                    f"Invalid raw shape or finite values: {split} {subset}")
            cuts = np.flatnonzero(np.diff(raw[:, 0])) + 1
            trajectories = np.split(raw, cuts)
            require(len(trajectories) == EXPECTED_ENGINES[subset], f"Wrong engine count: {subset}")
            for engine, rows in enumerate(trajectories, 1):
                require((rows[:, 0] == engine).all()
                        and np.array_equal(rows[:, 1], np.arange(1, len(rows) + 1)),
                        f"Invalid engine or cycle ordering: {split} {subset} {engine}")
                require(split == "test" or len(rows) >= WINDOW, "Source engine shorter than window")
                tracks[split][subset, engine] = np.pad(rows[:, 2:], ((0, 0), (0, DIM - RAW_DIM)))
    official = np.loadtxt(raw_dir / "RUL_FD004.txt", dtype=np.float32).reshape(-1)
    require(official.shape == (TEST_SIZE,) and np.isfinite(official).all()
            and (official >= 0).all() and np.array_equal(official, np.floor(official)),
            "Invalid FD004 official endpoint labels")
    return tracks, official, hashes, reference


def window_plans(tracks, official):
    """Yield deterministic engine blocks and audit rows without materializing windows."""
    for split in ("train", "test"):
        index = 0
        for (subset, engine), features in tracks[split].items():
            length = len(features)
            ends = range(WINDOW, length + 1) if split == "train" else (length,)
            records = []
            for end in ends:
                raw_rul = length - end if split == "train" else int(official[engine - 1])
                records.append(dict(split=split, index=index, subset=subset, engine_id=engine,
                                    start_cycle=max(1, end - WINDOW + 1), end_cycle=end,
                                    padding_left=max(0, WINDOW - end), raw_rul=raw_rul,
                                    rul=min(raw_rul, CAP), source_file=f"{split}_{subset}.txt"))
                index += 1
            yield split, (subset, engine), features, records
        require(index == (SOURCE_SIZE if split == "train" else TEST_SIZE),
                f"Unexpected {split} window count: {index}")


def make_splits(tracks, reference_batch, raw_hashes, reference):
    """Filter 013 memberships, then fit only source-domain training raw cycles."""
    ranges, offset = {}, 0
    for key, features in tracks["train"].items():
        size = len(features) - WINDOW + 1
        ranges[key] = range(offset, offset + size)
        offset += size
    require(offset == SOURCE_SIZE, "Wrong source pool size")
    splits, references = {}, {}
    all_keys = set(ranges)
    for seed in SEEDS:
        source = reference_batch / f"seed{seed}/validation_manifest.json"
        manifest = read_json(source)
        require(manifest["seed"] == seed and manifest["mode"] == "train_holdout"
                and manifest["validation_ratio"] == 0.2, f"Wrong reference split metadata: seed {seed}")
        ref = manifest["tasks"]["cmapss-full"]
        require(ref["source_sha256"] == reference["array_sha256"], "Reference FULL arrays changed")
        require(ref["strategy"] == "engine_holdout", "Expected engine-level reference split")
        require(all(ref["raw_sha256"][name] == raw_hashes[name] for name in RAW_FILES[:3]),
                f"Source raw hashes differ from seed {seed} reference")
        train_keys = {tuple(key) for key in ref["train_engine_ids"] if key[0] in SOURCE_SUBSETS}
        val_keys = {tuple(key) for key in ref["validation_engine_ids"] if key[0] in SOURCE_SUBSETS}
        require(not train_keys & val_keys and train_keys | val_keys == all_keys,
                f"Incomplete or overlapping source engines: seed {seed}")
        require(len(train_keys) == 368 and len(val_keys) == 92, "Unexpected source engine counts")
        train = [i for key in ranges if key in train_keys for i in ranges[key]]
        val = [i for key in ranges if key in val_keys for i in ranges[key]]
        require(train == [i for i in ref["train_indices"] if i < SOURCE_SIZE]
                and val == [i for i in ref["validation_indices"] if i < SOURCE_SIZE],
                "Filtered reference window indices disagree with engine membership")
        fit = np.concatenate([features for key, features in tracks["train"].items() if key in train_keys])
        # Preserve FULL's float32 population mean/std convention and raw-cycle weighting.
        mean, std = fit.mean(axis=0), fit.std(axis=0)
        std[std < 1e-8] = 1.0
        scale, shift = np.float32(1.0) / std, -mean / std
        require(np.isfinite(scale).all() and np.isfinite(shift).all() and (scale > 0).all(),
                f"Invalid source-only scaler: seed {seed}")
        references[str(seed)] = {"path": str(source.resolve()), "sha256": digest(source)}
        splits[seed] = {
            "seed": seed, "task": "cmapss-v4", "strategy": "source_domain_engine_holdout",
            "source_size": SOURCE_SIZE, "train_indices": train, "validation_indices": val,
            "train_size": len(train), "validation_size": len(val), "test_size": TEST_SIZE,
            "train_engine_ids": [list(k) for k in sorted(train_keys)],
            "validation_engine_ids": [list(k) for k in sorted(val_keys)],
            "reference_manifest": references[str(seed)],
            "normalization": {
                "fit": "raw cycles of FD001-FD003 training engines only, filtered from 013 per-seed split",
                "mean": mean.tolist(), "std": std.tolist(), "scale": scale.tolist(), "shift": shift.tolist(),
                "operation": "x * scale + shift, applied once to train/validation/test",
                "statistics_dtype": "float32", "ddof": 0, "minimum_std": 1e-8,
                "fit_raw_cycles": len(fit), "fit_engine_count": len(train_keys),
                "fit_subsets": list(SOURCE_SUBSETS), "target_domain_used": False,
            },
        }
    return splits, references


def expected_block(split, features):
    if split == "train":
        return np.lib.stride_tricks.sliding_window_view(features, WINDOW, axis=0).transpose(0, 2, 1)
    sample = features[-WINDOW:]
    if len(sample) < WINDOW:
        sample = np.pad(sample, ((WINDOW - len(sample), 0), (0, 0)), mode="edge")
    return sample[None]


def build_arrays(folder, tracks, official):
    arrays = {}
    for split, count in (("train", SOURCE_SIZE), ("test", TEST_SIZE)):
        arrays["x_" + split] = np.lib.format.open_memmap(
            folder / f"x_{split}.npy", mode="w+", dtype=np.float32, shape=(count, WINDOW, DIM))
        arrays["y_" + split] = np.lib.format.open_memmap(
            folder / f"y_{split}.npy", mode="w+", dtype=np.float32, shape=(count,))
    with (folder / "windows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for split, key, features, records in window_plans(tracks, official):
            start, stop = records[0]["index"], records[-1]["index"] + 1
            arrays["x_" + split][start:stop] = expected_block(split, features)
            arrays["y_" + split][start:stop] = [r["rul"] for r in records]
            writer.writerows(records)
    for array in arrays.values():
        array.flush()


def check(output_dir, raw_dir, reference_batch, reference_summary):
    """Recheck every stored window/label, four splits and train-only scaler against sources."""
    summary = read_json(output_dir / "summary.json")
    require(summary["task"] == "cmapss-v4" and summary["format_version"] == 1, "Wrong dataset format")
    require(summary["source_subsets"] == list(SOURCE_SUBSETS)
            and summary["target_subset"] == TARGET_SUBSET
            and summary["raw_files_read"] == list(RAW_FILES), "Domain isolation metadata changed")
    require(summary["window_size"] == WINDOW and summary["stride"] == 1
            and summary["rul_cap"] == CAP and summary["target_dim"] == DIM
            and summary["feature_storage"] == "raw_float32_zero_padded", "Stored protocol changed")
    tracks, official, raw_hashes, reference = load_sources(raw_dir, reference_summary)
    splits, references = make_splits(tracks, reference_batch, raw_hashes, reference)
    require(summary["raw_sha256"] == raw_hashes and summary["reference_manifests"] == references,
            "Source or reference manifest fingerprints differ")
    require(summary["reference_summary_sha256"] == digest(reference_summary), "Reference metadata changed")
    require(summary["script_sha256"] == digest(Path(__file__)), "Preparation script changed since generation")
    for name in ARRAYS:
        require(digest(output_dir / name) == summary["array_sha256"][name], f"Array checksum mismatch: {name}")
    require(digest(output_dir / "windows.csv") == summary["windows_sha256"], "Window metadata checksum mismatch")
    arrays = {name.removesuffix(".npy"): np.load(output_dir / name, mmap_mode="r", allow_pickle=False)
              for name in ARRAYS}
    for split, count in (("train", SOURCE_SIZE), ("test", TEST_SIZE)):
        for prefix, shape in (("x", (count, WINDOW, DIM)), ("y", (count,))):
            a = arrays[f"{prefix}_{split}"]
            require(a.shape == shape and a.dtype == np.float32, f"Array shape/dtype mismatch: {prefix}_{split}")
    tested_windows, padded_test = 0, 0
    with (output_dir / "windows.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(CSV_FIELDS), "Window audit schema changed")
        for split, key, features, records in window_plans(tracks, official):
            start, stop = records[0]["index"], records[-1]["index"] + 1
            require(np.array_equal(arrays["x_" + split][start:stop], expected_block(split, features)),
                    f"Window mismatch: {split} {key}")
            require(np.array_equal(arrays["y_" + split][start:stop], [r["rul"] for r in records]),
                    f"RUL mismatch: {split} {key}")
            for expected in records:
                require(next(reader, None) == {k: str(v) for k, v in expected.items()},
                        f"Window metadata mismatch at {split} {expected['index']}")
            tested_windows += len(records)
            padded_test += sum(r["padding_left"] > 0 for r in records if split == "test")
        require(next(reader, None) is None, "Unexpected trailing window metadata")
    for seed, expected in splits.items():
        path = output_dir / "splits" / f"seed{seed}.json"
        require(digest(path) == summary["split_sha256"][str(seed)], f"Split fingerprint mismatch: seed {seed}")
        require(read_json(path) == expected, f"Split/scaler mismatch: seed {seed}")
        # The source/validation engine sets above are disjoint; all their raw cycles
        # are engine-local, so overlapping windows cannot cross train/validation.
        require(not set(expected["train_indices"]) & set(expected["validation_indices"]), "Window leakage")
        require(sorted(expected["train_indices"] + expected["validation_indices"]) == list(range(SOURCE_SIZE)),
                "Source windows missing or repeated across split")
    return {"passed": True, "checked_windows": tested_windows, "source_windows": SOURCE_SIZE,
            "test_windows": TEST_SIZE, "checked_splits": list(SEEDS), "padded_test_engines": padded_test,
            "source_train_validation_engines_disjoint": True, "target_domain_held_out": True,
            "target_training_file_read": False, "test_last_window_only": True,
            "source_stride": 1, "all_arrays_equal_raw_reconstruction": True,
            "all_scalers_equal_train_only_raw_cycle_statistics": True,
            "all_source_memberships_equal_filtered_013": True}


def prepare(raw_dir=ROOT / "data/raw/cmapss_raw", output_dir=ROOT / "data/data_processed_v4/cmapss-v4",
            reference_batch=DEFAULT_REFERENCE, reference_summary=ROOT / "data/full-cmapss/cmapss-full/summary.json",
            check_only=False):
    raw_dir, output_dir = Path(raw_dir).absolute(), Path(output_dir).absolute()
    reference_batch, reference_summary = Path(reference_batch).absolute(), Path(reference_summary).absolute()
    if output_dir.exists() or check_only:
        # Idempotent only for a complete matching artifact. Never overwrite conflicts.
        audit = check(output_dir, raw_dir, reference_batch, reference_summary)
        require(read_json(output_dir / "audit.json") == audit, "Stored audit differs from deep verification")
        return read_json(output_dir / "summary.json"), audit
    tracks, official, hashes, reference = load_sources(raw_dir, reference_summary)
    splits, refs = make_splits(tracks, reference_batch, hashes, reference)
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output_dir) as temporary:
            stage = Path(temporary)
            build_arrays(stage, tracks, official)
            (stage / "splits").mkdir()
            for seed, split in splits.items():
                write_json(stage / "splits" / f"seed{seed}.json", split)
            summary = {
                "format_version": 1, "task": "cmapss-v4",
                "dataset": "C-MAPSS V4: FD001-FD003 source, official FD004 test only",
                "source_subsets": list(SOURCE_SUBSETS), "target_subset": TARGET_SUBSET,
                "source_size": SOURCE_SIZE, "test_size": TEST_SIZE, "source_engines": 460, "test_engines": TEST_SIZE,
                "window_size": WINDOW, "stride": 1, "rul_cap": CAP, "raw_feature_dim": RAW_DIM,
                "target_dim": DIM, "feature_storage": "raw_float32_zero_padded",
                "normalization": "Apply the selected splits/seedN.json affine scaler once to all sets",
                "ordering": "FD001,FD002,FD003 source; ascending engine then window end; FD004 test ascending engine",
                "source_pool": "x_train/y_train contain both source training and validation windows",
                "test_window": "official test_FD004 last 30 cycles; left-repeat first cycle only if shorter",
                "label_policy": "source: min(last_cycle-window_end,125); test: min(official RUL_FD004,125)",
                "target_policy": "FD004 is excluded from training, validation selection and scaler fitting; train_FD004 is never read",
                "raw_dir": str(raw_dir.resolve()), "raw_files_read": list(RAW_FILES), "raw_sha256": hashes,
                "reference_batch": str(reference_batch.resolve()), "reference_manifests": refs,
                "reference_summary": str(reference_summary.resolve()), "reference_summary_sha256": digest(reference_summary),
                "script_sha256": digest(Path(__file__)), "numpy_version": np.__version__,
                "array_sha256": {name: digest(stage / name) for name in ARRAYS},
                "windows_sha256": digest(stage / "windows.csv"),
                "split_sha256": {str(seed): digest(stage / "splits" / f"seed{seed}.json") for seed in SEEDS},
                "per_subset": {s: {"source_engines": EXPECTED_ENGINES[s],
                                   "source_raw_cycles": sum(len(x) for (fd, _), x in tracks["train"].items() if fd == s),
                                   "source_windows": sum(len(x) - WINDOW + 1 for (fd, _), x in tracks["train"].items() if fd == s)}
                               for s in SOURCE_SUBSETS},
                "per_seed": {str(seed): {k: split[k] for k in ("train_size", "validation_size", "test_size")}
                             for seed, split in splits.items()},
                "x_train_shape": [SOURCE_SIZE, WINDOW, DIM], "y_train_shape": [SOURCE_SIZE],
                "x_test_shape": [TEST_SIZE, WINDOW, DIM], "y_test_shape": [TEST_SIZE],
                "limitations": ["Source domains and held-out target domain have different operating/fault regimes.",
                                "Earlier experiment 013 included FD004; v4 is an explicit new holdout protocol, not a claim that the dataset was never inspected."],
            }
            write_json(stage / "summary.json", summary)
            audit = check(stage, raw_dir, reference_batch, reference_summary)
            write_json(stage / "audit.json", audit)
            for path in sorted(stage.iterdir()):
                target = output_dir / path.name
                require(not target.exists(), f"Refusing to overwrite {target}")
                path.rename(target)
        return summary, audit
    except BaseException:
        # Remove only an empty directory created by this invocation. Partial published
        # artifacts are retained and rejected on the next run, never silently replaced.
        if output_dir.is_dir() and not any(output_dir.iterdir()):
            output_dir.rmdir()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/cmapss_raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/data_processed_v4/cmapss-v4")
    parser.add_argument("--reference-batch", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--reference-summary", type=Path, default=ROOT / "data/full-cmapss/cmapss-full/summary.json")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    summary, audit = prepare(**vars(args))
    print(json.dumps({"task": summary["task"], "per_seed": summary["per_seed"], "audit": audit},
                     indent=2, ensure_ascii=False))
