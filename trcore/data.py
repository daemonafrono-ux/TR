"""Read-only NPY data, auditable holdout splits and task-homogeneous sampling."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, Sampler

from .config import CMAPSS_TASKS, PSM_TASKS, ROOT, SERIES_ONLY, V4_TASKS

PROMPTS = {
    "cwru": "Diagnose the fault based on the vibration signal: ",
    "psm": "Detect anomaly in the server metrics: ",
    "tep": "Detect a fault in the chemical process from sensor and control readings: ",
    "cmapss": "Predict the remaining useful life of the turbofan engine from sensor readings: ",
    "xjtu-sy": "Predict the remaining useful life based on the vibration signal: ",
}
PROMPTS.update({"cwru-12k-4": PROMPTS["cwru"], "cmapss-full": PROMPTS["cmapss"],
                "cwru-v2": PROMPTS["cwru"], "cmapss-v2": PROMPTS["cmapss"]})
PROMPTS.update(dict.fromkeys(PSM_TASKS, PROMPTS["psm"]))
PROMPTS.update({task: PROMPTS[task.removesuffix("-v4")] for task in V4_TASKS})
RUL_SCALES = {**dict.fromkeys(CMAPSS_TASKS, 125.0), "xjtu-sy": 100.0}
CLASSIFICATION_TASKS = {"cwru", "cwru-12k-4", "cwru-v2", "tep", "cwru-v4", "tep-v4", *PSM_TASKS}
CMAPSS_SUBSETS = ("FD001", "FD002", "FD003", "FD004")
NPY_FILES = ("x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def engine_split(folder, labels, ratio, seed):
    """Preserve FD001 splits; stratify full/v2 bundles by subset, never by window."""
    folder = Path(folder)
    metadata = json.loads((folder / "summary.json").read_text())
    dataset_name = metadata["dataset"]
    full = dataset_name == "C-MAPSS FULL (FD001-FD004)"
    v2 = dataset_name.startswith("C-MAPSS V2")
    multi_subset = full or v2
    if not multi_subset and dataset_name != "C-MAPSS FD001":
        raise ValueError("Expected prepared C-MAPSS FD001, FULL (FD001-FD004), or V2")
    subsets = CMAPSS_SUBSETS if multi_subset else ("FD001",)
    if multi_subset and metadata.get("subsets") != list(subsets):
        raise ValueError("CMAPSS multi-subset order must be FD001, FD002, FD003, FD004")
    candidates = ([Path(metadata["raw_dir"])] if metadata.get("raw_dir") else [])
    candidates += [
        ROOT / "data/raw/cmapss_raw",
        folder.parent.parent / "raw/cmapss_raw",
        folder.resolve().parent.parent / "raw/cmapss_raw",
        folder.parent / "cmapss_raw",
    ]
    raw_dir = next((path for path in candidates
                    if all((path / f"train_{subset}.txt").is_file() for subset in subsets)), None)
    if raw_dir is None:
        raise FileNotFoundError(f"CMAPSS raw training files not found in {candidates}")
    paths = {subset: raw_dir / f"train_{subset}.txt" for subset in subsets}
    raws = {subset: np.loadtxt(path, dtype=np.float32) for subset, path in paths.items()}
    window, dim = int(metadata["window_size"]), int(metadata["target_dim"])
    rul_cap = float(metadata["rul_cap"])
    stride = int(metadata.get("stride", 1))
    rul125_max_keep = int(metadata["rul125_max_keep_before_stride"]) if v2 else None
    features, keys = {}, []
    for subset, raw in raws.items():
        if raw.ndim != 2 or raw.shape[1] - 2 > dim or not np.isfinite(raw).all():
            raise ValueError(f"Unexpected CMAPSS raw features: {subset}")
        features[subset] = np.pad(raw[:, 2:], ((0, 0), (0, dim - (raw.shape[1] - 2))))
        engines = np.unique(raw[:, 0]).astype(int)
        keys.extend((subset, int(engine)) for engine in engines)
    # The single-subset call is exactly the historical train_test_split call.
    if multi_subset:
        train_keys, val_keys = train_test_split(keys, test_size=ratio, random_state=seed,
                                                stratify=[key[0] for key in keys])
    else:
        train_engines, val_engines = train_test_split(
            np.asarray([key[1] for key in keys]), test_size=ratio, random_state=seed)
        train_keys = [("FD001", int(engine)) for engine in train_engines]
        val_keys = [("FD001", int(engine)) for engine in val_engines]
    train_set = set(train_keys)
    old_mean = np.asarray(metadata["scaler"]["mean"], dtype=np.float32)
    old_std = np.asarray(metadata["scaler"]["std"], dtype=np.float32)
    if (old_mean.shape != (dim,) or old_std.shape != (dim,) or
            not np.isfinite(old_mean).all() or not np.isfinite(old_std).all() or (old_std <= 0).any()):
        raise ValueError("Invalid CMAPSS saved scaler")
    existing = np.load(folder / "x_train.npy", mmap_mode="r")
    if existing.shape != (len(labels), window, dim):
        raise ValueError("CMAPSS window shape does not match labels/metadata")
    train, val, fit = [], [], []
    offset = 0
    raw_hashes = {path.name: digest(path) for path in paths.values()}
    for subset, raw in raws.items():
        old_features = (features[subset] - old_mean) / old_std
        for _, engine in (key for key in keys if key[0] == subset):
            mask = raw[:, 0] == engine
            trajectory = raw[mask]
            if len(trajectory) < window or not np.array_equal(trajectory[:, 1], np.arange(1, len(trajectory) + 1)):
                raise ValueError(f"Unexpected trajectory for engine {(subset, engine)}")
            all_windows = np.lib.stride_tricks.sliding_window_view(
                old_features[mask], window, axis=0).transpose(0, 2, 1)
            if v2:
                length = len(trajectory)
                min_end = max(window, length - int(rul_cap) - (rul125_max_keep - 1))
                ends = np.asarray(list(range(length, min_end - 1, -stride))[::-1], dtype=np.int64)
                win_idx = ends - window
                expected = all_windows[win_idx]
                expected_y = np.minimum(trajectory[-1, 1] - trajectory[ends - 1, 1], rul_cap)
            else:
                expected = all_windows
                expected_y = np.minimum(trajectory[-1, 1] - trajectory[window - 1:, 1], rul_cap)
            count = len(expected)
            # Check every window, including the interior and subset boundaries.
            if not np.allclose(existing[offset:offset + count], expected, rtol=1e-5, atol=1e-5):
                raise ValueError(f"CMAPSS windows do not match raw ordering: {(subset, engine)}")
            if not np.array_equal(labels[offset:offset + count], expected_y):
                raise ValueError("CMAPSS labels do not match raw engine/window ordering")
            target = train if (subset, engine) in train_set else val
            target.extend(range(offset, offset + count))
            offset += count
        ids = [engine for name, engine in train_keys if name == subset]
        fit.append(features[subset][np.isin(raw[:, 0], ids)])
    if offset != len(labels):
        raise ValueError("CMAPSS raw trajectories do not account for every saved window")
    if multi_subset:
        if metadata.get("train_engines") != len(keys):
            raise ValueError("CMAPSS training engine count differs from summary")
        for name, value in raw_hashes.items():
            if metadata.get("raw_sha256", {}).get(name) != value:
                raise ValueError(f"CMAPSS raw source hash differs from summary: {name}")
    fit = np.concatenate(fit, axis=0) if multi_subset else fit[0]
    mean, std = fit.mean(axis=0), fit.std(axis=0)
    std[std < 1e-8] = 1.0
    extra = {
        "strategy": "engine_holdout",
        "train_engine_ids": [list(key) for key in sorted(train_keys)] if multi_subset else sorted(key[1] for key in train_keys),
        "validation_engine_ids": [list(key) for key in sorted(val_keys)] if multi_subset else sorted(key[1] for key in val_keys),
        "raw_source": {path.name: str(path.resolve()) for path in paths.values()} if multi_subset else str(paths["FD001"].resolve()),
        "raw_sha256": raw_hashes if multi_subset else raw_hashes["train_FD001.txt"],
        "normalization": {"fit": "raw cycles of training engines only", "mean": mean.tolist(),
                          "std": std.tolist(), "scale": (old_std / std).tolist(),
                          "shift": ((old_mean - mean) / std).tolist()},
    }
    if multi_subset:
        extra.update(subsets=list(subsets), stratification="subset", engine_key=["subset", "engine_id"],
                     subset_engine_counts={subset: {
                         "train": sum(key[0] == subset for key in train_keys),
                         "validation": sum(key[0] == subset for key in val_keys)} for subset in subsets})
    if v2:
        extra.update(stride=stride, rul125_max_keep_before_stride=rul125_max_keep, scheme=metadata.get("scheme"))
    return train, val, extra


def cwru_v2_split(folder, labels, ratio, seed):
    """Split cwru-v2 with zero sample overlap between train and validation.

    Non-overlapping fault windows (stride==window_samples) use stratified sample holdout.
    Dense-stride Normal recordings (N2) hold out a deterministic contiguous 20% time block
    per recording (keeping only non-overlapping validation windows and excluding any train
    window that overlaps the held-out block).
    """
    folder = Path(folder)
    metadata = json.loads((folder / "summary.json").read_text())
    window_samples = int(metadata["window_samples"])
    train_files = [entry for entry in metadata["files"] if entry["split"] == "train"]
    test_files = [entry for entry in metadata["files"] if entry["split"] == "test"]
    if not train_files or not test_files:
        raise ValueError("cwru-v2 summary must contain both train and test files")
    if {int(f["load_hp"]) for f in train_files} & {int(f["load_hp"]) for f in test_files}:
        raise ValueError("cwru-v2 train/test motor loads must be strictly disjoint")
    covered = 0
    fault_indices, normal_files = [], []
    for entry in train_files:
        lo, hi = entry["output_range"]
        if lo != covered or hi <= lo:
            raise ValueError(f"Invalid cwru-v2 output_range for {entry['file']}")
        covered = hi
        if int(entry["class_id"]) == 0 and int(entry["stride"]) < window_samples:
            normal_files.append(entry)
        else:
            if int(entry["stride"]) < window_samples:
                raise ValueError(f"Unexpected overlapping stride on fault file {entry['file']}")
            fault_indices.extend(range(lo, hi))
    if covered != len(labels):
        raise ValueError("cwru-v2 summary output_range does not match y_train length")
    fault_arr = np.asarray(fault_indices, dtype=np.int64)
    f_train, f_val = train_test_split(fault_arr, test_size=ratio, random_state=seed,
                                      stratify=labels[fault_arr])
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2026]))
    n_train, n_val, dropped = [], [], 0
    normal_blocks = []
    for entry in normal_files:
        lo, hi = entry["output_range"]
        stride = int(entry["stride"])
        aligned = int(entry["aligned_samples"])
        n_blocks = aligned // window_samples
        n_val_blocks = max(1, int(round(n_blocks * ratio)))
        if n_val_blocks >= n_blocks:
            raise ValueError(f"Insufficient non-overlapping blocks in {entry['file']}")
        b0 = int(rng.integers(0, n_blocks - n_val_blocks + 1))
        val_start = b0 * window_samples
        val_end = (b0 + n_val_blocks) * window_samples
        f_tr_cnt, f_va_cnt, f_drop_cnt = 0, 0, 0
        for local_i, global_i in enumerate(range(lo, hi)):
            ws = local_i * stride
            we = ws + window_samples
            if ws >= val_start and we <= val_end:
                if (ws - val_start) % window_samples == 0:
                    n_val.append(global_i)
                    f_va_cnt += 1
                else:
                    dropped += 1
                    f_drop_cnt += 1
            elif we <= val_start or ws >= val_end:
                n_train.append(global_i)
                f_tr_cnt += 1
            else:
                dropped += 1
                f_drop_cnt += 1
        normal_blocks.append({
            "file": entry["file"],
            "val_sample_range": [val_start, val_end],
            "train_windows": f_tr_cnt,
            "validation_windows": f_va_cnt,
            "dropped_overlap_windows": f_drop_cnt,
        })
    train = sorted(f_train.tolist() + n_train)
    val = sorted(f_val.tolist() + n_val)
    extra = {
        "strategy": "fault_stratified_nonoverlap_plus_normal_contiguous_block_holdout",
        "train_loads_hp": sorted({int(f["load_hp"]) for f in train_files}),
        "test_loads_hp": sorted({int(f["load_hp"]) for f in test_files}),
        "dropped_overlap_windows": dropped,
        "train_val_sample_overlap": 0,
        "normal_val_blocks": normal_blocks,
    }
    return train, val, extra


def psm_v2_split(folder, labels):
    """Use the pre-windowing time split. Validation follows training in the same NPY."""
    path = folder / "summary.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    offsets = [0, 52704, 70272, 87841]
    window, stride = 100, 10
    counts = [(end - start - window) // stride + 1 for start, end in zip(offsets, offsets[1:])]
    if (metadata.get("dataset") != "PSM V2" or metadata.get("split_offsets") != offsets
            or metadata.get("window_size") != window or metadata.get("stride") != stride
            or [metadata.get(f"{split}_windows") for split in ("train", "validation", "test")] != counts):
        raise ValueError("Unexpected psm-v2 preparation or chronological split")
    train, val, test = counts
    if len(labels) != train + val or len(np.load(folder / "y_test.npy", mmap_mode="r")) != test:
        raise ValueError("psm-v2 label counts do not match the prepared time intervals")
    extra = {"strategy": "fixed_chronological_60_20_20", "split_offsets": offsets,
             "window_size": window, "stride": stride, "summary_sha256": digest(path)}
    return list(range(train)), list(range(train, train + val)), extra


def psm_grouped_split(folder, labels, test_labels, source_sha256):
    """Keep the prepared event groups intact across all training seeds."""
    path = folder / "summary.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if (metadata.get("dataset") != "PSM GROUPED" or metadata.get("window_size") != 100
            or metadata.get("stride") != 20 or metadata.get("window_label_rule") != "last timestep"):
        raise ValueError("Unexpected psm-grouped preparation")
    audit = metadata.get("audit", {})
    required = {"shared_timestamps": 0, "shared_events": 0, "scaler_fit": "train_windows_only"}
    if (not isinstance(audit, dict) or any(audit.get(k) != v for k, v in required.items())
            or metadata.get("scaler", {}).get("fit") != required["scaler_fit"]):
        raise ValueError("psm-grouped requires disjoint timestamps and events and a training-only scaler")
    if metadata.get("array_sha256") != source_sha256:
        raise ValueError("psm-grouped array hashes differ from the audited preparation")

    names = ("train", "validation", "test")
    counts = [metadata.get(f"{name}_windows") for name in names]
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("Invalid psm-grouped split counts")
    train, val, test = counts
    if len(labels) != train + val or test_labels.shape != (test,):
        raise ValueError("psm-grouped label counts differ from the prepared splits")
    for source, size in (("train", train + val), ("test", test)):
        if np.load(folder / f"x_{source}.npy", mmap_mode="r").shape != (size, 100, 28):
            raise ValueError(f"Invalid psm-grouped {source} window shape")
    spans = []
    for name, y in zip(names, (labels[:train], labels[train:], test_labels)):
        stats = metadata.get("splits", {}).get(name, {})
        if (stats.get("windows") != len(y) or stats.get("positive") != int(np.count_nonzero(y == 1))
                or not np.array_equal(np.unique(y), [0, 1])):
            raise ValueError(f"Invalid psm-grouped {name} labels or split statistics")
        intervals = stats.get("spans", [])
        if (any(a < 0 or a % 20 or b - a < 100 for a, b in intervals)
                or sum(1 + (b - a - 100) // 20 for a, b in intervals) != len(y)):
            raise ValueError(f"Invalid psm-grouped {name} time spans")
        spans.extend(intervals)
    spans.sort()
    if audit.get("guard_minutes") != 100 or any(a - b < 100 for (_, b), (a, _) in zip(spans, spans[1:])):
        raise ValueError("psm-grouped spans overlap or lack the 100-minute guard")
    extra = {"strategy": "fixed_event_group_holdout", "window_size": 100, "stride": 20,
             "summary_sha256": digest(path), "audit": audit}
    return list(range(train)), list(range(train, train + val)), extra


def tep_split(folder, labels, test_labels, source_sha256, ratio):
    """Keep simulation groups and the preprocessing fit fixed for all four optimization seeds."""
    path = folder / "summary.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    audit = meta["audit"]
    if (ratio != 0.2 or meta["dataset"] != "TEP Rieth 2017" or meta["window_size"] != 30
            or audit["fit"] != "training_windows_only" or audit["shared_training_validation_runs"] != 0
            or audit["cross_split_duplicate_windows"] != 0 or meta["array_sha256"] != source_sha256
            or meta["windows_sha256"] != digest(folder / "windows.csv")
            or meta["transform_sha256"] != digest(folder / "transform.npz")):
        raise ValueError("Invalid TEP split, feature transform or file hashes")
    names = ("train", "validation", "test")
    stats = meta["splits"]
    train, val, test = [stats[name]["windows"] for name in names]
    train_ids, val_ids = (set(stats[name]["simulation_runs"]) for name in names[:2])
    if (len(train_ids) != 400 or len(val_ids) != 100 or train_ids & val_ids
            or train_ids | val_ids != set(range(1, 501))
            or labels.shape != (train + val,) or test_labels.shape != (test,)):
        raise ValueError("Unexpected TEP run groups or label counts")
    for name, y in zip(names, (labels[:train], labels[train:], test_labels)):
        s = stats[name]
        if (not np.array_equal(np.unique(y), [0, 1]) or int(y.sum()) != s["positive"]
                or 2 * s["positive"] != len(y) or s["fault_counts"] != {str(k): len(y)//40 for k in range(1, 21)}):
            raise ValueError(f"TEP binary labels or fault counts changed for {name}")
    for source, count in (("train", train + val), ("test", test)):
        if np.load(folder / f"x_{source}.npy", mmap_mode="r").shape != (count, 30, 28):
            raise ValueError("TEP requires [N, 30, 28] windows")
    extra = dict(strategy="fixed_tep_simulation_run_holdout", window_size=30, summary_sha256=digest(path),
                 windows_sha256=meta["windows_sha256"], transform_sha256=meta["transform_sha256"],
                 train_run_ids=sorted(train_ids), validation_run_ids=sorted(val_ids), audit=audit)
    return list(range(train)), list(range(train, train + val)), extra


def v4_entry(folder, task, labels, test_labels, hashes, ratio, seed):
    """Use the preparation's own grouping, excluded windows and train-only transforms."""
    path = folder / f"splits/seed{seed}.json"
    summary = json.loads((folder / "summary.json").read_text())
    entry = json.loads(path.read_text())
    if (ratio != 0.2 or entry["seed"] != seed or summary["task"] != task
            or summary["array_sha256"] != hashes or entry.get("source_sha256", hashes) != hashes):
        raise ValueError(f"{task}: unexpected V4 split or array hashes")
    for key, file in (("windows_sha256", "windows.csv"), ("summary_sha256", "summary.json")):
        actual = digest(folder / file)
        if entry.get(key, actual) != actual or summary.get(key, actual) != actual:
            raise ValueError(f"{task}: {file} changed")
        entry[key] = actual
    entry.update(source_sha256=hashes, split_sha256=digest(path))
    if task == "cwru-v4" and (entry["split_sha256"] != summary["splits"][str(seed)]["sha256"]
                              or entry["train_val_sample_overlap"] or entry["normalization"] is None):
        raise ValueError("CWRU-v4 split changed or overlaps validation")
    if task == "cmapss-v4" and entry["split_sha256"] != summary["split_sha256"][str(seed)]:
        raise ValueError("C-MAPSS-v4 engine split changed")
    if task == "tep-v4" and (digest(folder / "transform.npz") != entry["transform_sha256"]
                             or entry["transform_sha256"] != summary["transform_sha256"]
                             or entry["normalization"] is not None
                             or entry["train_indices"] != list(range(33600))
                             or entry["validation_indices"] != list(range(33600, 42000))):
        raise ValueError("TEP-v4 fixed split or transform changed")
    train, val = entry["train_indices"], entry["validation_indices"]
    omitted = entry.get("dropped_indices", [])
    if (not train or not val or entry["source_size"] != len(labels) or entry["test_size"] != len(test_labels)
            or entry["train_size"] != len(train) or entry["validation_size"] != len(val)
            or (task != "cwru-v4" and omitted)
            or sorted(train + val + omitted) != list(range(len(labels)))):
        raise ValueError(f"{task}: disjoint train, validation and excluded windows required")
    for source, count in (("train", len(labels)), ("test", len(test_labels))):
        x = np.load(folder / f"x_{source}.npy", mmap_mode="r")
        if x.dtype != np.float32 or x.shape != (count, 30, 28):
            raise ValueError(f"{task}: invalid {source} shape or dtype")
    norm = entry["normalization"]
    if norm is not None:
        params = np.asarray([norm["scale"], norm["shift"]], dtype=np.float32)
        if params.shape != (2, 28) or not np.isfinite(params).all() or (params[0] <= 0).any():
            raise ValueError(f"{task}: invalid train-fold normalization")
    folds = (labels[train], labels[val], test_labels.reshape(-1))
    if task == "cmapss-v4":
        if (norm is None or len(labels) != 85770 or len(test_labels) != 248
                or not np.array_equal(np.unique(labels), np.arange(126))
                or not np.isin(test_labels, np.arange(126)).all()):
            raise ValueError("Expected full FD001–003 and 248 FD004 terminal windows")
    else:
        for y, count in zip(folds, (1600, 400, 2000)):
            classes, counts = np.unique(y, return_counts=True)
            if task == "cwru-v4" and not np.array_equal(classes, np.arange(10)):
                raise ValueError("Expected all ten CWRU classes")
            if task == "tep-v4" and (not np.array_equal(classes, np.arange(21)) or (counts != count).any()):
                raise ValueError("Expected balanced 21-class TEP")
    return entry


def build_manifest(root, tasks, ratio, seed):
    root = Path(root)
    entries = {}
    for task in tasks:
        folder = root / task
        labels = np.load(folder / "y_train.npy").reshape(-1)
        test_labels = np.load(folder / "y_test.npy", mmap_mode="r")
        source_sha256 = {name: digest(folder / name) for name in NPY_FILES}
        if task in V4_TASKS:
            entries[task] = v4_entry(folder, task, labels, test_labels, source_sha256, ratio, seed)
            continue
        if task in {"cmapss", "cmapss-full", "cmapss-v2"}:
            train, val, extra = engine_split(folder, labels, ratio, seed)
        elif task == "cwru-v2":
            train, val, extra = cwru_v2_split(folder, labels, ratio, seed)
        elif task == "psm-v2":
            train, val, extra = psm_v2_split(folder, labels)
        elif task == "psm-grouped":
            train, val, extra = psm_grouped_split(folder, labels, test_labels, source_sha256)
        elif task == "tep":
            train, val, extra = tep_split(folder, labels, test_labels, source_sha256, ratio)
        else:
            if task in CLASSIFICATION_TASKS:
                strata = labels
            else:
                strata = np.digitize(labels, np.unique(np.quantile(labels, [0.25, 0.5, 0.75])))
                if min(np.unique(strata, return_counts=True)[1]) < 2:
                    raise ValueError("Regression strata too small; provide a suitable split manifest")
            train, val = train_test_split(np.arange(len(labels)), test_size=ratio, random_state=seed, stratify=strata)
            train, val = sorted(train.tolist()), sorted(val.tolist())
            extra = {"strategy": "stratified_class_sample_holdout" if task in CLASSIFICATION_TASKS else "stratified_quantile_sample_holdout"}
        entries[task] = {
            "source_size": len(labels), "train_indices": train, "validation_indices": val,
            "train_size": len(train), "validation_size": len(val),
            "test_size": len(test_labels), "source_sha256": source_sha256, **extra,
        }
    limitations = []
    if (set(tasks) & {"cwru", "psm", "psm-old"}) or (not set(tasks) & {"cwru-12k-4", "cwru-v2", "psm-v2", "psm-grouped", "tep", *V4_TASKS}):
        limitations.append("CWRU/PSM lack source-recording IDs and original scaler provenance; window-level holdout cannot certify absence of pre-existing leakage.")
    if "cwru-12k-4" in tasks:
        limitations.append("CWRU-12k-4 train/test are chronological with a guard gap; validation is a stratified window holdout within the training pool, whose scaler includes validation windows. Recording identity is shared across splits.")
    if "cwru-v2" in tasks:
        limitations.append("CWRU-v2 train/test are cross-load whole-recording disjoint (0/1/2 HP vs 3 HP); validation holds out non-overlapping windows (contiguous 20% blocks on oversampled Normal recordings with zero sample overlap), while the saved scaler was fit on the full 0/1/2 HP training pool.")
    test_policy = "Original test membership; evaluate only after validation checkpoint selection."
    if "psm-v2" in tasks:
        test_policy = ("PSM-v2 uses the final 20% of the labeled stream. Other test sets are unchanged. "
                       "Evaluate only after validation checkpoint selection.")
        limitations.append("PSM-v2 uses the labeled test.csv series for a supervised 60/20/20 temporal split. "
                           "The held-out final 20% is evaluated every 10 minutes.")
    if "psm-grouped" in tasks:
        test_policy = ("PSM-grouped holds out approximately the last 20% of each source stream. "
                       "Evaluate only after validation checkpoint selection.")
        limitations.append("PSM-grouped treats unlabeled train.csv as normal. Training and validation use "
                           "fixed blocks within the two prefixes. There is no global chronological split. "
                           "Earlier experiments used both source streams.")
    if "tep" in tasks:
        test_policy = ("TEP uses a fixed balanced subset of official Testing runs. "
                       "Evaluate only after validation checkpoint selection.")
        limitations.append("TEP measures supervised detection of known simulated faults after injection. "
                           "The matched subset does not estimate natural fault prevalence or detection latency.")
    if "cwru-v4" in tasks:
        limitations.append("CWRU-v4 validation shares recordings with training but excludes overlapping samples. The extra 48 kHz recordings are training only. Test uses the original 3 HP holdout.")
    if "cmapss-v4" in tasks:
        limitations.append("C-MAPSS-v4 holds out engines within FD001–003 for validation. Only the official FD004 test trajectories are evaluated, one terminal window per engine.")
    if "tep-v4" in tasks:
        limitations.append("TEP-v4 measures balanced 21-way classification with four windows per simulation. Windows from the same simulation are correlated.")
    return {"version": 1, "mode": "train_holdout", "seed": seed, "validation_ratio": ratio,
            "data_root": str(root.resolve()), "tasks": entries,
            "test_policy": test_policy,
            "limitations": limitations}


def validate_manifest(manifest, expected):
    if manifest.get("mode") != "train_holdout" or manifest.get("seed") != expected["seed"]:
        raise ValueError("Manifest must use train_holdout with the requested split seed")
    if manifest.get("validation_ratio") != expected["validation_ratio"]:
        raise ValueError("Manifest validation ratio differs from requested ratio")
    if set(expected["tasks"]) & {"cmapss-full", "cmapss-v2", "psm-v2", "psm-grouped", "tep", *V4_TASKS}:
        for key in ("version", "data_root", "test_policy", "limitations"):
            if manifest.get(key) != expected[key]:
                raise ValueError(f"Manifest mismatch: {key}")
    for task, fresh in expected["tasks"].items():
        entry = manifest.get("tasks", {}).get(task)
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest missing task: {task}")
        for key in ("source_size", "train_indices", "validation_indices", "train_size", "validation_size", "test_size", "source_sha256"):
            if entry.get(key) != fresh[key]:
                raise ValueError(f"Manifest mismatch for {task}/{key}")
        if task in {"cwru-12k-4", "cwru-v2", "psm-old"} and entry.get("strategy") != fresh["strategy"]:
            raise ValueError(f"Manifest mismatch for {task}/strategy")
        if task == "psm-v2" and entry != fresh:
            raise ValueError("PSM-v2 manifest mismatch for prepared time split")
        if task == "psm-grouped" and entry != fresh:
            raise ValueError("psm-grouped manifest mismatch for prepared event groups")
        if task == "tep" and entry != fresh:
            raise ValueError("TEP manifest mismatch for prepared simulation runs")
        if task in V4_TASKS and entry != fresh:
            raise ValueError(f"{task}: changed split or preprocessing")
        if task == "cwru-v2":
            for key in ("train_loads_hp", "test_loads_hp", "dropped_overlap_windows", "train_val_sample_overlap", "normal_val_blocks"):
                if entry.get(key) != fresh[key]:
                    raise ValueError(f"CWRU-v2 manifest mismatch: {key}")
        if task in {"cmapss", "cmapss-full", "cmapss-v2"}:
            keys = ("train_engine_ids", "validation_engine_ids", "normalization", "raw_sha256")
            if task in {"cmapss-full", "cmapss-v2"}:
                keys += ("strategy", "raw_source", "subsets", "stratification", "engine_key", "subset_engine_counts")
            if task == "cmapss-v2":
                keys += ("stride", "rul125_max_keep_before_stride", "scheme")
            for key in keys:
                if entry.get(key) != fresh[key]:
                    raise ValueError(f"CMAPSS manifest mismatch: {key}")


class WindowDataset(Dataset):
    def __init__(self, folder, task, split, indices=None, normalization=None):
        self.x = np.load(Path(folder) / f"x_{split}.npy", mmap_mode="r")
        self.y = np.load(Path(folder) / f"y_{split}.npy", mmap_mode="r").reshape(-1)
        if self.x.ndim != 3 or len(self.x) != len(self.y):
            raise ValueError(f"Expected [samples, time, channels] for {task}")
        self.indices = np.arange(len(self.y)) if indices is None else np.asarray(indices, dtype=np.int64)
        self.task = task
        self.normalization = normalization

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = int(self.indices[index])
        x = np.array(self.x[source_index], dtype=np.float32, copy=True)
        if self.normalization:
            x = x * np.asarray(self.normalization["scale"], dtype=np.float32) + np.asarray(self.normalization["shift"], dtype=np.float32)
        return {"task": self.task, "series": x, "target": float(self.y[source_index]), "index": source_index}


def load_data(config, saved_manifest=None):
    expected = build_manifest(config.data_root, config.tasks, config.validation_ratio,
                              config.seed if config.split_seed is None else config.split_seed)
    manifest_path = saved_manifest or config.split_manifest
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text())
        validate_manifest(manifest, expected)
    else:
        manifest = expected
    sets = {name: {} for name in ("train", "validation", "test")}
    classes = {}
    for task in config.tasks:
        folder, entry = Path(config.data_root) / task, manifest["tasks"][task]
        normalization = entry.get("normalization")
        for split in sets:
            source = "test" if split == "test" else "train"
            indices = None if split == "test" else entry[f"{split}_indices"]
            sets[split][task] = WindowDataset(folder, task, source, indices, normalization)
        if task in CLASSIFICATION_TASKS:
            labels = np.unique(sets["train"][task].y)
            if not np.equal(labels, labels.astype(int)).all():
                raise ValueError(f"Non-integer classification labels in {task}")
            classes[task] = [str(int(x)) for x in labels]
    widths = {dataset.x.shape[-1] for group in sets.values() for dataset in group.values()}
    if len(widths) != 1:
        raise ValueError(f"Datasets must share a feature width, got {widths}")
    return sets, manifest, classes, widths.pop()


class TaskBatchSampler(Sampler):
    """Local RNG, shuffled samples, no discarded tails or hidden epoch repeats.

    Weighted modes define an epoch as ceil(total_samples / batch_size) full
    batches; exhaustive visits every sample once, retaining partial batches.
    """

    def __init__(self, sizes, batch_size, seed, policy="softmax_size"):
        self.sizes = np.asarray(sizes, dtype=np.int64)
        if not len(sizes) or (self.sizes <= 0).any() or batch_size < 1:
            raise ValueError("Positive dataset sizes and batch size required")
        self.batch_size, self.seed, self.policy, self.epoch = batch_size, seed, policy, 0
        self.offsets = np.r_[0, np.cumsum(self.sizes)[:-1]]
        proportion = self.sizes / self.sizes.sum()
        if policy == "softmax_size":
            weights = np.exp(proportion)
        elif policy in {"proportional", "exhaustive"}:
            weights = proportion
        elif policy == "uniform":
            weights = np.ones(len(sizes))
        else:
            raise ValueError(f"Unknown task sampling: {policy}")
        self.probabilities = weights / weights.sum()

    def __len__(self):
        if self.policy == "exhaustive":
            return sum(math.ceil(int(n) / self.batch_size) for n in self.sizes)
        return math.ceil(int(self.sizes.sum()) / self.batch_size)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        orders = [rng.permutation(size) for size in self.sizes]
        if self.policy == "exhaustive":
            batches = [list(order[start:start + self.batch_size] + offset)
                       for order, offset in zip(orders, self.offsets)
                       for start in range(0, len(order), self.batch_size)]
            for i in rng.permutation(len(batches)):
                yield batches[i]
            return
        cursors = [0] * len(self.sizes)
        for _ in range(len(self)):
            task = int(rng.choice(len(self.sizes), p=self.probabilities))
            batch = []
            while len(batch) < self.batch_size:
                take = min(self.batch_size - len(batch), int(self.sizes[task]) - cursors[task])
                batch.extend((orders[task][cursors[task]:cursors[task] + take] + self.offsets[task]).tolist())
                cursors[task] += take
                if cursors[task] == self.sizes[task]:
                    orders[task] = rng.permutation(self.sizes[task])
                    cursors[task] = 0
            yield batch


class Collator:
    def __init__(self, tokenizer, config):
        self.tokenizer, self.config = tokenizer, config
        if config.method in SERIES_ONLY:
            return
        self.prompts = {}
        if config.prompt_length == 0:
            # Even an empty string can yield an EOS token.
            return
        for task in config.tasks:
            prompt = tokenizer(PROMPTS[task], padding="max_length", max_length=config.prompt_length,
                               truncation=config.train_precision == "fp32", return_tensors="pt")
            length = prompt["input_ids"].shape[-1]
            if length > config.prompt_length:
                raise ValueError(f"{task} prompt needs {length} tokens, exceeds --prompt-length {config.prompt_length}")
            self.prompts[task] = prompt

    def __call__(self, rows):
        tasks = {row["task"] for row in rows}
        if len(tasks) != 1:
            raise ValueError("A batch must contain exactly one task")
        task = tasks.pop()
        targets = torch.tensor([row["target"] for row in rows], dtype=torch.float32)
        batch = {"task": task, "series": torch.from_numpy(np.stack([row["series"] for row in rows])),
                 "targets": targets, "indices": [row["index"] for row in rows]}
        if self.config.method in SERIES_ONLY:
            return batch
        if self.prompts:
            prompt = self.prompts[task]
            batch["input_ids"] = prompt["input_ids"].repeat(len(rows), 1)
            batch["attention_mask"] = prompt["attention_mask"].repeat(len(rows), 1)
        mode = self.config.output_mode
        if (mode == "hybrid" and task in RUL_SCALES) or (mode == "numeric_expectation" and task in CMAPSS_TASKS):
            return batch
        integer_rul = mode == "integer_text" and task in CMAPSS_TASKS
        if integer_rul and not all(x.is_integer() for x in targets.tolist()):
            raise ValueError("integer_text requires integer C-MAPSS RUL labels")
        if task not in RUL_SCALES or integer_rul:
            labels = [str(int(x)) for x in targets.tolist()]
        else:
            labels = [f"{x:.4f}" for x in targets.tolist()]
        encoded = self.tokenizer(labels, padding="max_length", max_length=self.config.target_length,
                                 truncation=False, return_tensors="pt")["input_ids"]
        if encoded.shape[1] > self.config.target_length:
            raise ValueError("Target exceeds --target-length; labels must not be truncated")
        decoder = torch.full_like(encoded, self.tokenizer.pad_token_id)
        decoder[:, 1:] = encoded[:, :-1]
        batch["decoder_input_ids"] = decoder
        batch["labels"] = encoded.masked_fill(encoded == self.tokenizer.pad_token_id, -100)
        return batch
