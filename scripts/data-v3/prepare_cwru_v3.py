"""Build 10-class CWRU from the original V2 recording set and the 012 splits.

Read only the local MAT files, source manifest, verified V2 labels/arrays and
the archived 012 validation indices. Training and test pool indices are separate,
zero-based, and windows use half-open sample intervals at 12 kHz.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile

from v3_common import digest, project_root as find_root, publish, require, SEEDS, BATCH
import numpy as np
from scipy.io import loadmat
from scipy.signal import decimate

WINDOW = 840
CLASSES = ("Normal", "IR007", "IR014", "IR021", "B007", "B014", "B021", "OR007", "OR014", "OR021")
EXCLUDED = {"IR028", "B028"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def counts(y):
    hist = np.bincount(y, minlength=len(CLASSES))
    require(len(hist) == len(CLASSES) and hist.min() > 0, "Missing or invalid CWRU class")
    return {str(i): int(n) for i, n in enumerate(hist)}


def scaler(x):
    mean = x.mean(axis=(0, 1), dtype=np.float64)
    std = x.std(axis=(0, 1), dtype=np.float64)
    std[std < 1e-8] = 1.0
    return mean, std


def fault(row):
    # DE and FE indicate the seeded fault location. The measured channel is always DE.
    label = row["official_label"]
    match = re.fullmatch(r"(Normal|(?:IR|B|OR)(?:007|014|021|028))(?:@(3|6|12))?_([0123])", label)
    require(match, f"Unexpected fault label {label}")
    name, angle, load = match.groups()
    coarse = 0 if name == "Normal" else 1 if name.startswith("IR") else 2 if name.startswith("B") else 3
    require(bool(angle) == (coarse == 3) and coarse == row["class_id"], f"V2 fault mismatch {label}")
    require(
        int(load) == row["load_hp"] and row["split"] == ("test" if load == "3" else "train"),
        f"V2 load mismatch {label}",
    )
    return name, int(angle) if angle else None


def raw_windows(path, row):
    mat = loadmat(path)
    channels = [k for k in mat if k.endswith("_DE_time")]
    expected = f"X{int(path.stem):03d}_DE_time"
    channel = expected if expected in channels else channels[0] if len(channels) == 1 else None
    require(channel and channel == row["de_channel"], f"Incorrect DE channel {path}")
    signal = np.asarray(mat[channel], dtype=np.float64).reshape(-1)
    require(len(signal) == row["raw_samples"] and np.isfinite(signal).all(), f"Bad source {path}")
    if row["section"] == "normal_baseline":
        signal = decimate(signal, 4, zero_phase=True)
    stride = 210 if row["split"] == "train" and row["class_id"] == 0 else WINDOW
    require(len(signal) == row["aligned_samples"] and stride == row["stride"], f"Bad alignment {path}")
    w = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::stride]
    return w.reshape(-1, 30, 28).astype(np.float32)


def reconstruct(v2, ref, raw):
    manifest = raw / "manifest.json"
    require(digest(manifest) == ref["source_manifest_sha256"], "Raw manifest changed")
    sources = {item["file"]: item for item in read(manifest)["files"]}
    require(len(ref["files"]) == len(ref["raw_sha256"]) == 109, "Unexpected V2 source count")
    for filename, checksum in ref["array_sha256"].items():
        require(digest(v2 / filename) == checksum, f"CWRU V2 changed: {filename}")
    arrays = {
        key: np.load(v2 / (key + ".npy"), mmap_mode="r") for key in ("x_train", "y_train", "x_test", "y_test")
    }
    base = {s: [] for s in ("train", "test")}
    sizes = dict.fromkeys(base, 0)
    old_end = dict.fromkeys(base, 0)
    files, removed = [], []
    old_mean, old_std = np.asarray(ref["scaler"]["mean"]), np.asarray(ref["scaler"]["std"])
    for f in ref["files"]:
        rel, split = f["file"], f["split"]
        source = sources[rel]
        require(
            source["url"] == f["download_url"]
            and source["section"] == f["section"]
            and digest(raw / rel) == source["sha256"] == f["sha256"] == ref["raw_sha256"][rel],
            f"Unverified CWRU recording {rel}",
        )
        label, angle = fault(f)
        lo, hi = f["output_range"]
        require(old_end[split] == lo and hi - lo == f["window_count"], f"Bad V2 indices {rel}")
        old_end[split] = hi
        require(np.all(arrays["y_" + split][lo:hi] == f["class_id"]), f"Incorrect V2 labels {rel}")
        if label in EXCLUDED:
            removed.append(
                dict(
                    file=rel,
                    official_label=f["official_label"],
                    split=split,
                    v2_output_range=[lo, hi],
                    sha256=f["sha256"],
                )
            )
            continue
        blocks = raw_windows(raw / rel, f)
        original = arrays["x_" + split][lo:hi]
        require(
            np.array_equal(((blocks - old_mean) / old_std).astype(np.float32), original),
            f"Raw samples do not reproduce V2 windows for {rel}",
        )
        start = sizes[split]
        sizes[split] += len(blocks)
        base[split].append(blocks)
        files.append(
            dict(
                f,
                v2_class_id=f["class_id"],
                v2_output_range=[lo, hi],
                class_id=CLASSES.index(label),
                class_name=label,
                fault_mil=0 if label == "Normal" else int(label[-3:]),
                outer_position_clock=angle,
                output_range=[start, sizes[split]],
            )
        )
    require(
        all(old_end[s] == len(arrays["x_" + s]) == len(arrays["y_" + s]) for s in base),
        "Uncovered V2 windows",
    )
    require(
        len(removed) == 8 and len(files) == len({f["file"] for f in files}) == 101,
        "Expected exactly four IR028 and four B028 recordings outside the 10-class protocol",
    )
    for label in CLASSES:
        require(
            {f["load_hp"] for f in files if f["class_name"] == label} == {0, 1, 2, 3},
            f"Missing load for class {label}",
        )
    return files, removed, {s: np.concatenate(v) for s, v in base.items()}


def project_split(path, seed, files, raw_x, y, test_size, hashes, ref, mean, std):
    source = read(path)
    entry = source["tasks"]["cwru-v2"]
    require(
        source["seed"] == seed
        and source["validation_ratio"] == 0.2
        and entry["source_sha256"] == ref["array_sha256"],
        f"Unmatched 012 split {seed}",
    )
    train_files = [r for r in files if r["split"] == "train"]
    prev = np.concatenate([np.arange(*r["v2_output_range"]) for r in train_files])
    train = np.isin(prev, entry["train_indices"])
    val = np.isin(prev, entry["validation_indices"])
    dropped = ~(train | val)
    require(
        not np.any(train & val) and dropped.sum() == entry["dropped_overlap_windows"],
        f"Unexpected overlap or dropped windows for seed {seed}",
    )
    for r in train_files:
        lo, hi = r["output_range"]
        markers = np.zeros(r["aligned_samples"], dtype=bool)
        for i in np.flatnonzero(val[lo:hi]):
            start = i * r["stride"]
            require(not markers[start : start + WINDOW].any(), f"Within-validation overlap {r['file']}")
            markers[start : start + WINDOW] = True
        for i in np.flatnonzero(train[lo:hi]):
            start = i * r["stride"]
            require(not markers[start : start + WINDOW].any(), f"Train/validation overlap {r['file']}")
    tm, ts = scaler(raw_x[train])
    # Keep the V2 training-pool scaler by default. The optional linear correction
    # maps stored values to train-fold-only normalization without touching test labels.
    optional = dict(
        fit="training fold only",
        mean=tm.tolist(),
        std=ts.tolist(),
        scale=(std / ts).tolist(),
        shift=((mean - tm) / ts).tolist(),
    )
    return dict(
        seed=seed,
        source_size=len(y),
        test_size=test_size,
        source_sha256=hashes,
        source_012_manifest_sha256=digest(path),
        train_indices=np.flatnonzero(train).tolist(),
        validation_indices=np.flatnonzero(val).tolist(),
        dropped_indices=np.flatnonzero(dropped).tolist(),
        train_size=int(train.sum()),
        validation_size=int(val.sum()),
        train_class_counts=counts(y[train]),
        validation_class_counts=counts(y[val]),
        strategy="project_012_cwru_v2_window_membership_to_retained_files",
        train_loads_hp=[0, 1, 2],
        test_loads_hp=[3],
        train_val_sample_overlap=0,
        normal_val_blocks=entry["normal_val_blocks"],
        dropped_overlap_windows=int(dropped.sum()),
        optional_train_only_normalization=optional,
    )


def build(root, out):
    v2, raw = root / "data/data_processed_v2/cwru-v2", root / "data/raw/cwru_raw"
    ref = read(v2 / "summary.json")
    files, excluded, x = reconstruct(v2, ref, raw)
    mean, std = scaler(x["train"])
    y = {}
    summary = dict(
        dataset="CWRU V3 (10 classes, 7/14/21 mil, 0/1/2 HP to 3 HP)",
        task="cwru_v3",
        num_classes=len(CLASSES),
        primary_metric="macro_f1",
        label_rule="0 Normal. 1-3 IR, 4-6 Ball, 7-9 OR, each in ascending defect diameter (7/14/21 mil). Merge outer-ring positions and fault locations. Exclude all 28 mil.",
        split_seeds=list(SEEDS),
        storage="x_train/y_train hold the complete retained training pool. Apply splits/seed*.json to exclude overlapping Normal windows.",
        scheme="2A+C1+N2",
        window_samples=WINDOW,
        window_size=30,
        target_dim=28,
        sampling_rate_hz=12000,
        class_names=dict(enumerate(CLASSES)),
        channel_policy=ref["channel_policy"].replace("109", "101"),
        representation=ref["representation"],
        normal_resampling=ref["normal_resampling"],
        split_policy=ref["split_policy"],
        stride_policy=ref["stride_policy"],
        source_file_count=len(files),
        file_counts=dict(Counter(r["section"] for r in files)),
        files=files,
        excluded_28mil=excluded,
        raw_sha256={r["file"]: r["sha256"] for r in files},
        source_manifest_sha256=ref["source_manifest_sha256"],
        v2_summary_sha256=digest(v2 / "summary.json"),
        scaler=dict(
            ref["scaler"],
            mean=mean.tolist(),
            std=std.tolist(),
            fit="retained 0/1/2 HP pool including validation, before seed-specific splitting",
        ),
        class_counts={},
        split_file_counts={},
        splits={},
    )
    signatures = {}
    for split in ("train", "test"):
        subset = [r for r in files if r["split"] == split]
        y[split] = np.repeat([r["class_id"] for r in subset], [r["window_count"] for r in subset]).astype(
            np.int64
        )
        features = ((x[split] - mean) / std).astype(np.float32)
        require(
            features.shape == (len(y[split]), 30, 28) and np.isfinite(features).all(),
            f"Bad output array {split}",
        )
        signatures[split] = {hashlib.sha256(w.tobytes()).digest() for w in features}
        for key, data in (("x_" + split, features), ("y_" + split, y[split])):
            np.save(out / (key + ".npy"), data, allow_pickle=False)
            summary[key + "_shape"] = list(data.shape)
            summary[key + "_dtype"] = str(data.dtype)
        summary["y_" + split + "_range"] = [int(y[split].min()), int(y[split].max())]
        summary["class_counts"][split] = counts(y[split])
        summary["split_file_counts"][split] = dict(
            total_files=len(subset),
            by_section=dict(Counter(r["section"] for r in subset)),
            by_class=dict(Counter(r["class_id"] for r in subset)),
        )
    require(not signatures["train"] & signatures["test"], "Exact duplicate waveform across train and test")
    summary["train_test_duplicate_windows"] = 0
    with (out / "windows.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "split",
                "index",
                "v2_index",
                "file",
                "load_hp",
                "class_id",
                "official_label",
                "fault_mil",
                "aligned_start",
                "aligned_end_exclusive",
            ]
        )
        for r in files:
            for j, index in enumerate(range(*r["output_range"])):
                start = j * r["stride"]
                writer.writerow(
                    [
                        r["split"],
                        index,
                        r["v2_output_range"][0] + j,
                        r["file"],
                        r["load_hp"],
                        r["class_id"],
                        r["official_label"],
                        r["fault_mil"],
                        start,
                        start + WINDOW,
                    ]
                )
    summary["array_sha256"] = {p.name: digest(p) for p in sorted(out.glob("*.npy"))}
    summary["windows_sha256"] = digest(out / "windows.csv")
    (out / "splits").mkdir()
    for seed in SEEDS:
        source = root / "save" / BATCH / f"seed{seed}" / "validation_manifest.json"
        split = project_split(
            source,
            seed,
            files,
            x["train"],
            y["train"],
            len(y["test"]),
            summary["array_sha256"],
            ref,
            mean,
            std,
        )
        key = f"splits/seed{seed}.json"
        write(out / key, split)
        summary["splits"][seed] = dict(
            path=key,
            sha256=digest(out / key),
            train_size=split["train_size"],
            validation_size=split["validation_size"],
            dropped_overlap_windows=split["dropped_overlap_windows"],
        )
    write(out / "summary.json", summary)
    return summary


def prepare(project_root=None, output_dir=None):
    root = find_root(project_root)
    out = Path(output_dir).absolute() if output_dir else root / "data/data_processed_v3/cwru_v3"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cwru-", dir=out.parent) as temp:
        tmp = Path(temp) / "cwru_v3"
        tmp.mkdir()
        summary = build(root, tmp)
        publish(tmp, out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result = prepare(args.project_root, args.output_dir)
    print(f"CWRU v3  10 classes  {result['x_train_shape']}  {result['x_test_shape']}")
