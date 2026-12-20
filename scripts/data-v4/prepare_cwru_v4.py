"""Build CWRU V4 on CPU. Use --check-only to rebuild in memory and compare every file.

Keep the V3 recording order, labels, validation blocks, dropped windows and test set.
Append eligible 48 kHz DE fault recordings to training only. Stored features are raw
12 kHz float32 windows. Apply the selected seed's affine normalization to all folds.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = next(p for p in (*Path(__file__).absolute().parents, Path.cwd())
            if (p / "scripts/data-v3/prepare_cwru_v3.py").is_file())
sys.path[:0] = [str(ROOT / "scripts/data-v2"), str(ROOT / "scripts/data-v3")]
from v3_common import SEEDS, digest, require  # Disable CUDA before importing NumPy.
from prepare_cwru_v2 import TABLES, TableLinks
from prepare_cwru_v3 import CLASSES, WINDOW, counts, read, scaler
del sys.path[:2]

import numpy as np
from scipy.io import loadmat
from scipy.signal import decimate

TASK = "cwru-v4"
RAW = ROOT / "data/raw/cwru_raw"
V3 = ROOT / "data/data_processed_v3/cwru_v3"
OUT = ROOT / "data/data_processed_v4" / TASK
EXTRA = "48k_drive_end"
TABLE_URL = "https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data"
SNAPSHOT = TABLE_URL.split("/")[-1] + ".html"
V3_SIZE, ADDED, TEST_SIZE = 11977, 4451, 3611
TRAIN_SIZES = {7: 14027, 42: 14036, 3407: 14043, 2025: 14030}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def official_tables(snapshot):
    """Check HTML row, fault column and load suffix independently of the MAT filename."""
    mapping, tables = {}, {}
    for section, (url, expected, hp_col) in {**TABLES, EXTRA: (TABLE_URL, 52, 1)}.items():
        name = url.split("/")[-1] + ".html"
        path = (OUT if section == EXTRA else ROOT / "scripts/data-v2") / name
        data = snapshot if section == EXTRA else path.read_bytes()
        tables[url] = dict(snapshot=str(path.relative_to(ROOT)), sha256=sha(data))
        parser = TableLinks()
        parser.feed(data.decode())
        require(len(parser.links) == expected, f"Wrong number of MAT links on {url}")
        for link in parser.links:
            label, row, col = link["text"], link["row_cells"], link["column"]
            match = re.fullmatch(r"(Normal|(?:IR|B|OR)(?:007|014|021|028))(?:@(3|6|12))?_([0-3])", label)
            require(match, f"Unknown CWRU label {label}")
            fault, angle, hp = match.groups()
            allowed = (2,) if fault == "Normal" else (3,) if fault.startswith("IR") else (
                (4,) if fault.startswith("B") else (5, 6, 7))
            require(col in allowed and (fault == "Normal") == (section == "normal_baseline")
                    and (angle is not None) == fault.startswith("OR") and row[hp_col] == hp,
                    f"Conflicting column or motor load for {label}")
            if section == EXTRA and angle:
                require(col == {"6": 5, "3": 6, "12": 7}[angle], f"Wrong outer position for {label}")
            rel = section + "/" + Path(urlparse(link["url"]).path).name
            require(rel not in mapping, f"Duplicate table entry for {rel}")
            mapping[rel] = dict(file=rel, section=section, official_label=label, load_hp=int(hp),
                                class_name=fault, table_column=col, table_url=url, download_url=link["url"],
                                outer_position_clock=int(angle) if angle else None,
                                nominal_rpm=int(row[hp_col + 1]))
    return mapping, tables


def read_signal(info, source):
    rel = info["file"]
    path = RAW / rel
    require(source["section"] == info["section"] and source["url"] == info["download_url"]
            and source["bytes"] == path.stat().st_size and digest(path) == source["sha256"],
            f"Manifest mismatch for {rel}")
    data = loadmat(path)
    require(set(source["keys"]) == {k for k in data if not k.startswith("__")}, f"MAT keys changed for {rel}")
    channels = {}
    for key in sorted(k for k in data if k.endswith("_DE_time")):
        x = np.asarray(data[key], dtype=np.float64).reshape(-1)
        require(len(x) >= WINDOW and np.isfinite(x).all() and np.ptp(x) > 0, f"Bad signal {rel}/{key}")
        channels[key] = dict(samples=len(x), sha256=sha(x.tobytes()))
    prefix = "X" + path.stem.zfill(3)
    key = prefix + "_DE_time"
    rpm = int(data[prefix + "RPM"].item()) if prefix + "RPM" in data else None
    info.update(sha256=source["sha256"], measured_rpm=rpm, de_channels=channels)
    if rel == EXTRA + "/174.mat":
        require(set(channels) == {"X173_DE_time"}, "Recheck the channel mismatch in 174.mat")
        return None
    require(key in channels, f"No file-matched DE channel in {rel}")
    info.update(de_channel=key, ignored_de_channels=sorted(set(channels) - {key}))
    if info["section"] == EXTRA:
        require(rpm is not None and abs(rpm - info["nominal_rpm"]) <= 12, f"Unexpected RPM in {rel}")
    return np.asarray(data[key], dtype=np.float64).reshape(-1)


def reconstruct(ref, mapping):
    manifest = RAW / "manifest.json"
    require(digest(manifest) == ref["source_manifest_sha256"], "CWRU source manifest changed")
    sources = {r["file"]: r for r in read(manifest)["files"]}
    require(set(sources) == set(mapping), "MAT manifest and official tables disagree")
    old = {r["file"]: r for r in ref["files"]}
    extra = [rel for rel in mapping if rel.startswith(EXTRA + "/")]
    require(len(old) == 101 and set(old) | set(extra) | {r["file"] for r in ref["excluded_28mil"]}
            == set(mapping), "Unexpected V3 source set")
    for name, h in {**ref["array_sha256"], "windows.csv": ref["windows_sha256"]}.items():
        require(digest(V3 / name) == h, f"V3 source changed: {name}")
    v3 = {Path(n).stem: np.load(V3 / n, mmap_mode="r") for n in ref["array_sha256"]}
    mean, std = (np.asarray(ref["scaler"][k]) for k in ("mean", "std"))
    arrays, files, excluded, alerts = {}, [], [], []
    size = {"train": 0, "test": 0}
    for split, total in (("train", V3_SIZE + ADDED), ("test", TEST_SIZE)):
        arrays["x_" + split] = np.empty((total, 30, 28), dtype=np.float32)
        arrays["y_" + split] = np.empty(total, dtype=np.int64)

    # Preserve V3 indices, then append new records in official table order.
    for rel in [*old, *extra]:
        info = mapping[rel]
        x = read_signal(info, sources[rel])
        hp, name = info["load_hp"], info["class_name"]
        if x is None or (rel in extra and hp == 3):
            reason = "No X174_DE_time, only X173_DE_time" if x is None else "3 HP, preserve V3 test set"
            excluded.append(dict(info, reason=reason))
            continue
        if info["measured_rpm"] is None or abs(info["measured_rpm"] - info["nominal_rpm"]) > 12:
            alerts.append(dict(file=rel, nominal_rpm=info["nominal_rpm"], measured_rpm=info["measured_rpm"],
                               decision="Retain V3 official load and split"))
        split = "test" if hp == 3 else "train"
        stride = 210 if name == "Normal" and split == "train" else WINDOW
        factor = 4 if info["section"] in ("normal_baseline", EXTRA) else 1
        signal = decimate(x, factor, zero_phase=True) if factor > 1 else x
        windows = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::stride]
        blocks = windows.reshape(-1, 30, 28).astype(np.float32)
        require(np.isfinite(blocks).all(), f"Invalid output for {rel}")
        lo, hi = size[split], size[split] + len(blocks)
        size[split] = hi
        end = (len(blocks) - 1) * stride + WINDOW
        info.update(class_id=CLASSES.index(name), fault_mil=0 if name == "Normal" else int(name[-3:]),
                    split=split, stride=stride, raw_samples=len(x), aligned_samples=len(signal),
                    decimation_factor=factor, source_sampling_rate_hz=12000 * factor, sampling_rate_hz=12000,
                    window_count=len(blocks), output_range=[lo, hi], first_window_start_sample=0,
                    last_window_end_sample=end, unused_tail_samples=len(signal) - end)
        if rel in old:
            require(all(info[k] == val for k, val in old[rel].items() if not k.startswith("v2_")),
                    f"V3 file metadata mismatch for {rel}")
            require(np.array_equal(((blocks - mean) / std).astype(np.float32), v3["x_" + split][lo:hi])
                    and np.all(v3["y_" + split][lo:hi] == info["class_id"]), f"V3 mismatch for {rel}")
        arrays["x_" + split][lo:hi] = blocks
        arrays["y_" + split][lo:hi] = info["class_id"]
        files.append(info)

    require(size == {"train": V3_SIZE + ADDED, "test": TEST_SIZE} and len(files) == 139
            and len(excluded) == 14 and len(v3["x_train"]) == V3_SIZE and len(v3["x_test"]) == TEST_SIZE,
            "Unexpected CWRU V4 source or window counts")
    signatures = {r["de_channels"][r["de_channel"]]["sha256"] for r in files}
    require(len(signatures) == len(files), "Duplicate selected DE signals")
    hashes = {sha(w.tobytes()) for split in size for w in arrays["x_" + split]}
    require(len(hashes) == sum(size.values()), "Duplicate windows in or across CWRU pools")
    return arrays, files, excluded, alerts


def project_split(seed, ref, arrays, files, hashes):
    parent = ref["splits"][str(seed)]
    path = V3 / parent["path"]
    require(digest(path) == parent["sha256"], f"Changed V3 split for seed {seed}")
    old = read(path)
    x, y = arrays["x_train"], arrays["y_train"]
    train = old["train_indices"] + list(range(V3_SIZE, len(y)))
    val, dropped = old["validation_indices"], old["dropped_indices"]
    require(old["seed"] == seed and old["source_size"] == V3_SIZE and old["test_size"] == TEST_SIZE
            and old["source_sha256"] == ref["array_sha256"] and len(train) == TRAIN_SIZES[seed]
            and sorted(train + val + dropped) == list(range(len(y))), f"Invalid partition for seed {seed}")
    # Check sample intervals, including dense Normal windows near the validation block.
    is_val = np.zeros(len(y), dtype=bool)
    is_val[val] = True
    is_train = np.zeros(len(y), dtype=bool)
    is_train[train] = True
    for r in files:
        if r["split"] != "train":
            continue
        lo, hi = r["output_range"]
        occupied = np.zeros(r["aligned_samples"], dtype=bool)
        for start in np.flatnonzero(is_val[lo:hi]) * r["stride"]:
            require(not occupied[start:start + WINDOW].any(), f"Validation overlap in {r['file']}")
            occupied[start:start + WINDOW] = True
        for start in np.flatnonzero(is_train[lo:hi]) * r["stride"]:
            require(not occupied[start:start + WINDOW].any(), f"Train/validation overlap in {r['file']}")
    mean, std = scaler(x[train])
    normalization = dict(fit="training fold only", mean=mean.tolist(), std=std.tolist(),
                         scale=(1 / std).tolist(), shift=(-mean / std).tolist())
    return dict(seed=seed, source_size=len(y), source_sha256=hashes, v3_split_sha256=parent["sha256"],
                train_indices=train, validation_indices=val, dropped_indices=dropped,
                train_size=len(train), validation_size=len(val), test_size=TEST_SIZE,
                train_class_counts=counts(y[train]), validation_class_counts=counts(y[val]),
                train_loads_hp=[0, 1, 2], test_loads_hp=[3], dropped_overlap_windows=len(dropped),
                train_val_sample_overlap=0, normalization=normalization)


def window_csv(files):
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    fields = ("file", "load_hp", "class_id", "official_label", "fault_mil", "de_channel")
    writer.writerow(["split", "index", "v3_index", *fields, "aligned_start", "aligned_end_exclusive"])
    for r in files:
        for j, i in enumerate(range(*r["output_range"])):
            start = j * r["stride"]
            writer.writerow([r["split"], i, "" if r["section"] == EXTRA else i,
                             *(r[k] for k in fields), start, start + WINDOW])
    return data.getvalue().encode()


def build(snapshot):
    ref = read(V3 / "summary.json")
    mapping, tables = official_tables(snapshot)
    arrays, files, excluded, alerts = reconstruct(ref, mapping)
    extra = [r for r in files if r["section"] == EXTRA]
    require(len(extra) == 38 and all(r["split"] == "train" and r["stride"] == WINDOW for r in extra)
            and sum(r["window_count"] for r in extra) == ADDED, "Incorrect 48 kHz training extension")
    meta = {k: ref[k] for k in ("num_classes", "class_names", "label_rule", "primary_metric", "window_samples",
                                "window_size", "target_dim", "sampling_rate_hz", "stride_policy",
                                "excluded_28mil", "source_manifest_sha256", "split_policy")}
    meta.update(task=TASK, dataset="CWRU V4", v3_summary_sha256=digest(V3 / "summary.json"),
                storage="Unscaled 12 kHz float32 windows. Apply x * scale + shift from the seed split to all folds.",
                channel_policy="File-matched Xnnn_DE_time only. Resample Normal and 48k_drive_end with "
                               "scipy.signal.decimate(x, 4, zero_phase=True) on each recording.",
                official_tables=tables, source_file_count=len(files), files=files,
                file_counts=dict(Counter(r["section"] for r in files)), excluded_48k=excluded,
                rpm_review=alerts, duplicate_selected_signals=0, duplicate_windows=0, train_test_duplicate_windows=0,
                added_train_windows=ADDED, added_train_files=len(extra),
                added_class_counts={str(i): int(n) for i, n in enumerate(np.bincount(arrays["y_train"][V3_SIZE:]))},
                class_counts={s: counts(arrays["y_" + s]) for s in ("train", "test")},
                split_seeds=list(SEEDS), splits={}, array_sha256={})
    payloads = {SNAPSHOT: snapshot, "windows.csv": window_csv(files)}
    meta["windows_sha256"] = sha(payloads["windows.csv"])
    for key, array in arrays.items():
        buf = io.BytesIO()
        np.save(buf, array, allow_pickle=False)
        name = key + ".npy"
        payloads[name] = buf.getvalue()
        meta["array_sha256"][name] = sha(payloads[name])
        meta[key + "_shape"], meta[key + "_dtype"] = list(array.shape), str(array.dtype)
    for seed in SEEDS:
        split = project_split(seed, ref, arrays, files, meta["array_sha256"])
        name = f"splits/seed{seed}.json"
        payloads[name] = encode(split)
        meta["splits"][seed] = dict(path=name, sha256=sha(payloads[name]), train_size=split["train_size"],
                                    validation_size=split["validation_size"], test_size=split["test_size"],
                                    dropped_overlap_windows=split["dropped_overlap_windows"])
    payloads["summary.json"] = encode(meta)
    return payloads, meta


def prepare(check_only=False):
    require(not OUT.is_symlink() and not (OUT / "splits").is_symlink(), "Unexpected output symlink")
    cache = OUT / SNAPSHOT
    if cache.exists() or check_only:
        snapshot = cache.read_bytes()
    else:
        req = Request(TABLE_URL, headers={"User-Agent": "TR dataset preparation"})
        with urlopen(req, timeout=60) as response:
            snapshot = response.read()
    payloads, meta = build(snapshot)
    missing = []
    for name, data in payloads.items():
        path = OUT / name
        if path.is_symlink() or (path.exists() and (not path.is_file() or digest(path) != sha(data))):
            raise FileExistsError(f"Conflicting output, refusing to overwrite {path}")
        if not path.exists():
            missing.append(name)
    if missing:
        require(not check_only, f"Missing CWRU V4 outputs: {missing}")
        (OUT / "splits").mkdir(parents=True, exist_ok=True)
        # Stage complete files locally. Hard links fail safely if a destination appeared meanwhile.
        with TemporaryDirectory(dir=OUT, prefix=".stage-") as tmp:
            for name in missing:
                stage = Path(tmp) / Path(name).name
                stage.write_bytes(payloads[name])
                os.link(stage, OUT / name)
                require(digest(OUT / name) == sha(payloads[name]), f"Write verification failed for {name}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Compare against raw sources without writing")
    result = prepare(parser.parse_args().check_only)
    print(TASK, result["x_train_shape"], result["x_test_shape"], "verified")
    for seed, item in result["splits"].items():
        print(f"seed {seed}: train {item['train_size']} validation {item['validation_size']} test {item['test_size']}")
