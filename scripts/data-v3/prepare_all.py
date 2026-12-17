"""Rebuild and/or validate all four V3 datasets using CPU only. No training imports."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from v3_common import BATCH, SEEDS, digest, project_root, require
import numpy as np
from check_cmapss_v3 import check as check_cmapss

DATASETS = ("cwru_v3", "cmapss_v3b", "cmapss_v3c126", "tep_v3")


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def verify(root, folder):
    name = folder.name
    meta = load(folder / "summary.json")
    require(meta["task"] == name, f"{name}: incorrect summary")
    hashes = {
        **meta["array_sha256"],
        **meta.get("supervision_sha256", {}),
        "windows.csv": meta["windows_sha256"],
    }
    if "offsets_sha256" in meta:
        hashes["engine_offsets.csv"] = meta["offsets_sha256"]
    if "transform_sha256" in meta:
        hashes["transform.npz"] = meta["transform_sha256"]
    for file, ref in hashes.items():
        require(digest(folder / file) == ref, f"Hash mismatch in {name}/{file}")
    classes = meta.get("num_classes")
    labels = {}
    for part in ["train", "test"]:
        x, y = (
            np.load(folder / f"{prefix}_{part}.npy", mmap_mode="r", allow_pickle=False)
            for prefix in ("x", "y")
        )
        require(
            x.dtype == np.float32 and x.shape == (len(y), 30, 28) and y.ndim == 1, f"{name}: invalid shape"
        )
        require(np.isfinite(x).all() and np.isfinite(y).all(), f"{name}: non-finite data")
        if classes:
            require(y.dtype == np.int64 and np.array_equal(np.unique(y), np.arange(classes)), name)
        if name == "tep_v3":
            v2 = root / "data/data_processed_v2/tep"
            require(digest(v2 / f"x_{part}.npy") == hashes[f"x_{part}.npy"], "TEP features changed")
            require(np.array_equal(y > 0, np.load(v2 / f"y_{part}.npy")), "TEP labels changed")
        labels[part] = y
    if name == "cwru_v3":
        require(len(meta["files"]) == 101 and len(meta["excluded_28mil"]) == 8, "CWRU file count")
        for f in meta["files"]:
            require((f["load_hp"] == 3) == (f["split"] == "test"), f["file"])
            start, end = f["output_range"]
            require(np.all(labels[f["split"]][start:end] == f["class_id"]), f["file"])
    sizes = []
    for seed in SEEDS:
        split_path = folder / "splits" / f"seed{seed}.json"
        sp = load(split_path)
        if name == "cwru_v3":
            require(digest(split_path) == meta["splits"][str(seed)]["sha256"], f"CWRU split changed: {seed}")
            require(sp["train_val_sample_overlap"] == 0, f"CWRU overlap: {seed}")
        if name == "tep_v3":
            require(sp["summary_sha256"] == digest(folder / "summary.json"), f"TEP summary changed: {seed}")
        require(sp["source_sha256"] == meta["array_sha256"] and sp["seed"] == seed, f"{name}: seed {seed}")
        require(sp["source_size"] == len(labels["train"]) and sp["test_size"] == len(labels["test"]), name)
        indices = [sp[k] for k in ("train_indices", "validation_indices")]
        for part, ix in zip(["train", "validation"], indices):
            expect = np.arange(classes or 126)
            require(
                sp[part + "_size"] == len(ix) and np.array_equal(np.unique(labels["train"][ix]), expect),
                f"{name}: missing class or label for {seed}/{part}",
            )
            hist = np.bincount(labels["train"][ix].astype(np.int64), minlength=len(expect))
            if name == "cwru_v3":
                ref = sp[part + "_class_counts"]
            elif name == "tep_v3":
                ref = meta["class_counts"][part]
            else:
                ref = sp[part + "_rul_counts"]
            if isinstance(ref, dict):
                ref = [ref[str(i)] for i in expect]
            require(np.array_equal(hist, ref), f"{name}: incorrect label counts, seed {seed}/{part}")
        require(
            np.array_equal(
                np.sort(indices[0] + indices[1] + sp.get("dropped_indices", [])),
                np.arange(len(labels["train"])),
            ),
            f"{name}: inconsistent split {seed}",
        )
        if name == "tep_v3":
            prev = load(root / "save" / BATCH / f"seed{seed}" / "validation_manifest.json")["tasks"]["tep"]
            for key in ["train_indices", "validation_indices", "train_run_ids", "validation_run_ids"]:
                require(prev[key] == sp[key], f"TEP split changed: {seed} {key}")
        sizes.append("/".join(str(len(i)) for i in indices))
    print(f'PASS {name}  train/val: {", ".join(sizes)}  test: {len(labels["test"])}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path)
    ap.add_argument("--data-root", type=Path, help="Parent directory for all four datasets")
    ap.add_argument("--check-only", action="store_true", help="Read-only verification of existing outputs")
    args = ap.parse_args()
    root = project_root(args.project_root)
    data = (args.data_root or root / "data/data_processed_v3").absolute()
    if not args.check_only:
        for name in DATASETS:
            script = Path(__file__).with_name("prepare_" + name + ".py")
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(script),
                    "--project-root",
                    str(root),
                    "--output-dir",
                    str(data / name),
                ],
                check=True,
            )
    print("Seed order:", *SEEDS)
    for name in DATASETS:
        verify(root, data / name)
    check_cmapss(root, data)


if __name__ == "__main__":
    main()
