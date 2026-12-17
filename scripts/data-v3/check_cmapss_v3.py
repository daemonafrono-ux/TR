"""Read-only CPU audit of both V3 C-MAPSS datasets against the raw tracks and batch 012."""

import argparse
import csv
import json
from pathlib import Path

from v3_common import digest, project_root, require, SEEDS, BATCH
import numpy as np
import sentencepiece as spm

SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def check_targets(folder, tokenizer, soft):
    table = read(folder / "rul_vocab.json")
    values = list(range(0, 126, 5 if soft else 1))
    tokens = [str(y if y != 112 else 126) for y in values]
    ids = [tokenizer.piece_to_id(x) for x in tokens]
    require(len(set(ids)) == len(ids) and tokenizer.unk_id() not in ids, "Repeated or missing token")
    require(table["tokens"] == tokens and table["token_ids"] == ids and table["values"] == values, folder)
    require(soft or ids[112] == 21976, "Expected reserved 126 token for RUL 112")
    for part in ("train", "test"):
        y = array(folder / f"y_{part}.npy")
        target = array(folder / f"target_{part}.npy")
        if soft:
            expected = np.maximum(0, 5 - np.abs(y[:, None] - values)) / 5
            require(target.shape == expected.shape and target.dtype == np.float32, "Invalid V3-B shape/dtype")
            np.testing.assert_allclose(target, expected, atol=1e-7, rtol=0)
            np.testing.assert_allclose(target @ values, y, atol=1e-5, rtol=0)
        else:
            require(target.dtype == np.int64 and np.array_equal(target, y), "Invalid V3-C126 class indices")


def reconstruct(folder, raw, metadata):
    offsets = rows(folder / "engine_offsets.csv")
    plan = {(r["subset"], int(r["engine_id"])): (int(r["length"]), int(r["offset"])) for r in offsets}
    require(len(offsets) == len(plan) == 709, "Unexpected or duplicated engine key")
    mean, std = (np.array(metadata["scaler"][k], np.float32) for k in ("mean", "std"))
    windows = rows(folder / "windows.csv")
    require(len(windows) == 20631 + 707, "Unexpected window count")
    indices = {}
    for part, size in (("train", 20631), ("test", 707)):
        x, y = (array(folder / f"{k}_{part}.npy") for k in ("x", "y"))
        require(x.dtype == y.dtype == np.float32 and x.shape == (size, 30, 28) and y.shape == (size,), part)
        log = {int(r["index"]): r for r in windows if r["split"] == part}
        require(set(log) == set(range(size)), f"Invalid {part} index")
        pos = 0
        for fd in SUBSETS:
            data = np.loadtxt(raw / f"{part}_{fd}.txt", dtype=np.float32)
            test_rul = np.loadtxt(raw / f"RUL_{fd}.txt", dtype=int)
            for engine, track in enumerate(np.split(data, np.flatnonzero(np.diff(data[:, 0])) + 1), 1):
                key, length = (fd, engine), len(track)
                require(
                    (track[:, 0] == engine).all() and np.array_equal(track[:, 1], np.arange(1, length + 1)),
                    key,
                )
                features = (np.pad(track[:, 2:], ((0, 0), (0, 4))) - mean) / std
                if part == "train":
                    n, offset = plan[key]
                    require(n == length and 0 <= offset < 5, key)
                    # Ascending cycle filter, independent of the preparation loop.
                    ends = [end for end in range(30, n + 1) if n - end < 150 and (n - end) % 5 == offset]
                    indices[key] = list(range(pos, pos + len(ends)))
                else:
                    ends = [length]
                for end in ends:
                    r = log[pos]
                    actual = length - end if part == "train" else int(test_rul[engine - 1])
                    require((r["subset"], int(r["engine_id"])) == key and int(r["end"]) == end, (part, pos))
                    require(
                        int(r["raw_rul"]) == actual and int(r["rul"]) == y[pos] == min(actual, 125),
                        (part, pos),
                    )
                    if part == "train":
                        require(int(r["start"]) == end - 29 and int(r["offset"]) == offset, (part, pos))
                    expected = features[np.maximum(np.arange(end - 30, end), 0)]
                    require(np.allclose(x[pos], expected, rtol=1e-5, atol=1e-5), (part, pos, key))
                    pos += 1
        require(pos == size, f"Incomplete {part} reconstruction")
    return indices, plan


def check(project, data):
    batch = project / "save" / BATCH
    v2 = project / "data/data_processed_v2/cmapss-v2"
    b, c = data / "cmapss_v3b", data / "cmapss_v3c126"
    meta = read(v2 / "summary.json")
    tok = spm.SentencePieceProcessor(model_file=str(project / "models/t5-base/spiece.model"))
    for file in (
        "x_train.npy",
        "y_train.npy",
        "x_test.npy",
        "y_test.npy",
        "windows.csv",
        "engine_offsets.csv",
    ):
        require(digest(b / file) == digest(c / file), f"V3-B and V3-C126 differ in {file}")
        if "_test" in file:
            require(digest(b / file) == digest(v2 / file) == meta["array_sha256"][file], file)
    for folder in (b, c):
        scale = read(folder / "summary.json")["scaler"]
        require(all(scale[k] == meta["scaler"][k] for k in ("mean", "std")), folder)
        check_targets(folder, tok, folder == b)
    indices, plan = reconstruct(b, project / "data/raw/cmapss_raw", meta)
    labels = array(b / "y_train.npy")
    require(np.count_nonzero(labels == 125) == 3004, "Unexpected plateau count")
    for seed in SEEDS:
        ref = read(batch / f"seed{seed}/validation_manifest.json")["tasks"]["cmapss-v2"]
        for folder in (b, c):
            split = read(folder / f"splits/seed{seed}.json")
            require(split["normalization"] == ref["normalization"], f"Normalization differs at seed {seed}")
            for part in ("train", "validation"):
                field = f"{part}_engine_ids"
                keys = [tuple(key) for key in ref[field]]
                require(sorted(split[field]) == sorted(ref[field]), (seed, part, field))
                expected = sorted(i for key in keys for i in indices[key])
                require(split[f"{part}_indices"] == expected, (seed, part, "indices"))
                for fd in SUBSETS:
                    group = [key for key in keys if key[0] == fd]
                    subset = labels[[i for key in group for i in indices[key]]]
                    counts = np.bincount([plan[key][1] for key in group], minlength=5)
                    require(
                        np.ptp(counts) <= 1 and np.array_equal(np.unique(subset), np.arange(126)),
                        (seed, part, fd),
                    )
    print("PASS C-MAPSS V3-B and V3-C126: 20,631 train-source windows, 707 test, 32/32 full label coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    root = project_root(args.project_root)
    check(root, args.data_root or root / "data/data_processed_v3")
