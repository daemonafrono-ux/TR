"""Deterministic C-MAPSS v3 preprocessing. Source files are opened read-only."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

from v3_common import BATCH, SEEDS, digest, project_root, publish, require
import numpy as np
import sentencepiece as spm
from sklearn.model_selection import train_test_split

FDS = ("FD001", "FD002", "FD003", "FD004")
WINDOW, DIM, CAP, KEEP, STRIDE = 30, 28, 125, 25, 5
OFFSET_SEED = 42
ARRAYS = ("x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy")


def read(path):
    return path.read_text(encoding="utf-8")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def load_source(project):
    root = project / "data/raw/cmapss_raw"
    ref = project / "data/data_processed_v2/cmapss-v2"
    meta = json.loads(read(ref / "summary.json"))
    require(
        [meta[k] for k in ("window_size", "target_dim", "rul_cap", "rul125_max_keep_before_stride", "stride")]
        == [WINDOW, DIM, CAP, KEEP, STRIDE],
        "Unexpected v2 sampling configuration",
    )
    require(tuple(meta["subsets"]) == FDS, "Unexpected C-MAPSS subset order")
    for fd in FDS:
        for kind in ("train", "test", "RUL"):
            path = root / f"{kind}_{fd}.txt"
            require(digest(path) == meta["raw_sha256"][path.name], f"Raw source differs from v2: {path}")
    for name in ARRAYS:
        require(digest(ref / name) == meta["array_sha256"][name], f"v2 array differs: {name}")
    trajectories = {"train": {}, "test": {}}
    official = {}
    for fd in FDS:
        for part in trajectories:
            raw = np.loadtxt(root / f"{part}_{fd}.txt", dtype=np.float32)
            require(raw.shape[1] == 26 and np.isfinite(raw).all(), f"Invalid features in {fd}")
            # Split on engine boundaries. ID and cycle are metadata, never sensor columns.
            cuts = np.flatnonzero(np.diff(raw[:, 0])) + 1
            for eid, a in enumerate(np.split(raw, cuts), 1):
                require(
                    (a[:, 0] == eid).all() and np.array_equal(a[:, 1], np.arange(1, len(a) + 1)),
                    f"Non-contiguous engine or cycles: {part} {fd} {eid}",
                )
                trajectories[part][fd, eid] = np.pad(a[:, 2:], ((0, 0), (0, DIM - 24)))
            require(len(cuts) + 1 == meta["per_subset"][fd][part + "_engines"], f"Wrong engine count: {fd}")
        labels = np.loadtxt(root / f"RUL_{fd}.txt", dtype=np.int64).reshape(-1)
        require(len(labels) == meta["per_subset"][fd]["test_engines"] and (labels >= 0).all(), fd)
        official.update({(fd, j): int(y) for j, y in enumerate(labels, 1)})
    return trajectories, official, meta


def engine_splits(project, keys, meta):
    # Rebuild exactly the original subset-stratified 80/20 engine partitions.
    train_mask, references = {}, {}
    for seed in SEEDS:
        train, val = train_test_split(
            keys, test_size=0.2, random_state=seed, stratify=[key[0] for key in keys]
        )
        train, val = set(train), set(val)
        file = project / "save" / BATCH / f"seed{seed}" / "validation_manifest.json"
        if file.is_file():
            record = json.loads(read(file))["tasks"]["cmapss-v2"]
            require(
                train == set(map(tuple, record["train_engine_ids"]))
                and val == set(map(tuple, record["validation_engine_ids"]))
                and record["source_sha256"] == meta["array_sha256"],
                f"Mismatch with 012, seed {seed}",
            )
            references[seed] = record
        train_mask[seed] = np.array([key in train for key in keys])
    return train_mask, references


def balance_offsets(keys, masks):
    """Use engine memberships only. No trajectory lengths, labels or test data in this step."""
    rng = np.random.default_rng(OFFSET_SEED)
    offsets = np.empty(len(keys), dtype=int)
    for fd in FDS:
        ii = np.array([i for i, key in enumerate(keys) if key[0] == fd])
        offsets[rng.permutation(ii)] = np.arange(len(ii)) % STRIDE
        train = np.stack([masks[seed][ii] for seed in SEEDS]).astype(np.int64)
        memberships = np.vstack([train, 1 - train])
        a = offsets[ii].copy()
        left, right = np.triu_indices(len(ii), k=1)
        delta = memberships[:, right] - memberships[:, left]
        # Minimize sum of squared bucket counts over all eight splits. Ordered
        # pairs and first minimum break ties deterministically. Counts are integral.
        while True:
            counts = memberships @ np.eye(STRIDE, dtype=int)[a]
            if np.ptp(counts, axis=1).max() <= 1:
                break
            change = 2 * np.sum((counts[:, a[left]] - counts[:, a[right]] + delta) * delta, axis=0)
            best = int(np.argmin(change))
            require(change[best] < 0, f"Could not balance all 012 partitions: {fd}")
            i, j = left[best], right[best]
            a[i], a[j] = a[j], a[i]
        require(np.ptp(np.bincount(a, minlength=STRIDE)) <= 1, f"Offset imbalance: {fd}")
        offsets[ii] = a
    return offsets


def build_windows(out, tracks, official, offsets, meta):
    mean = np.array(meta["scaler"]["mean"], dtype=np.float32)
    std = np.array(meta["scaler"]["std"], dtype=np.float32)
    require(mean.shape == std.shape == (DIM,) and np.all(std > 0), "Bad reference scaler")
    plans, counts = [], {}
    for i, ((fd, eid), tr) in enumerate(tracks["train"].items()):
        length, offset = len(tr), int(offsets[i])
        earliest = max(WINDOW, length - CAP - (KEEP - 1))
        ends = list(range(length - offset, earliest - 1, -STRIDE))[::-1]
        require(ends and ends[-1] == length - offset, "Invalid anchor")
        plans.append((fd, eid, length, offset, ends))
        d = counts.setdefault(
            fd,
            dict(
                train_engines=0,
                train_windows=0,
                train_rul125_windows=0,
                test_windows=meta["per_subset"][fd]["test_windows"],
            ),
        )
        d["train_engines"] += 1
        d["train_windows"] += len(ends)
        d["train_rul125_windows"] += sum(length - e >= CAP for e in ends)
    save_csv(
        out / "engine_offsets.csv",
        ["subset", "engine_id", "offset", "length"],
        ((fd, eid, off, n) for fd, eid, n, off, _ in plans),
    )
    rows, labels = [], {}
    repeats = np.array([len(p[-1]) for p in plans])
    for part, size in [("train", int(repeats.sum())), ("test", len(official))]:
        x = np.lib.format.open_memmap(
            out / f"x_{part}.npy", mode="w+", dtype=np.float32, shape=(size, WINDOW, DIM)
        )
        y = np.empty(size, dtype=np.float32)
        pos = 0
        for i, ((fd, eid), tr) in enumerate(tracks[part].items()):
            features = (tr - mean) / std
            train = part == "train"
            ends = plans[i][-1] if train else [len(tr)]
            for end in ends:
                sample = features[max(end - WINDOW, 0) : end]
                if len(sample) < WINDOW:
                    sample = np.pad(sample, ((WINDOW - len(sample), 0), (0, 0)), mode="edge")
                raw = len(tr) - end if train else official[fd, eid]
                x[pos], y[pos] = sample, min(raw, CAP)
                rows.append(
                    (
                        part,
                        pos,
                        fd,
                        eid,
                        max(1, end - WINDOW + 1),
                        end,
                        raw,
                        min(raw, CAP),
                        int(offsets[i]) if train else "",
                    )
                )
                pos += 1
        require(pos == size, f"Incorrect {part} window count")
        x.flush()
        del x
        np.save(out / f"y_{part}.npy", y)
        labels[part] = y
    for name in ("x_test.npy", "y_test.npy"):
        require(digest(out / name) == meta["array_sha256"][name], f"{name} differs from official v2")
    save_csv(
        out / "windows.csv",
        ["split", "index", "subset", "engine_id", "start", "end", "raw_rul", "rul", "offset"],
        rows,
    )
    return labels, repeats, counts


def write_targets(project, out, labels, values, aliases, encode):
    model = project / "models/t5-base/spiece.model"
    sp = spm.SentencePieceProcessor(model_file=str(model))
    # Use bare pieces, as in 012, not text tokenization with a leading space.
    pieces = [aliases.get(v, str(v)) for v in values]
    ids = [sp.piece_to_id(piece) for piece in pieces]
    require(len(set(ids)) == len(values) and sp.unk_id() not in ids, "Unknown or repeated numeric token")
    require([sp.decode([i]) for i in ids] == pieces, "Vocabulary lookup did not round-trip")
    if aliases:
        require(
            aliases == {112: "126"} and ids[112] == 21976 and sp.piece_to_id("112") == sp.unk_id(),
            "Unexpected vocabulary for the reserved 112 slot",
        )
    soft = len(values) == 26
    spec = dict(
        values=values,
        tokens=pieces,
        token_ids=ids,
        aliases=aliases,
        tokenizer_sha256=digest(model),
        num_candidates=len(values),
        supervision="adjacent_linear_soft_ce" if soft else "hard_ce",
        target_format="probability_vector" if soft else "candidate_index",
        decode="Select token_ids in order, softmax over these columns, then dot with values.",
    )
    save_json(out / "rul_vocab.json", spec)
    for part, y in labels.items():
        require(np.all((y >= 0) & (y <= CAP) & (y == np.rint(y))), "Expected integer RUL in [0,125]")
        target = encode(y)
        if soft:
            require(
                target.dtype == np.float32
                and target.shape == (len(y), len(values))
                and (target >= 0).all()
                and np.allclose(target.sum(1), 1),
                "Invalid soft target",
            )
            decoded = target @ np.asarray(values, dtype=np.float64)
        else:
            require(
                target.dtype == np.int64
                and target.shape == y.shape
                and ((target >= 0) & (target < len(values))).all(),
                "Invalid candidate index",
            )
            decoded = np.asarray(values)[target]
        require(np.allclose(y, decoded, atol=1e-5, rtol=0), "Target changed physical RUL")
        np.save(out / f"target_{part}.npy", target)
    return spec


def write_splits(out, keys, tracks, repeats, masks, refs, hashes, labels, meta):
    (out / "splits").mkdir()
    y = labels["train"]
    fd_index = np.array([key[0] for key in keys])
    info = {}
    for seed, mask in masks.items():
        train = [key for key, keep in zip(keys, mask) if keep]
        fit = np.concatenate([tracks["train"][key] for key in train])
        mean, std = fit.mean(0), fit.std(0)
        std[std < 1e-8] = 1
        # On-disk data uses the v2 global storage transform. Undo that transform
        # and apply training-engine moments for this seed to all three splits.
        storage_mean = np.asarray(meta["scaler"]["mean"], dtype=np.float32)
        storage_std = np.asarray(meta["scaler"]["std"], dtype=np.float32)
        norm = dict(
            fit="raw cycles of training engines only",
            mean=mean.tolist(),
            std=std.tolist(),
            scale=(storage_std / std).tolist(),
            shift=((storage_mean - mean) / std).tolist(),
        )
        if seed in refs:
            require(norm == refs[seed]["normalization"], f"Seed {seed}: scaler differs from 012")
        size_by_fd = {fd: {} for fd in FDS}
        record = dict(
            seed=seed,
            strategy="engine_holdout",
            stratification="subset",
            engine_key=["subset", "engine_id"],
            subsets=FDS,
            source_sha256=hashes,
            source_size=len(y),
            test_size=len(labels["test"]),
            normalization=norm,
            stride=STRIDE,
            rul125_max_keep_before_stride=KEEP,
            offset_seed=OFFSET_SEED,
            raw_sha256={f"train_{fd}.txt": meta["raw_sha256"][f"train_{fd}.txt"] for fd in FDS},
        )
        for split, which in [("train", mask), ("validation", ~mask)]:
            rows = np.flatnonzero(np.repeat(which, repeats))
            record[split + "_indices"] = rows.tolist()
            record[split + "_engine_ids"] = [key for key, keep in zip(keys, which) if keep]
            record[split + "_size"] = len(rows)
            record[split + "_rul_counts"] = np.bincount(y[rows].astype(int), minlength=126).tolist()
            for fd in FDS:
                sub = which & (fd_index == fd)
                size_by_fd[fd][split] = int(sub.sum())
                coverage = np.unique(y[np.repeat(sub, repeats)])
                require(np.array_equal(coverage, np.arange(126)), f"{seed} {fd} {split}: incomplete RUL")
        record["subset_engine_counts"] = size_by_fd
        save_json(out / "splits" / f"seed{seed}.json", record)
        info[seed] = {k: record[k] for k in ("train_size", "validation_size", "test_size")}
    return info


def build(project, out, name, values, aliases, encode):
    tracks, official, meta = load_source(project)
    keys = list(tracks["train"])
    masks, references = engine_splits(project, keys, meta)
    offsets = balance_offsets(keys, masks)
    labels, repeats, by_subset = build_windows(out, tracks, official, offsets, meta)
    spec = write_targets(project, out, labels, values, aliases, encode)
    hashes = {k: digest(out / k) for k in ARRAYS}
    split_info = write_splits(out, keys, tracks, repeats, masks, references, hashes, labels, meta)
    plateau = int((labels["train"] == CAP).sum())
    require(len(labels["train"]) == 20631 and plateau == 3004, "Unexpected offset plan")
    extra = {}
    for path in sorted(out.glob("*.npy")):
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        extra[path.stem + "_shape"] = list(a.shape)
        extra[path.stem + "_dtype"] = str(a.dtype)
        if path.stem.startswith("y_"):
            extra[path.stem + "_range"] = [int(a.min()), int(a.max())]
    summary = dict(
        dataset="C-MAPSS V3",
        task=name,
        scheme=spec["supervision"],
        subsets=FDS,
        train_engines=len(keys),
        test_engines=len(official),
        per_subset=by_subset,
        window_size=WINDOW,
        target_dim=DIM,
        raw_feature_dim=24,
        stride=STRIDE,
        rul_cap=CAP,
        rul125_max_keep_before_stride=KEEP,
        offset_seed=OFFSET_SEED,
        sampling_rule="Per subset, permute with RNG 42, balance using only split memberships. "
        "Use L-offset down to max(30,L-149) by 5, then chronological order.",
        train_rul125_windows=plateau,
        train_rul125_ratio=plateau / len(labels["train"]),
        train_rul_counts=np.bincount(labels["train"].astype(int), minlength=126).tolist(),
        test_window=meta["test_window"],
        raw_sha256=meta["raw_sha256"],
        scaler=dict(
            meta["scaler"], fit="Storage only. Apply seed-specific scale and shift in splits/ to every split."
        ),
        splits=split_info,
        array_sha256=hashes,
        supervision_sha256={
            f: digest(out / f) for f in ("target_train.npy", "target_test.npy", "rul_vocab.json")
        },
        windows_sha256=digest(out / "windows.csv"),
        offsets_sha256=digest(out / "engine_offsets.csv"),
        num_candidates=len(values),
        target_format=spec["target_format"],
        **extra,
    )
    save_json(out / "summary.json", summary)
    return summary


def run(name, values, aliases, encode, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    project = project_root(args.project_root)
    dest = (args.output_dir or project / "data/data_processed_v3" / name).absolute()
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise ValueError(f"Expected a regular dataset directory at {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="." + name + "-") as work:
        out = Path(work) / name
        out.mkdir()
        summary = build(project, out, name, values, aliases, encode)
        action = publish(out, dest)
    print(
        f'{name} ({action}): {summary["x_train_shape"]}, {summary["x_test_shape"]}, '
        f'{summary["num_candidates"]} candidates. RUL 125: {summary["train_rul125_windows"]}'
    )
