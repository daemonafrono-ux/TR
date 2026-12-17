"""Create the TR balanced TEP binary benchmark from the original Rieth 2017 R data frames.

Raw sample IDs in windows.csv are inclusive and 1-based. NPY indices are 0-based.
The official Training and Testing simulation IDs refer to independent seed pools.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import struct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common import BUNDLE, sha256, verify_arrays, write_json
from download_tep import DOI, FILES, RAW, check_file

SEED = 42
WINDOW, WIDTH = 30, 28
SPLITS = ('train', 'validation', 'test')
FEATURES = [f'xmeas_{i}' for i in range(1, 42)] + [f'xmv_{i}' for i in range(1, 12)]
KEYS = ['faultNumber', 'simulationRun', 'sample']
LENGTH = {'Training': 500, 'Testing': 960}
PREFIX = {'Training': 20, 'Testing': 160}


def window_plan():
    """Pair every positive with a normal at the same run ID and time, before looking at values."""
    rng = np.random.default_rng(SEED)
    dev = rng.permutation(np.arange(1, 501))
    groups = {'train': dev[:400], 'validation': dev[400:],
              'test': rng.permutation(np.arange(1, 501))}
    plans = {}
    for split, ids in groups.items():
        rows = []
        for group in ids.reshape(-1, 20):
            # Each 20-run group exercises each fault once per sampled time slot.
            # Rows within an ID use distinct fault types, never multiple positive windows of one run.
            perm = rng.permutation(np.arange(1, 21))
            offsets = rng.permutation(20)
            for i, run in enumerate(group):
                if split == 'test':
                    # One full window from each half of the 800 post-injection samples.
                    starts = [rng.integers(161, 561-WINDOW+1), rng.integers(561, 961-WINDOW+1)]
                else:
                    starts = range(21, 501, WINDOW)
                for j, start in enumerate(starts):
                    fault = perm[(i + offsets[j]) % 20]
                    rows.extend([(0, run, start), (fault, run, start)])
        plans[split] = rng.permutation(np.asarray(rows, dtype=np.int64))
    return plans


def audit_plan(plans):
    stats = {}
    for split in SPLITS:
        rows = plans[split]
        source = 'Testing' if split == 'test' else 'Training'
        fault, run, start = rows.T
        counts = Counter(map(int, fault))
        if (set(counts) != set(range(21)) or 2 * counts[0] != len(rows)
                or any(counts[i] * 40 != len(rows) for i in range(1, 21))
                or not np.all((run >= 1) & (run <= 500))
                or start.min() <= PREFIX[source] or start.max() + WINDOW - 1 > LENGTH[source]):
            raise ValueError(f'Invalid labels, groups or post-injection range for {split}')
        normal = sorted(map(tuple, rows[fault == 0, 1:]))
        pos = sorted(map(tuple, rows[fault > 0, 1:]))
        if (normal != pos or any(r1 == r2 and b - a < WINDOW
                                 for (r1, a), (r2, b) in zip(normal, normal[1:]))):
            raise ValueError(f'Unmatched or overlapping time ranges in {split}')
        if len(set(map(tuple, rows[fault > 0, :2]))) != len(pos):
            raise ValueError(f'Repeated positive trajectory in {split}')
        stats[split] = dict(source=source, windows=len(rows), negative=len(normal), positive=len(pos),
                            simulation_runs=sorted(set(map(int, run))),
                            fault_counts={str(i): counts[i] for i in range(1, 21)})
    dev = [set(stats[s]['simulation_runs']) for s in SPLITS[:2]]
    if (len(dev[0]) != 400 or len(dev[1]) != 100 or dev[0] & dev[1]
            or len(stats['test']['simulation_runs']) != 500):
        raise ValueError('Unexpected simulation ID partition')
    return stats


def read_vector(stream, n):
    kind, size = struct.unpack('>II', stream.read(8))
    if kind not in (13, 14) or size != n:
        raise ValueError('Unexpected R vector type or length')
    dtype = np.dtype('>i4' if kind == 13 else '>f8')
    return np.frombuffer(stream.read(n * dtype.itemsize), dtype=dtype, count=n)


def extract(path, source, faulty, rows):
    """Stream this checksummed RDX2 release by numeric column to avoid materializing >4 GB."""
    step = LENGTH[source]
    expected = (('faulty_' if faulty else 'fault_free_') + source.lower()).encode()
    print(f'Reading {path.name}', flush=True)
    nblocks = 10000 if faulty else 500
    n = nblocks * step
    with gzip.open(path) as stream:
        # R 3.3.3 save() with a single named data frame, numeric columns and XDR byte order.
        header = stream.read(35)
        if (not header.startswith(b'RDX2\nX\n') or stream.read(int.from_bytes(header[-4:], 'big')) != expected
                or struct.unpack('>II', stream.read(8)) != (787, 55)):
            raise ValueError(f'Unexpected RData header for {path.name}')
        f, r, t = (read_vector(stream, n).reshape(nblocks, step) for _ in KEYS)
        if (not (f == f[:, :1]).all() or not (r == r[:, :1]).all()
                or not (t == np.arange(1, step + 1)).all()):
            raise ValueError(f'Invalid or unordered trajectories in {path.name}')
        blocks = {(int(ff), int(rr)): i for i, (ff, rr) in enumerate(zip(f[:, 0], r[:, 0]))}
        expected_keys = {(ff, rr) for ff in (range(1, 21) if faulty else [0]) for rr in range(1, 501)}
        if blocks.keys() != expected_keys:
            raise ValueError(f'Missing or duplicate simulations in {path.name}')
        offsets = np.array([blocks[(ff, rr)] * step + start - 1 for ff, rr, start in rows])
        idx = offsets[:, None] + np.arange(WINDOW)
        del f, r, t
        data = np.empty((*idx.shape, len(FEATURES)), dtype=np.float64)
        for j in range(len(FEATURES)):
            data[:, :, j] = read_vector(stream, n)[idx]
        names = b''.join(struct.pack('>II', 0x40009, len(col)) + col.encode() for col in KEYS + FEATURES)
        if names not in stream.read():
            raise ValueError(f'Unexpected column names in {path.name}')
    if not np.isfinite(data).all():
        raise ValueError(f'Nonfinite sensor data in {path.name}')
    return data


def collect(raw_dir, plans):
    values = {}
    for source, names in [('Training', SPLITS[:2]), ('Testing', SPLITS[2:])]:
        rows = np.concatenate([plans[s] for s in names])
        x = np.empty((len(rows), WINDOW, len(FEATURES)), dtype=np.float64)
        for faulty, kind in enumerate(('FaultFree', 'Faulty')):
            mask = (rows[:, 0] > 0) == faulty
            x[mask] = extract(raw_dir / f'TEP_{kind}_{source}.RData', source, faulty, rows[mask])
        start = 0
        for split in names:
            values[split] = x[start:start + len(plans[split])]
            start += len(plans[split])
    return values


def project(values):
    """Z-score all 52 channels and fit a linear PCA basis only on unique training observations."""
    train = values['train'].reshape(-1, len(FEATURES))
    mean, std = train.mean(0), train.std(0)
    if np.any(std < 1e-10):
        raise ValueError('Constant training signal')
    z = (train - mean) / std
    eig, vec = np.linalg.eigh(z.T @ z / len(z))
    basis = vec[:, ::-1][:, :WIDTH].copy()
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(WIDTH)])
    ratio = eig[::-1][:WIDTH] / eig.sum()
    transform = dict(mean=mean, std=std, components=basis.T, explained_variance_ratio=ratio,
                     columns=np.asarray(FEATURES))
    features = {s: np.ascontiguousarray(((x - mean) / std) @ basis, dtype=np.float32)
                for s, x in values.items()}
    return features, transform


def cross_duplicates(arrays):
    seen = set()
    overlap = 0
    for s in SPLITS:
        hashes = {hashlib.sha256(np.ascontiguousarray(x)).digest() for x in arrays[s]}
        overlap += len(seen & hashes)
        seen.update(hashes)
    return overlap


def prepare(raw_dir=RAW, output_dir=BUNDLE / 'tep'):
    raw_dir, output_dir = Path(raw_dir).absolute(), Path(output_dir).absolute()
    if output_dir.exists():
        raise FileExistsError(f'Refusing to replace a prepared dataset: {output_dir}')
    hashes = {name: check_file(raw_dir / name, name) for name in FILES}
    plans = window_plan()
    stats = audit_plan(plans)
    values = collect(raw_dir, plans)
    features, transform = project(values)
    if cross_duplicates(values) or cross_duplicates(features):
        raise ValueError('Duplicate TEP windows across splits')
    labels = {s: (rows[:, 0] > 0).astype(np.float32) for s, rows in plans.items()}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix='.tep-') as tmp:
        out = Path(tmp) / 'tep'
        out.mkdir()
        for prefix, data in [('x', features), ('y', labels)]:
            np.save(out / f'{prefix}_train.npy', np.concatenate([data['train'], data['validation']]))
            np.save(out / f'{prefix}_test.npy', data['test'])
        np.savez(out / 'transform.npz', **transform)
        with (out / 'windows.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['split', 'index', *KEYS[:2], 'start', 'end'])
            for s in SPLITS:
                offset = len(plans['train']) if s == 'validation' else 0
                for j, (fault, run, start) in enumerate(plans[s]):
                    writer.writerow([s, offset + j, fault, run, start, start + WINDOW - 1])
        result = dict(
            dataset='TEP Rieth 2017', source_doi=DOI, raw_dir=str(raw_dir), raw_sha256=hashes,
            sampling_minutes=3, preparation_seed=SEED, window_size=WINDOW, feature_count=WIDTH,
            feature_transform='Train-only z-score of 52 variables then 28 principal components, no whitening',
            explained_variance=float(transform['explained_variance_ratio'].sum()),
            label_rule='faultNumber > 0, post-injection windows only, matched time and simulation ID for controls',
            excluded_prefix_samples=PREFIX, test_policy='Balanced subset of official Testing, two pairs per run ID',
            index_rule='NPY index zero-based, raw first/last samples one-based and inclusive',
            splits=stats, train_windows=len(plans['train']), validation_windows=len(plans['validation']),
            test_windows=len(plans['test']), transform_sha256=sha256(out / 'transform.npz'),
            windows_sha256=sha256(out / 'windows.csv'),
            audit=dict(fit='training_windows_only', shared_training_validation_runs=0,
                       cross_split_duplicate_windows=0, overlapping_windows_within_trajectory=0),
            **verify_arrays(out, classes={0, 1}))
        write_json(out / 'summary.json', result)
        out.rename(output_dir)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=RAW)
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'tep')
    args = parser.parse_args()
    info = prepare(args.raw_dir, args.output_dir)
    print(json.dumps({s: info['splits'][s]['windows'] for s in SPLITS}))
    print(f"Training variance retained: {info['explained_variance']:.3%}")
