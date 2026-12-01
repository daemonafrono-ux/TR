"""Prepare FD001..FD004 using the historical FD001 float32 conventions.

The saved global scaler is fitted to all training raw cycles. trcore.data refits
the scaler to training engines after creating each seed's validation holdout.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from common import BUNDLE, ROOT, sha256, verify_arrays, write_json

SUBSETS = ('FD001', 'FD002', 'FD003', 'FD004')
WINDOW_SIZE, TARGET_DIM, RUL_CAP = 30, 28, 125.0
EXPECTED_ENGINES = {'FD001': (100, 100), 'FD002': (260, 259),
                    'FD003': (100, 100), 'FD004': (249, 248)}


def padded_features(raw):
    if raw.ndim != 2 or raw.shape[1] != 26 or not np.isfinite(raw).all():
        raise ValueError('Expected 26 finite columns in each C-MAPSS raw file')
    return np.pad(raw[:, 2:], ((0, 0), (0, TARGET_DIM - 24)))


def trajectories(raw):
    for engine_id in np.unique(raw[:, 0]).astype(int):
        rows = raw[raw[:, 0] == engine_id]
        if not np.array_equal(rows[:, 1], np.arange(1, len(rows) + 1)):
            raise ValueError(f'Invalid chronological cycles for engine {engine_id}')
        yield engine_id, rows


def prepare(raw_dir=ROOT / 'data/raw/cmapss_raw', output_dir=BUNDLE / 'cmapss-full'):
    raw_dir, output_dir = Path(raw_dir).absolute(), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_raw = {s: np.loadtxt(raw_dir / f'train_{s}.txt', dtype=np.float32) for s in SUBSETS}
    test_raw = {s: np.loadtxt(raw_dir / f'test_{s}.txt', dtype=np.float32) for s in SUBSETS}
    # Axis/order/dtype match prepare_cmapss_fd001.py exactly, now over all subsets.
    all_features = np.concatenate([padded_features(train_raw[s]) for s in SUBSETS])
    mean = all_features.mean(axis=0, keepdims=True)
    std = all_features.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    counts = {}
    for subset in SUBSETS:
        train_engines = len(np.unique(train_raw[subset][:, 0]))
        test_engines = len(np.unique(test_raw[subset][:, 0]))
        if (train_engines, test_engines) != EXPECTED_ENGINES[subset]:
            raise ValueError(f'Unexpected engine counts for {subset}')
        windows = sum(max(0, len(rows) - WINDOW_SIZE + 1) for _, rows in trajectories(train_raw[subset]))
        counts[subset] = {'train_engines': train_engines, 'test_engines': test_engines,
                          'train_raw_cycles': len(train_raw[subset]), 'test_raw_cycles': len(test_raw[subset]),
                          'train_windows': windows, 'test_windows': test_engines}
    n_train = sum(c['train_windows'] for c in counts.values())
    n_test = sum(c['test_windows'] for c in counts.values())
    if (n_train, n_test) != (139798, 707):
        raise ValueError(f'Unexpected total windows: {(n_train, n_test)}')
    x_train = np.lib.format.open_memmap(output_dir / 'x_train.npy', mode='w+', dtype=np.float32,
                                      shape=(n_train, WINDOW_SIZE, TARGET_DIM))
    x_test = np.lib.format.open_memmap(output_dir / 'x_test.npy', mode='w+', dtype=np.float32,
                                     shape=(n_test, WINDOW_SIZE, TARGET_DIM))
    y_train, y_test = np.empty(n_train, dtype=np.float32), np.empty(n_test, dtype=np.float32)
    train_offset, test_offset = 0, 0
    for subset in SUBSETS:
        for _, rows in trajectories(train_raw[subset]):
            features = (padded_features(rows) - mean) / std
            for end in range(WINDOW_SIZE, len(rows) + 1):
                x_train[train_offset] = features[end - WINDOW_SIZE:end]
                y_train[train_offset] = min(float(rows[-1, 1] - rows[end - 1, 1]), RUL_CAP)
                train_offset += 1
        rul = np.minimum(np.loadtxt(raw_dir / f'RUL_{subset}.txt', dtype=np.float32).reshape(-1), RUL_CAP)
        engines = list(trajectories(test_raw[subset]))
        if len(rul) != len(engines):
            raise ValueError(f'Test engine/RUL alignment failure in {subset}')
        for index, (_, rows) in enumerate(engines):
            features = (padded_features(rows) - mean) / std
            window = features[-WINDOW_SIZE:]
            if len(window) < WINDOW_SIZE:
                window = np.concatenate([np.repeat(features[:1], WINDOW_SIZE - len(window), axis=0), window])
            x_test[test_offset] = window
            y_test[test_offset] = rul[index]
            test_offset += 1
    x_train.flush()
    x_test.flush()
    np.save(output_dir / 'y_train.npy', y_train)
    np.save(output_dir / 'y_test.npy', y_test)
    summary = {'dataset': 'C-MAPSS FULL (FD001-FD004)', 'subsets': list(SUBSETS),
               'raw_dir': str(raw_dir), 'window_size': WINDOW_SIZE, 'rul_cap': RUL_CAP,
               'target_dim': TARGET_DIM, 'raw_feature_dim': 24,
               'train_engines': 709, 'test_engines': 707, 'per_subset': counts,
               'ordering': 'subset FD001,FD002,FD003,FD004; ascending engine ID; chronological window end',
               'stride': 1, 'test_window': 'last 30 cycles, repeat first cycle on left if shorter',
               'scaler': {'fit': 'all training raw cycles', 'mean': mean.squeeze(0).tolist(),
                          'std': std.squeeze(0).tolist(), 'minimum_std': 1e-8},
               'raw_sha256': {f'{kind}_{s}.txt': sha256(raw_dir / f'{kind}_{s}.txt')
                              for s in SUBSETS for kind in ('train', 'test', 'RUL')},
               **verify_arrays(output_dir)}
    if y_train.min() < 0 or y_train.max() > RUL_CAP or y_test.min() < 0 or y_test.max() > RUL_CAP:
        raise ValueError('Out-of-range RUL labels')
    write_json(output_dir / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw/cmapss_raw')
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'cmapss-full')
    args = parser.parse_args()
    summary = prepare(args.raw_dir, args.output_dir)
    print(json.dumps({k: summary[k] for k in ('dataset', 'x_train_shape', 'x_test_shape', 'per_subset')}, indent=2))
