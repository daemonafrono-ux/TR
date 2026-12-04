"""Prepare cmapss-v2: FD001..FD004 mixed, RUL==125 capped to last K=25 per engine, 5x stride from end.

Convention (Scheme 1A):
- All four subsets (FD001..FD004): 709 training engines / 707 test engines.
- Each training window covers 30 consecutive raw cycles (matching the test time scale).
- Per training engine of length L:
  1. Keep at most K=25 plateau windows (RUL==125) closest to degradation onset:
     min_end = max(WINDOW_SIZE, L - int(RUL_CAP) - (RUL125_MAX_KEEP - 1)) = max(30, L - 149).
  2. Downsample 5x at the window level descending from engine failure end (end=L, RUL=0),
     then sort chronologically: ends = list(range(L, min_end - 1, -STRIDE))[::-1].
- Test set (707 engines) is unchanged: last 30 cycles per engine, left-padded with first cycle if shorter.
- Saved global scaler is fit to all 709 training engines' raw cycles; trcore.data refits the scaler
  on training-only engines after creating each seed's stratified engine holdout validation split.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from common import BUNDLE, ROOT, sha256, verify_arrays, write_json

SUBSETS = ('FD001', 'FD002', 'FD003', 'FD004')
WINDOW_SIZE = 30
TARGET_DIM = 28
RUL_CAP = 125.0
RUL125_MAX_KEEP = 25
STRIDE = 5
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
        yield int(engine_id), rows


def selected_window_ends(length, window_size=WINDOW_SIZE, rul_cap=RUL_CAP,
                         rul125_max_keep=RUL125_MAX_KEEP, stride=STRIDE):
    if length < window_size:
        raise ValueError(f'Engine trajectory shorter than window_size: {length} < {window_size}')
    min_end = max(window_size, length - int(rul_cap) - (rul125_max_keep - 1))
    ends = list(range(length, min_end - 1, -stride))[::-1]
    if not ends or ends[-1] != length:
        raise ValueError('Window end selection must retain engine failure end')
    return ends


def prepare(raw_dir=ROOT / 'data/raw/cmapss_raw', output_dir=BUNDLE / 'cmapss-v2'):
    raw_dir, output_dir = Path(raw_dir).absolute(), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_raw = {s: np.loadtxt(raw_dir / f'train_{s}.txt', dtype=np.float32) for s in SUBSETS}
    test_raw = {s: np.loadtxt(raw_dir / f'test_{s}.txt', dtype=np.float32) for s in SUBSETS}

    all_features = np.concatenate([padded_features(train_raw[s]) for s in SUBSETS])
    mean = all_features.mean(axis=0, keepdims=True)
    std = all_features.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0

    counts = {}
    engine_plans = []
    for subset in SUBSETS:
        train_engines = len(np.unique(train_raw[subset][:, 0]))
        test_engines = len(np.unique(test_raw[subset][:, 0]))
        if (train_engines, test_engines) != EXPECTED_ENGINES[subset]:
            raise ValueError(f'Unexpected engine counts for {subset}')
        sub_windows, sub_rul125, sub_full_windows = 0, 0, 0
        for engine_id, rows in trajectories(train_raw[subset]):
            length = len(rows)
            ends = selected_window_ends(length)
            n_rul125 = sum(1 for end in ends if (length - end) >= int(RUL_CAP))
            engine_plans.append((subset, engine_id, length, ends))
            sub_windows += len(ends)
            sub_rul125 += n_rul125
            sub_full_windows += length - WINDOW_SIZE + 1
        counts[subset] = {
            'train_engines': train_engines,
            'test_engines': test_engines,
            'train_raw_cycles': len(train_raw[subset]),
            'test_raw_cycles': len(test_raw[subset]),
            'train_full_windows_before_reduction': sub_full_windows,
            'train_windows': sub_windows,
            'train_rul125_windows': sub_rul125,
            'train_rul_lt125_windows': sub_windows - sub_rul125,
            'test_windows': test_engines,
        }

    n_train = sum(c['train_windows'] for c in counts.values())
    n_test = sum(c['test_windows'] for c in counts.values())
    x_train = np.lib.format.open_memmap(output_dir / 'x_train.npy', mode='w+', dtype=np.float32,
                                        shape=(n_train, WINDOW_SIZE, TARGET_DIM))
    x_test = np.lib.format.open_memmap(output_dir / 'x_test.npy', mode='w+', dtype=np.float32,
                                       shape=(n_test, WINDOW_SIZE, TARGET_DIM))
    y_train, y_test = np.empty(n_train, dtype=np.float32), np.empty(n_test, dtype=np.float32)

    train_offset, test_offset = 0, 0
    for subset in SUBSETS:
        for _, rows in trajectories(train_raw[subset]):
            features = (padded_features(rows) - mean) / std
            for end in selected_window_ends(len(rows)):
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

    if train_offset != n_train or test_offset != n_test:
        raise ValueError('Window count mismatch during writing')
    x_train.flush()
    x_test.flush()
    np.save(output_dir / 'y_train.npy', y_train)
    np.save(output_dir / 'y_test.npy', y_test)

    total_rul125 = int((y_train == RUL_CAP).sum())
    summary = {
        'dataset': 'C-MAPSS V2 (FD001-FD004, RUL125 cap=25, stride=5)',
        'scheme': '1A',
        'subsets': list(SUBSETS),
        'raw_dir': str(raw_dir),
        'window_size': WINDOW_SIZE,
        'rul_cap': RUL_CAP,
        'rul125_max_keep_before_stride': RUL125_MAX_KEEP,
        'stride': STRIDE,
        'sampling_anchor': 'descending_from_engine_end_then_chronological',
        'sampling_rule': 'min_end = max(30, L - 125 - (25 - 1)); ends = range(L, min_end - 1, -5)[::-1]',
        'target_dim': TARGET_DIM,
        'raw_feature_dim': 24,
        'train_engines': 709,
        'test_engines': 707,
        'train_rul125_windows': total_rul125,
        'train_rul125_ratio': total_rul125 / n_train,
        'per_subset': counts,
        'ordering': 'subset FD001,FD002,FD003,FD004; ascending engine ID; chronological selected window end',
        'test_window': 'unchanged: last 30 consecutive cycles, repeat first cycle on left if shorter',
        'scaler': {
            'fit': 'all 709 training engines raw cycles; trcore.data refits on training-only engines per split',
            'mean': mean.squeeze(0).tolist(),
            'std': std.squeeze(0).tolist(),
            'minimum_std': 1e-8,
        },
        'raw_sha256': {f'{kind}_{s}.txt': sha256(raw_dir / f'{kind}_{s}.txt')
                       for s in SUBSETS for kind in ('train', 'test', 'RUL')},
        **verify_arrays(output_dir),
    }
    if y_train.min() < 0 or y_train.max() > RUL_CAP or y_test.min() < 0 or y_test.max() > RUL_CAP:
        raise ValueError('Out-of-range RUL labels')
    write_json(output_dir / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw/cmapss_raw')
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'cmapss-v2')
    args = parser.parse_args()
    summary = prepare(args.raw_dir, args.output_dir)
    print(json.dumps({k: summary[k] for k in ('dataset', 'x_train_shape', 'x_test_shape', 'train_rul125_windows', 'train_rul125_ratio')}, indent=2))
