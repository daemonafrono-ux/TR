"""Build supervised PSM-v2 from the labeled stream, splitting time before windowing."""

import argparse
import json
from pathlib import Path

import numpy as np

from common import BUNDLE, ROOT, sha256, verify_arrays, write_json

SPLIT_OFFSETS = (0, 52704, 70272, 87841)
SPLITS = ('train', 'validation', 'test')
WINDOW_SIZE = 100
STRIDE = 10
TARGET_DIM = 28


def prepare(raw_dir=ROOT / 'data/raw/psm_raw', output_dir=BUNDLE / 'psm-v2'):
    raw_dir, output_dir = Path(raw_dir).absolute(), Path(output_dir).absolute()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output_dir}')
    raw = np.loadtxt(raw_dir / 'test.csv', delimiter=',', skiprows=1)
    annotated = np.loadtxt(raw_dir / 'test_label.csv', delimiter=',', skiprows=1)
    n = SPLIT_OFFSETS[-1]
    if raw.shape != (n, 26) or annotated.shape != (n, 2):
        raise ValueError('Expected 87,841 timestamps, 25 channels and one label')
    if not np.isfinite(raw).all() or not np.isin(annotated[:, 1], [0, 1]).all():
        raise ValueError('Expected finite PSM measurements and binary labels')
    if not np.array_equal(raw[:, 0], annotated[:, 0]) or not np.all(np.diff(raw[:, 0]) == 1):
        raise ValueError('PSM timestamps must be aligned and consecutive minutes')

    x = raw[:, 1:]
    y = annotated[:, 1].astype(np.float32)
    train = x[:SPLIT_OFFSETS[1]]
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std < 1e-8] = 1.0
    features = np.zeros((n, TARGET_DIM), dtype=np.float32)
    features[:, :x.shape[1]] = (x - mean) / std

    windows, labels, stats = {}, {}, {}
    for split, start, end in zip(SPLITS, SPLIT_OFFSETS, SPLIT_OFFSETS[1:]):
        view = np.lib.stride_tricks.sliding_window_view(features[start:end], WINDOW_SIZE, axis=0)
        windows[split] = view[::STRIDE].swapaxes(1, 2)
        labels[split] = y[start + WINDOW_SIZE - 1:end:STRIDE]
        count = len(labels[split])
        positive = int(labels[split].sum())
        stats[split] = dict(raw_range=[start, end], raw_positive=int(y[start:end].sum()),
                            first_endpoint=start + WINDOW_SIZE - 1,
                            last_endpoint=start + WINDOW_SIZE - 1 + (count - 1) * STRIDE,
                            windows=count, positive=positive, negative=count - positive)

    # The loader uses a fixed index boundary in the train files for validation.
    output_dir.mkdir(parents=True, exist_ok=True)
    for prefix, parts in [('x', windows), ('y', labels)]:
        np.save(output_dir / f'{prefix}_train.npy', np.concatenate([parts['train'], parts['validation']]))
        np.save(output_dir / f'{prefix}_test.npy', parts['test'])
    summary = {
        'dataset': 'PSM V2',
        'raw_dir': str(raw_dir),
        'raw_sha256': {name: sha256(raw_dir / name) for name in ('test.csv', 'test_label.csv')},
        'protocol': 'Supervised chronological 60/20/20 split of the labeled PSM stream before windowing',
        'split_offsets': list(SPLIT_OFFSETS),
        'indexing': 'Zero-based raw row indices, exclusive range ends. Train files store train then validation.',
        'window_size': WINDOW_SIZE, 'stride': STRIDE, 'window_label_rule': 'last timestep',
        'raw_feature_dim': x.shape[1], 'target_dim': TARGET_DIM,
        'scaler': {'fit': 'train raw rows only', 'mean': mean.tolist(), 'std': std.tolist(),
                   'minimum_std': 1e-8, 'padding': 'three trailing zero channels after normalization'},
        'splits': stats,
        **{f'{name}_windows': len(labels[name]) for name in SPLITS},
        **verify_arrays(output_dir, classes={0, 1}),
    }
    write_json(output_dir / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw/psm_raw')
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'psm-v2')
    args = parser.parse_args()
    result = prepare(args.raw_dir, args.output_dir)
    print(json.dumps(result['splits'], indent=2))
