"""Rebuild the two PSM-old streams on the original grid with disjoint holdouts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common import BUNDLE, ROOT, sha256, verify_arrays, write_json


WINDOW, STRIDE = 100, 20
DAY = 1440
SEED = 42
SPLITS = ('train', 'validation', 'test')
FILES = ('train.csv', 'test.csv', 'test_label.csv')
# Round each 80% boundary up to an original stride-20 start. Keep the PSM-v2
# test interval [70272, 87841) completely out of training and validation.
TEST_START = {'train.csv': 106000, 'test.csv': 70280}


def read_streams(raw_dir):
    nominal = np.genfromtxt(raw_dir / 'train.csv', delimiter=',', skip_header=1)
    labeled, truth = (np.loadtxt(raw_dir / name, delimiter=',', skiprows=1) for name in FILES[1:])
    if nominal.shape != (132481, 26) or labeled.shape != (87841, 26) or truth.shape != (87841, 2):
        raise ValueError('Expected original PSM dimensions')
    if (not np.array_equal(nominal[-1], labeled[0])
            or not np.array_equal(labeled[:, 0], truth[:, 0])
            or not np.array_equal(np.r_[nominal[:-1, 0], labeled[:, 0]], np.arange(220321))):
        raise ValueError('Unexpected PSM timestamps or duplicate boundary row')
    if not np.isin(truth[:, 1], [0, 1]).all() or not np.isfinite(labeled).all() or np.isinf(nominal).any():
        raise ValueError('Invalid PSM features or labels')
    # PSM-old considers the unlabeled stream normal. Its last row is also
    # test.csv row 0. Keep exactly one copy, on the labeled side.
    x = np.concatenate([nominal[:-1, 1:], labeled[:, 1:]])
    x[np.isnan(x)] = 0
    y = np.r_[np.zeros(len(nominal) - 1), truth[:, 1]].astype(np.float32)
    return x, y, len(nominal) - 1


def event_ranges(y):
    return np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)


def validation_blocks(prefix, rng):
    """Group neighboring days when a cut would be near or inside an anomaly."""
    cuts = [0] + [i for i in range(DAY, len(prefix) - WINDOW, DAY)
                  if not prefix[i - WINDOW:i + WINDOW].any()] + [len(prefix)]
    # Balance the fraction of minutes, positive endpoints and complete events
    # in the validation fold. Only prefix labels are used, never model scores.
    counts = np.array([(b - a, prefix[a + WINDOW - 1:b:STRIDE].sum(), len(event_ranges(prefix[a:b])))
                       for a, b in zip(cuts, cuts[1:])])
    candidates = rng.random((4096, len(counts))) < 0.2
    shares = (candidates @ counts) / counts.sum(0).clip(min=1)
    loss = ((shares[:, counts.sum(0) > 0] - 0.2) ** 2).sum(1)
    selected = candidates[loss.argmin()]
    # Coalesce adjacent days with the same owner to retain the original grid.
    edges = [0] + [i for i in range(1, len(selected)) if selected[i] != selected[i - 1]]
    return [(cuts[i], cuts[j], int(selected[i])) for i, j in zip(edges, edges[1:] + [len(selected)])]


def partition(y, boundary):
    rng = np.random.default_rng(SEED)
    spans = {s: [] for s in SPLITS}
    for name, offset, length in [('train.csv', 0, boundary), ('test.csv', boundary, len(y) - boundary)]:
        cut = TEST_START[name]
        labels = y[offset:offset + length]
        if labels[cut - WINDOW:cut + WINDOW].any():
            raise ValueError('Test boundary too close to an anomaly')
        blocks = validation_blocks(labels[:cut], rng) + [(cut, length, 2)]
        for start, end, owner in blocks:
            # Reserve a full unused window before each change of split,
            # including the join of the two official source files.
            stop = end - WINDOW if offset + end < len(y) else end
            if stop - start < WINDOW:
                raise ValueError('Block too short after reserving guard interval')
            spans[SPLITS[owner]].append([offset + start, offset + stop])
    return spans


def audit_spans(spans, y):
    """Check all input timestamps, including anomalies inside negative windows."""
    owner = np.full(len(y), -1, dtype=np.int8)
    for i, split in enumerate(SPLITS):
        for a, b in spans[split]:
            if not (0 <= a <= b - WINDOW and b <= len(y) and a % STRIDE == 0):
                raise ValueError('Invalid PSM span')
            if (owner[max(0, a - WINDOW):b + WINDOW] >= 0).any():
                raise ValueError('Overlapping PSM spans or missing guard interval')
            owner[a:b] = i
    events = event_ranges(y)
    for a, b in events:
        if owner[a] < 0 or (owner[a:b] != owner[a]).any():
            raise ValueError('Split or discarded anomaly event')
    return {'shared_timestamps': 0, 'shared_events': 0, 'scaler_fit': 'train_windows_only',
            'raw_events': len(events), 'guard_minutes': WINDOW}


def prepare(raw_dir=ROOT / 'data/raw/psm_raw', output_dir=BUNDLE / 'psm-grouped'):
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite {output_dir}')
    x, y, boundary = read_streams(raw_dir)
    spans = partition(y, boundary)
    audit = audit_spans(spans, y)
    view = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0).swapaxes(1, 2)
    windows, labels, stats = {}, {}, {}
    for split in SPLITS:
        starts = np.concatenate([np.arange(a, b - WINDOW + 1, STRIDE) for a, b in spans[split]])
        labels[split] = y[starts + WINDOW - 1]
        if set(np.unique(labels[split])) != {0, 1}:
            raise ValueError(f'Missing class in {split}')
        values = view[starts]
        if split == 'train':
            mean, std = values.mean((0, 1)), values.std((0, 1))
            std[std < 1e-8] = 1
        windows[split] = np.zeros((len(starts), WINDOW, 28), dtype=np.float32)
        windows[split][:, :, :25] = (values - mean) / std
        stats[split] = dict(windows=len(starts), positive=int(labels[split].sum()),
                            raw_events=sum(len(event_ranges(y[a:b])) for a, b in spans[split]),
                            nominal_windows=int((starts < boundary).sum()), spans=spans[split])

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        tmp = Path(tmp)
        for key, parts in [('x', windows), ('y', labels)]:
            np.save(tmp / f'{key}_train.npy', np.concatenate([parts['train'], parts['validation']]))
            np.save(tmp / f'{key}_test.npy', parts['test'])
        meta = {
            'dataset': 'PSM GROUPED', 'window_size': WINDOW, 'stride': STRIDE, 'window_label_rule': 'last timestep',
            'raw_sha256': {name: sha256(raw_dir / name) for name in FILES},
            'protocol': 'Each source tail held out. Prefixes grouped by day with complete events. Unlabeled = normal.',
            'split_seed': SEED, 'source_test_start_rows': TEST_START, 'labeled_start_minute': boundary,
            'indexing': 'Absolute minutes [start, stop). Train NPY contains train then validation in span order.',
            'scaler': {'fit': 'train_windows_only', 'mean': mean.tolist(), 'std': std.tolist(),
                       'missing': 'raw nominal NaN to zero', 'padding': '3 trailing zero channels'},
            'audit': audit, 'splits': stats,
            **{s + '_windows': len(labels[s]) for s in SPLITS},
            **verify_arrays(tmp, classes={0, 1}),
        }
        write_json(tmp / 'summary.json', meta)
        tmp.rename(output_dir)
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw/psm_raw')
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'psm-grouped')
    args = parser.parse_args()
    result = prepare(args.raw_dir, args.output_dir)
    print(json.dumps({s: {k: v for k, v in row.items() if k != 'spans'}
                      for s, row in result['splits'].items()}, indent=2))
