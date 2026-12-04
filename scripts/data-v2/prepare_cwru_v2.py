"""Prepare cwru-v2: 109 official 12k DE/FE + Normal files, cross-load 0/1/2 HP -> 3 HP.

Convention (2A + C1 + N2):
- Sources: normal_baseline (4 files, 48kHz -> 12kHz zero-phase 4x decimation) +
           12k_drive_end (60 files, 12kHz) + 12k_fan_end (45 files, 12kHz) = 109 files.
- Official HTML table snapshots for all 3 sections are cached beside this script and
  re-parsed on every run to verify (class_id, official_label, load_hp).
- Channel (C1): unified Drive-End sensor (*_DE_time) for all 109 recordings; explicitly
  fixes official 99.mat by preferring X099_DE_time over embedded X098_DE_time.
- Representation (2A): raw 12kHz waveform windows of 840 samples reshaped to (30, 28), float32.
- Split: cross-load whole-recording holdout — loads {0, 1, 2} HP -> train pool; load {3} HP -> test.
- Stride (N2):
  - All test files (load 3 HP, including Normal 100.mat): non-overlapping stride = 840.
  - All train fault files (loads 0/1/2 HP): non-overlapping stride = 840.
  - Train Normal files (97, 98, 99.mat, loads 0/1/2 HP): dense stride = 210 (4x oversampling)
    to mitigate severe class imbalance (4 normal vs 105 fault files).
- Validation leakage prevention: each file's exact window offsets and sample spans are recorded
  in summary.json so trcore.data holds out a contiguous 20% time block per Normal file (keeping
  only non-overlapping validation windows and excluding any overlapping train windows).
"""

import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import loadmat
from scipy.signal import decimate

from common import BUNDLE, ROOT, sha256, verify_arrays, write_json

SCRIPT_DIR = Path(__file__).resolve().parent
TABLES = {
    'normal_baseline': ('https://engineering.case.edu/bearingdatacenter/normal-baseline-data', 4, 0),
    '12k_drive_end': ('https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data', 60, 1),
    '12k_fan_end': ('https://engineering.case.edu/bearingdatacenter/12k-fan-end-bearing-fault-data', 45, 1),
}
CLASS_NAMES = {0: 'Normal', 1: 'Inner Race (IR)', 2: 'Ball (B)', 3: 'Outer Race (OR)'}
WINDOW_SAMPLES = 840
TIMESTEPS = 30
WIDTH = 28
FAULT_STRIDE = 840
TRAIN_NORMAL_STRIDE = 210
TRAIN_LOADS = (0, 1, 2)
TEST_LOADS = (3,)


class TableLinks(HTMLParser):
    """Extract MAT anchor text, column number, and row motor load from official HTML tables."""

    def __init__(self):
        super().__init__()
        self.depth, self.column, self.anchor = 0, -1, None
        self.row_cells, self.cur_text = [], ''
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'table':
            self.depth += 1
        if not self.depth:
            return
        if tag == 'tr':
            self.column = -1
            self.row_cells = []
        elif tag in ('td', 'th'):
            self.column += 1
            self.cur_text = ''
        elif tag == 'a':
            href = dict(attrs).get('href', '')
            if urlparse(href).path.endswith('.mat'):
                self.anchor = {'url': href, 'column': self.column, 'text': ''}

    def handle_data(self, data):
        if not self.depth:
            return
        self.cur_text += data
        if self.anchor is not None:
            self.anchor['text'] += data

    def handle_endtag(self, tag):
        if not self.depth:
            return
        if tag in ('td', 'th'):
            self.row_cells.append(self.cur_text.strip())
        elif tag == 'a' and self.anchor is not None:
            self.anchor['text'] = self.anchor['text'].strip()
            self.anchor['row_cells'] = list(self.row_cells)
            self.links.append(self.anchor)
            self.anchor = None
        elif tag == 'table':
            self.depth -= 1


def official_mapping(refresh=False):
    mapping, tables = {}, {}
    for directory, (url, expected_count, load_col) in TABLES.items():
        cache = SCRIPT_DIR / (url.rsplit('/', 1)[1] + '.html')
        if refresh or not cache.is_file():
            with urlopen(Request(url, headers={'User-Agent': 'TR dataset preparation'}), timeout=60) as response:
                payload = response.read()
            cache.write_bytes(payload)
        parser = TableLinks()
        parser.feed(cache.read_text(encoding='utf-8'))
        if len(parser.links) != expected_count:
            raise ValueError(f'Official table {url} has {len(parser.links)} MAT links, expected {expected_count}')
        for link in parser.links:
            label = link['text']
            if directory == 'normal_baseline':
                class_id = 0
                valid = label.startswith('Normal_') and link['column'] == 2
            elif label.startswith('IR'):
                class_id, valid = 1, link['column'] == 3
            elif label.startswith('B'):
                class_id, valid = 2, link['column'] == 4
            elif label.startswith('OR'):
                class_id, valid = 3, link['column'] in (5, 6, 7)
            else:
                raise ValueError(f'Unrecognized official class label: {label}')
            if not valid:
                raise ValueError(f'Official table class/column mismatch: {link}')
            suffix = label.rsplit('_', 1)[-1]
            if suffix not in {'0', '1', '2', '3'}:
                raise ValueError(f'Cannot parse motor load HP from official label: {label}')
            load_hp = int(suffix)
            if load_col < len(link['row_cells']):
                cell_hp = link['row_cells'][load_col].strip()
                if cell_hp and cell_hp != str(load_hp):
                    raise ValueError(f'Load HP mismatch for {label}: cell={cell_hp}, label={load_hp}')
            relative = directory + '/' + Path(urlparse(link['url']).path).name
            if relative in mapping:
                raise ValueError(f'Duplicate official mapping: {relative}')
            mapping[relative] = {
                'class_id': class_id,
                'class_name': CLASS_NAMES[class_id],
                'official_label': label,
                'load_hp': load_hp,
                'section': directory,
                'split': 'train' if load_hp in TRAIN_LOADS else 'test',
                'table_url': url,
                'download_url': link['url'],
                'table_column': link['column'],
            }
        tables[url] = {'snapshot': cache.name, 'sha256': sha256(cache)}
    if len(mapping) != 109:
        raise ValueError(f'Expected 109 mapped files, got {len(mapping)}')
    return mapping, tables


def extract_windows(signal, stride):
    if len(signal) < WINDOW_SAMPLES:
        raise ValueError(f'Signal too short: {len(signal)} < {WINDOW_SAMPLES}')
    starts = np.arange(0, len(signal) - WINDOW_SAMPLES + 1, stride, dtype=np.int64)
    blocks = np.empty((len(starts), TIMESTEPS, WIDTH), dtype=np.float32)
    for i, start in enumerate(starts):
        blocks[i] = signal[start:start + WINDOW_SAMPLES].reshape(TIMESTEPS, WIDTH)
    return blocks, starts


def prepare(raw_dir=ROOT / 'data/raw/cwru_raw', output_dir=BUNDLE / 'cwru-v2', refresh_tables=False):
    raw_dir, output_dir = Path(raw_dir).absolute(), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping, tables = official_mapping(refresh_tables)
    paths = [p for directory in TABLES for p in (raw_dir / directory).glob('*.mat')]
    actual = {p.relative_to(raw_dir).as_posix() for p in paths}
    if actual != set(mapping) or len(paths) != 109:
        raise ValueError(f'CWRU must contain exactly the mapped 109 MAT files; '
                         f'unmapped={sorted(actual - set(mapping))}, missing={sorted(set(mapping) - actual)}')
    section_order = {'normal_baseline': 0, '12k_drive_end': 1, '12k_fan_end': 2}
    paths.sort(key=lambda p: (section_order[p.parent.name], int(p.stem)))

    windows, targets, offsets = {'train': [], 'test': []}, {'train': [], 'test': []}, {'train': 0, 'test': 0}
    files = []
    for path in paths:
        relative = path.relative_to(raw_dir).as_posix()
        identity = mapping[relative]
        split = identity['split']
        mat = loadmat(path)
        channels = [key for key in mat if key.endswith('_DE_time')]
        matching_channel = f'X{int(path.stem):03d}_DE_time'
        if matching_channel in channels:
            channel = matching_channel
        elif len(channels) == 1:
            channel = channels[0]
        else:
            raise ValueError(f'Missing or ambiguous DE channel in {relative}; got {channels}')
        signal = np.asarray(mat[channel], dtype=np.float64).reshape(-1)
        raw_samples = len(signal)
        if not np.isfinite(signal).all():
            raise ValueError(f'Nonfinite DE signal in {relative}')
        factor = 4 if path.parent.name == 'normal_baseline' else 1
        if factor == 4:
            signal = decimate(signal, 4, zero_phase=True)
        stride = TRAIN_NORMAL_STRIDE if (split == 'train' and identity['class_id'] == 0) else FAULT_STRIDE
        blocks, starts = extract_windows(signal, stride)
        start_idx = offsets[split]
        end_idx = start_idx + len(blocks)
        windows[split].append(blocks)
        targets[split].extend([identity['class_id']] * len(blocks))
        offsets[split] = end_idx
        files.append({
            'file': relative,
            **identity,
            'de_channel': channel,
            'ignored_de_channels': [key for key in channels if key != channel],
            'raw_samples': raw_samples,
            'source_sampling_rate_hz': 48000 if factor == 4 else 12000,
            'sampling_rate_hz': 12000,
            'aligned_samples': len(signal),
            'decimation_factor': factor,
            'stride': stride,
            'window_count': len(blocks),
            'output_range': [start_idx, end_idx],
            'first_window_start_sample': int(starts[0]),
            'last_window_end_sample': int(starts[-1] + WINDOW_SAMPLES),
            'unused_tail_samples': int(len(signal) - (starts[-1] + WINDOW_SAMPLES)),
            'sha256': sha256(path),
        })

    x_train, x_test = np.concatenate(windows['train']), np.concatenate(windows['test'])
    mean = x_train.mean(axis=(0, 1), dtype=np.float64)
    std = x_train.std(axis=(0, 1), dtype=np.float64)
    std[std < 1e-8] = 1.0
    for split, values in (('train', x_train), ('test', x_test)):
        np.save(output_dir / f'x_{split}.npy', ((values - mean) / std).astype(np.float32))
        np.save(output_dir / f'y_{split}.npy', np.asarray(targets[split], dtype=np.int64))

    split_file_counts = {
        split: {
            'total_files': sum(1 for f in files if f['split'] == split),
            'by_section': {sec: sum(1 for f in files if f['split'] == split and f['section'] == sec)
                           for sec in TABLES},
            'by_class': {str(c): sum(1 for f in files if f['split'] == split and f['class_id'] == c)
                         for c in range(4)},
        } for split in ('train', 'test')
    }
    summary = {
        'dataset': 'CWRU V2 (109 official files: Normal+12kDE+12kFE, cross-load 0/1/2->3 HP)',
        'scheme': '2A+C1+N2',
        'raw_dir': str(raw_dir),
        'source_file_count': 109,
        'file_counts': {'normal_baseline': 4, '12k_drive_end': 60, '12k_fan_end': 45},
        'split_file_counts': split_file_counts,
        'class_names': CLASS_NAMES,
        'channel_policy': 'C1: unified Drive-End (*_DE_time) across all 109 files; 99.mat explicitly selects X099_DE_time',
        'representation': '2A: raw 12kHz 840-sample waveform windows reshaped to (30, 28), float32',
        'sampling_rate_hz': 12000,
        'normal_resampling': 'scipy.signal.decimate(sig, 4, zero_phase=True)',
        'split_policy': 'cross-load whole-recording holdout: loads {0,1,2} HP -> train; load {3} HP -> test (zero shared recordings)',
        'window_samples': WINDOW_SAMPLES,
        'window_size': TIMESTEPS,
        'target_dim': WIDTH,
        'stride_policy': {
            'train_normal': TRAIN_NORMAL_STRIDE,
            'train_fault': FAULT_STRIDE,
            'test_all': FAULT_STRIDE,
            'note': 'N2: 4x overlapping stride on train Normal only; test and fault train windows are strictly non-overlapping',
        },
        'official_tables': tables,
        'scaler': {
            'fit': 'training windows only (x_train, loads 0/1/2 HP)',
            'axes': [0, 1],
            'mean': mean.tolist(),
            'std': std.tolist(),
            'minimum_std': 1e-8,
            'accumulation_dtype': 'float64',
        },
        'class_counts': {
            split: {str(k): int(v) for k, v in sorted(Counter(targets[split]).items())}
            for split in ('train', 'test')
        },
        'files': files,
        'raw_sha256': {row['file']: row['sha256'] for row in files},
        'source_manifest_sha256': sha256(raw_dir / 'manifest.json') if (raw_dir / 'manifest.json').is_file() else None,
        **verify_arrays(output_dir, classes={0, 1, 2, 3}),
    }
    write_json(output_dir / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw/cwru_raw')
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'cwru-v2')
    parser.add_argument('--refresh-tables', action='store_true')
    args = parser.parse_args()
    summary = prepare(args.raw_dir, args.output_dir, args.refresh_tables)
    print(json.dumps({k: summary[k] for k in ('dataset', 'x_train_shape', 'x_test_shape', 'class_counts', 'split_file_counts')}, indent=2))
