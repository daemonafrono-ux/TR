"""Official CWRU 12 kHz DE waveforms, chronological split and four classes.

The complete 64-file mapping below was verified by parsing the official CWRU
HTML tables. Cached source HTML is kept beside this script and re-parsed on
every run. --refresh-tables fetches fresh copies and rechecks the same mapping.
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
    'normal_baseline': 'https://engineering.case.edu/bearingdatacenter/normal-baseline-data',
    '12k_drive_end': 'https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data',
}
CLASS_NAMES = {0: 'Normal', 1: 'Inner Race (IR)', 2: 'Ball (B)', 3: 'Outer Race (OR)'}
# Explicit official file ID -> (class ID, official table anchor label).
VERIFIED_FILE_MAPPING = {
    'normal_baseline/97.mat': (0, 'Normal_0'),
    'normal_baseline/98.mat': (0, 'Normal_1'),
    'normal_baseline/99.mat': (0, 'Normal_2'),
    'normal_baseline/100.mat': (0, 'Normal_3'),
    '12k_drive_end/105.mat': (1, 'IR007_0'),
    '12k_drive_end/106.mat': (1, 'IR007_1'),
    '12k_drive_end/107.mat': (1, 'IR007_2'),
    '12k_drive_end/108.mat': (1, 'IR007_3'),
    '12k_drive_end/118.mat': (2, 'B007_0'),
    '12k_drive_end/119.mat': (2, 'B007_1'),
    '12k_drive_end/120.mat': (2, 'B007_2'),
    '12k_drive_end/121.mat': (2, 'B007_3'),
    '12k_drive_end/130.mat': (3, 'OR007@6_0'),
    '12k_drive_end/131.mat': (3, 'OR007@6_1'),
    '12k_drive_end/132.mat': (3, 'OR007@6_2'),
    '12k_drive_end/133.mat': (3, 'OR007@6_3'),
    '12k_drive_end/144.mat': (3, 'OR007@3_0'),
    '12k_drive_end/145.mat': (3, 'OR007@3_1'),
    '12k_drive_end/146.mat': (3, 'OR007@3_2'),
    '12k_drive_end/147.mat': (3, 'OR007@3_3'),
    '12k_drive_end/156.mat': (3, 'OR007@12_0'),
    '12k_drive_end/158.mat': (3, 'OR007@12_1'),
    '12k_drive_end/159.mat': (3, 'OR007@12_2'),
    '12k_drive_end/160.mat': (3, 'OR007@12_3'),
    '12k_drive_end/169.mat': (1, 'IR014_0'),
    '12k_drive_end/170.mat': (1, 'IR014_1'),
    '12k_drive_end/171.mat': (1, 'IR014_2'),
    '12k_drive_end/172.mat': (1, 'IR014_3'),
    '12k_drive_end/185.mat': (2, 'B014_0'),
    '12k_drive_end/186.mat': (2, 'B014_1'),
    '12k_drive_end/187.mat': (2, 'B014_2'),
    '12k_drive_end/188.mat': (2, 'B014_3'),
    '12k_drive_end/197.mat': (3, 'OR014@6_0'),
    '12k_drive_end/198.mat': (3, 'OR014@6_1'),
    '12k_drive_end/199.mat': (3, 'OR014@6_2'),
    '12k_drive_end/200.mat': (3, 'OR014@6_3'),
    '12k_drive_end/209.mat': (1, 'IR021_0'),
    '12k_drive_end/210.mat': (1, 'IR021_1'),
    '12k_drive_end/211.mat': (1, 'IR021_2'),
    '12k_drive_end/212.mat': (1, 'IR021_3'),
    '12k_drive_end/222.mat': (2, 'B021_0'),
    '12k_drive_end/223.mat': (2, 'B021_1'),
    '12k_drive_end/224.mat': (2, 'B021_2'),
    '12k_drive_end/225.mat': (2, 'B021_3'),
    '12k_drive_end/234.mat': (3, 'OR021@6_0'),
    '12k_drive_end/235.mat': (3, 'OR021@6_1'),
    '12k_drive_end/236.mat': (3, 'OR021@6_2'),
    '12k_drive_end/237.mat': (3, 'OR021@6_3'),
    '12k_drive_end/246.mat': (3, 'OR021@3_0'),
    '12k_drive_end/247.mat': (3, 'OR021@3_1'),
    '12k_drive_end/248.mat': (3, 'OR021@3_2'),
    '12k_drive_end/249.mat': (3, 'OR021@3_3'),
    '12k_drive_end/258.mat': (3, 'OR021@12_0'),
    '12k_drive_end/259.mat': (3, 'OR021@12_1'),
    '12k_drive_end/260.mat': (3, 'OR021@12_2'),
    '12k_drive_end/261.mat': (3, 'OR021@12_3'),
    '12k_drive_end/3001.mat': (1, 'IR028_0'),
    '12k_drive_end/3002.mat': (1, 'IR028_1'),
    '12k_drive_end/3003.mat': (1, 'IR028_2'),
    '12k_drive_end/3004.mat': (1, 'IR028_3'),
    '12k_drive_end/3005.mat': (2, 'B028_0'),
    '12k_drive_end/3006.mat': (2, 'B028_1'),
    '12k_drive_end/3007.mat': (2, 'B028_2'),
    '12k_drive_end/3008.mat': (2, 'B028_3'),
}
WINDOW_SAMPLES, TIMESTEPS, WIDTH, GUARD_SAMPLES = 840, 30, 28, 840


class TableLinks(HTMLParser):
    """Extract MAT anchor text and column number only from actual HTML tables."""

    def __init__(self):
        super().__init__()
        self.depth, self.column, self.anchor = 0, -1, None
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'table':
            self.depth += 1
        if not self.depth:
            return
        if tag == 'tr':
            self.column = -1
        elif tag in ('td', 'th'):
            self.column += 1
        elif tag == 'a':
            href = dict(attrs).get('href', '')
            if urlparse(href).path.endswith('.mat'):
                self.anchor = {'url': href, 'column': self.column, 'text': ''}

    def handle_data(self, data):
        if self.anchor is not None:
            self.anchor['text'] += data

    def handle_endtag(self, tag):
        if tag == 'a' and self.anchor is not None:
            self.anchor['text'] = self.anchor['text'].strip()
            self.links.append(self.anchor)
            self.anchor = None
        if tag == 'table':
            self.depth -= 1


def official_mapping(refresh=False):
    mapping, tables = {}, {}
    for directory, url in TABLES.items():
        cache = SCRIPT_DIR / (url.rsplit('/', 1)[1] + '.html')
        if refresh or not cache.is_file():
            with urlopen(Request(url, headers={'User-Agent': 'TR dataset preparation'}), timeout=60) as response:
                payload = response.read()
            cache.write_bytes(payload)
        parser = TableLinks()
        parser.feed(cache.read_text(encoding='utf-8'))
        expected_count = 4 if directory == 'normal_baseline' else 60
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
            relative = directory + '/' + Path(urlparse(link['url']).path).name
            if relative in mapping:
                raise ValueError(f'Duplicate official mapping: {relative}')
            mapping[relative] = {'class_id': class_id, 'class_name': CLASS_NAMES[class_id],
                                 'official_label': label, 'table_url': url,
                                 'download_url': link['url'], 'table_column': link['column']}
        tables[url] = {'snapshot': cache.name, 'sha256': sha256(cache)}
    observed = {file: (row['class_id'], row['official_label']) for file, row in mapping.items()}
    if observed != VERIFIED_FILE_MAPPING:
        raise ValueError('Official CWRU tables disagree with the verified 64-file mapping; review before regenerating')
    return mapping, tables


def extract_windows(signal):
    count = len(signal) // WINDOW_SAMPLES
    return np.asarray(signal[:count * WINDOW_SAMPLES].reshape(count, TIMESTEPS, WIDTH), dtype=np.float32)


def prepare(raw_dir=ROOT / 'data/raw/cwru_raw', output_dir=BUNDLE / 'cwru-12k-4', refresh_tables=False):
    raw_dir, output_dir = Path(raw_dir).absolute(), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping, tables = official_mapping(refresh_tables)
    paths = [p for directory in TABLES for p in (raw_dir / directory).glob('*.mat')]
    actual = {str(p.relative_to(raw_dir)) for p in paths}
    if actual != set(mapping) or len(paths) != 64:
        raise ValueError(f'CWRU must contain exactly the mapped 64 MAT files; unmapped={sorted(actual-set(mapping))}, missing={sorted(set(mapping)-actual)}')
    paths.sort(key=lambda p: (p.parent.name, int(p.stem)))
    windows, targets, offsets = {'train': [], 'test': []}, {'train': [], 'test': []}, {'train': 0, 'test': 0}
    files = []
    for path in paths:
        relative = str(path.relative_to(raw_dir))
        identity = mapping[relative]
        mat = loadmat(path)
        channels = [key for key in mat if key.endswith('_DE_time')]
        # The official 99.mat also embeds X098_DE_time from recording 98.
        # Prefer the file's own ID; single-channel 3001..3008 use legacy IDs.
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
        split_index = int(len(signal) * 0.8)
        train_end = split_index - GUARD_SAMPLES
        if train_end < WINDOW_SAMPLES or len(signal) - split_index < WINDOW_SAMPLES:
            raise ValueError(f'Insufficient chronological signal in {relative}')
        row = {'file': relative, **identity, 'de_channel': channel,
               'ignored_de_channels': [key for key in channels if key != channel], 'raw_samples': raw_samples,
               'source_sampling_rate_hz': 48000 if factor == 4 else 12000,
               'sampling_rate_hz': 12000, 'aligned_samples': len(signal), 'decimation_factor': factor,
               'split_index': split_index, 'train_segment': [0, train_end],
               'test_segment': [split_index, len(signal)], 'guard_samples': GUARD_SAMPLES,
               'sha256': sha256(path)}
        for split, segment in (('train', signal[:train_end]), ('test', signal[split_index:])):
            blocks = extract_windows(segment)
            windows[split].append(blocks)
            targets[split].extend([identity['class_id']] * len(blocks))
            row[f'{split}_windows'] = len(blocks)
            row[f'{split}_output_range'] = [offsets[split], offsets[split] + len(blocks)]
            row[f'{split}_unused_tail_samples'] = len(segment) % WINDOW_SAMPLES
            offsets[split] += len(blocks)
        files.append(row)
    x_train, x_test = np.concatenate(windows['train']), np.concatenate(windows['test'])
    # Accumulate in float64 for stable statistics over waveform windows, then
    # cast the normalized arrays to the required float32 representation.
    mean = x_train.mean(axis=(0, 1), dtype=np.float64)
    std = x_train.std(axis=(0, 1), dtype=np.float64)
    std[std < 1e-8] = 1.0
    for split, values in (('train', x_train), ('test', x_test)):
        np.save(output_dir / f'x_{split}.npy', ((values - mean) / std).astype(np.float32))
        np.save(output_dir / f'y_{split}.npy', np.asarray(targets[split], dtype=np.int64))
    summary = {'dataset': 'CWRU 12k DE 4-class (64 official recordings)',
               'raw_dir': str(raw_dir), 'source_file_count': 64, 'file_counts': {'normal_baseline': 4, '12k_drive_end': 60},
               'class_names': CLASS_NAMES, 'file_mapping': mapping, 'official_tables': tables,
               'window_samples': WINDOW_SAMPLES, 'stride': WINDOW_SAMPLES, 'window_size': TIMESTEPS,
               'target_dim': WIDTH, 'sampling_rate_hz': 12000, 'train_fraction': 0.8,
               'normal_resampling': 'scipy.signal.decimate(sig, 4, zero_phase=True)',
               'split_policy': 'per recording: split=floor(0.8*N); train=[0,split-840); test=[split,N)',
               'interval_convention': 'all segment and output ranges are half-open [start,end)',
               'guard_samples': GUARD_SAMPLES, 'split_sample_overlap': 0,
               'scaler': {'fit': 'training windows only', 'axes': [0, 1], 'mean': mean.tolist(),
                          'std': std.tolist(), 'minimum_std': 1e-8, 'accumulation_dtype': 'float64'},
               'class_counts': {split: {str(k): int(v) for k, v in sorted(Counter(labels).items())}
                                for split, labels in targets.items()},
               'files': files, 'raw_sha256': {row['file']: row['sha256'] for row in files},
               'source_manifest_sha256': sha256(raw_dir / 'manifest.json') if (raw_dir / 'manifest.json').is_file() else None,
               **verify_arrays(output_dir, classes={0, 1, 2, 3})}
    write_json(output_dir / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw/cwru_raw')
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'cwru-12k-4')
    parser.add_argument('--refresh-tables', action='store_true')
    args = parser.parse_args()
    summary = prepare(args.raw_dir, args.output_dir, args.refresh_tables)
    print(json.dumps({k: summary[k] for k in ('dataset', 'x_train_shape', 'x_test_shape', 'class_counts')}, indent=2))
