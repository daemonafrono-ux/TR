"""Copy historical psm_old byte-for-byte and document its reconstructed provenance."""

import argparse
import json
from pathlib import Path
import shutil

from common import BUNDLE, NPY_FILES, ROOT, sha256, verify_arrays, write_json


def prepare(source_dir=ROOT / 'data/old/psm_old', raw_dir=ROOT / 'data/raw/psm_raw',
            output_dir=BUNDLE / 'psm-old'):
    source_dir, raw_dir, output_dir = Path(source_dir).absolute(), Path(raw_dir).absolute(), Path(output_dir)
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError('Source and output directory must differ')
    output_dir.mkdir(parents=True, exist_ok=True)
    before = {name: sha256(source_dir / name) for name in NPY_FILES}
    for name in NPY_FILES:
        shutil.copyfile(source_dir / name, output_dir / name)
    after = {name: sha256(source_dir / name) for name in NPY_FILES}
    copied = {name: sha256(output_dir / name) for name in NPY_FILES}
    if before != after or before != copied:
        raise ValueError('PSM source/copy SHA256 mismatch')
    raw_sha = {name: sha256(raw_dir / name) for name in ('train.csv', 'test.csv', 'test_label.csv')
               if (raw_dir / name).is_file()}
    summary = {
        'dataset': 'PSM OLD (unchanged byte-for-byte copy)',
        'source_dir': str(source_dir),
        'source_resolved': str(source_dir.resolve()),
        'source_sha256': before,
        'copy_sha256': copied,
        'sha256_equal': True,
        'processing': 'byte-for-byte copy of historical psm_old; no preprocessing or relabeling',
        'reconstructed_historical_provenance': {
            'raw_files': {'train.csv': [132481, 25], 'test.csv': [87841, 25], 'test_label.csv': [87841, 1]},
            'window_size': 100,
            'stride': 20,
            'pooled_windows': {'from_train_csv': 6620, 'from_test_csv': 4388, 'total': 11008},
            'window_label_rule': 'last timestep label == 1 (1217 positive windows total: 953 train + 264 test)',
            'split': 'random 80/20 split over pooled 11,008 overlapping windows (8,806 train / 2,202 test)',
            'normalization': 'z-score on 25 active features fit on x_train (unclipped); right-padded with 3 zero columns to 28 dims',
            'known_limitation': 'stride=20 (80% overlap) pooled before random 80/20 split causes timestep overlap between train and test windows; retained unchanged for protocol continuity.',
        },
        'raw_sha256': raw_sha,
        **verify_arrays(output_dir, classes={0, 1}),
    }
    write_json(output_dir / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=ROOT / 'data/old/psm_old')
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw/psm_raw')
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'psm-old')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.raw_dir, args.output_dir), indent=2))
