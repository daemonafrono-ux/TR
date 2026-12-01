"""Copy the historical PSM arrays without touching or rewriting their source."""

import argparse
import json
from pathlib import Path
import shutil

from common import BUNDLE, NPY_FILES, ROOT, sha256, verify_arrays, write_json


def prepare(source_dir=ROOT / 'data/old/psm_old', output_dir=BUNDLE / 'psm-old'):
    source_dir, output_dir = Path(source_dir).absolute(), Path(output_dir)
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
    summary = {'dataset': 'PSM OLD (unchanged copy)', 'source_dir': str(source_dir),
               'source_resolved': str(source_dir.resolve()), 'source_sha256': before,
               'copy_sha256': copied, 'sha256_equal': True,
               'processing': 'byte-for-byte copy; no preprocessing or relabeling',
               **verify_arrays(output_dir, classes={0, 1})}
    write_json(output_dir / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=ROOT / 'data/old/psm_old')
    parser.add_argument('--output-dir', type=Path, default=BUNDLE / 'psm-old')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output_dir), indent=2))
