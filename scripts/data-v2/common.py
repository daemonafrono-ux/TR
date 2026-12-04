"""Shared deterministic preparation helpers for data_processed_v2; raw sources are read-only."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / 'data/data_processed_v2'
NPY_FILES = ('x_train.npy', 'y_train.npy', 'x_test.npy', 'y_test.npy')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 ** 2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def verify_arrays(folder, classes=None):
    result = {}
    for split in ('train', 'test'):
        x = np.load(folder / f'x_{split}.npy', mmap_mode='r')
        y = np.load(folder / f'y_{split}.npy', mmap_mode='r')
        if x.ndim != 3 or x.shape[-1] != 28 or y.shape != (len(x),) or len(x) == 0:
            raise ValueError(f'Invalid {folder.name}/{split} shapes: {x.shape}, {y.shape}')
        for array in (x, y):
            for start in range(0, len(array), 4096):
                if not np.isfinite(array[start:start + 4096]).all():
                    raise ValueError(f'Nonfinite values in {folder.name}/{split}')
        if classes is not None and set(np.unique(y)) != set(classes):
            raise ValueError(f'Missing/unexpected classes in {folder.name}/{split}')
        result.update({
            f'x_{split}_shape': list(x.shape),
            f'y_{split}_shape': list(y.shape),
            f'x_{split}_dtype': str(x.dtype),
            f'y_{split}_dtype': str(y.dtype),
            f'y_{split}_range': [float(y.min()), float(y.max())],
        })
    result['array_sha256'] = {name: sha256(folder / name) for name in NPY_FILES}
    return result
