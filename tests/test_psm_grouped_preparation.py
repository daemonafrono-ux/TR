"""Check actual 010-grid windows, including their full context and raw event membership."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/psm_raw'
SCRIPT = ROOT / 'scripts/data-v2/prepare_psm_grouped.py'


@unittest.skipUnless((RAW / 'train.csv').exists(), 'raw PSM not installed')
class PsmGroupedPreparationTests(unittest.TestCase):
    def test_rebuild_and_verify_raw_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'psm-grouped'
            cmd = [sys.executable, '-B', str(SCRIPT), '--output-dir', str(folder)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            meta = json.loads((folder / 'summary.json').read_text())
            nominal = np.genfromtxt(RAW / 'train.csv', delimiter=',', skip_header=1)
            labeled = np.loadtxt(RAW / 'test.csv', delimiter=',', skiprows=1)
            np.testing.assert_array_equal(nominal[-1], labeled[0])
            raw = np.nan_to_num(np.vstack([nominal[:-1, 1:], labeled[:, 1:]]))
            truth = np.loadtxt(RAW / 'test_label.csv', delimiter=',', skiprows=1)[:, 1]
            y = np.r_[np.zeros(132480), truth]
            owner = np.full(len(y), -1)
            mean, std = np.array(meta['scaler']['mean']), np.array(meta['scaler']['std'])
            for group, (split, n, positives) in enumerate([
                    ('train', 6880, 803), ('validation', 1610, 149), ('test', 2189, 265)]):
                item = meta['splits'][split]
                starts = np.concatenate([np.arange(a, b - 99, 20) for a, b in item['spans']])
                self.assertEqual(len(starts), n)
                self.assertTrue(np.all(starts % 20 == 0))
                self.assertTrue(np.all((starts + 99 < 132480) | (starts >= 132480)))
                times = starts[:, None] + np.arange(100)
                self.assertTrue(np.all(owner[times] == -1))
                owner[times] = group
                source = 'test' if split == 'test' else 'train'
                start = meta['train_windows'] if split == 'validation' else 0
                windows = np.load(folder / f'x_{source}.npy', mmap_mode='r')[start:start+n]
                labels = np.load(folder / f'y_{source}.npy')[start:start+n]
                np.testing.assert_array_equal(labels, y[starts + 99])
                self.assertEqual(labels.sum(), positives)
                self.assertEqual(windows.shape, (n, 100, 28))
                self.assertFalse(windows[:, :, 25:].any())
                if group == 0:
                    np.testing.assert_allclose(mean, raw[times].mean((0, 1)))
                    np.testing.assert_allclose(std, raw[times].std((0, 1)))
                for i in range(0, n, 128):
                    expected = (raw[times[i:i+128]] - mean) / std
                    np.testing.assert_allclose(windows[i:i+128, :, :25], expected, rtol=1e-6, atol=1e-6)
            self.assertFalse(np.isin(owner[132480+70272:], [0, 1]).any())
            runs = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)
            self.assertEqual(len(runs), 72)
            for a, b in runs:
                self.assertGreaterEqual(owner[a], 0)
                self.assertTrue(np.all(owner[a:b] == owner[a]))
            # Every change of split has at least 100 minutes without any window.
            used = np.flatnonzero(owner != -1)
            self.assertTrue((np.diff(used)[np.diff(owner[used]) != 0] > 100).all())
