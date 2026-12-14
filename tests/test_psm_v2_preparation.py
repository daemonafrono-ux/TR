"""Check the supervised PSM-v2 preprocessing without writing to the real data bundle."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/psm_raw'
SCRIPT = ROOT / 'scripts/data-v2/prepare_psm_v2.py'


class PSMPreparationTests(unittest.TestCase):
    @unittest.skipUnless((RAW / 'test.csv').exists(), 'raw PSM not installed')
    def test_chronological_windows_scaling_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'psm-v2'
            cmd = [sys.executable, '-B', str(SCRIPT), '--output-dir', str(folder)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            meta = json.loads((folder / 'summary.json').read_text())
            self.assertEqual(meta['split_offsets'], [0, 52704, 70272, 87841])
            self.assertEqual(set(meta['raw_sha256']), {'test.csv', 'test_label.csv'})
            raw = np.loadtxt(RAW / 'test.csv', delimiter=',', skiprows=1)[:, 1:]
            truth = np.loadtxt(RAW / 'test_label.csv', delimiter=',', skiprows=1)[:, 1]
            mean, std = raw[:52704].mean(0), raw[:52704].std(0)
            np.testing.assert_allclose(meta['scaler']['mean'], mean)
            np.testing.assert_allclose(meta['scaler']['std'], std)
            for split, source, offset, start, stop, count, positives in [
                ('train', 'train', 0, 0, 52704, 5261, 1220),
                ('validation', 'train', 5261, 52704, 70272, 1747, 686),
                ('test', 'test', 0, 70272, 87841, 1747, 532),
            ]:
                self.assertEqual(meta[split + '_windows'], count)
                x = np.load(folder / f'x_{source}.npy', mmap_mode='r')[offset:offset + count]
                y = np.load(folder / f'y_{source}.npy')[offset:offset + count]
                self.assertEqual(x.shape, (count, 100, 28))
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual(y.dtype, np.float32)
                np.testing.assert_array_equal(y, truth[start + 99:stop:10])
                self.assertEqual(y.sum(), positives)
                self.assertFalse(x[:, :, 25:].any())
                for i in [0, 1, count - 1]:
                    left = start + 10 * i
                    self.assertLessEqual(left + 100, stop)
                    expected = ((raw[left:left + 100] - mean) / std).astype(np.float32)
                    np.testing.assert_allclose(x[i, :, :25], expected)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
