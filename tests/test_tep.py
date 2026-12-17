"""CPU tests for the simulation-level TEP protocol, transforms, and 010 output path."""
import copy
import csv
import json
from pathlib import Path
import sys
import unittest

import numpy as np

from trcore.config import parse_config
from trcore.data import build_manifest, load_data, validate_manifest
from trcore.metrics import task_metrics

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'data/data_processed_v2'
sys.path.insert(0, str(ROOT / 'scripts/data-v2'))
from prepare_tep import audit_plan, cross_duplicates, project, window_plan
sys.path.pop(0)


class TepPreparationTests(unittest.TestCase):
    def test_plan_balances_all_faults_and_keeps_simulation_groups_intact(self):
        a, b = window_plan(), window_plan()
        stats = audit_plan(a)
        for s, count in [('train', 12800), ('validation', 3200), ('test', 2000)]:
            np.testing.assert_array_equal(a[s], b[s])
            self.assertEqual(len(a[s]), count)
            self.assertEqual(stats[s]['positive'], count // 2)
            self.assertEqual(set(stats[s]['fault_counts'].values()), {count // 40})
            self.assertGreaterEqual(a[s][:, 2].min(), 161 if s == 'test' else 21)
            self.assertLessEqual(a[s][:, 2].max()+29, 960 if s == 'test' else 500)
        a['validation'][:, 1][a['validation'][:, 1] == a['validation'][0, 1]] = a['train'][0, 1]
        with self.assertRaisesRegex(ValueError, 'partition'):
            audit_plan(a)
        b['test'][3, 2] = 160
        with self.assertRaises(ValueError):
            audit_plan(b)

    def test_pca_never_uses_holdout_rows(self):
        rng = np.random.default_rng(8)
        raw = {s: rng.normal(size=(12, 30, 52)) for s in ('train', 'validation', 'test')}
        a, t = project(raw)
        raw['validation'] += 1000
        raw['test'] *= 1000
        b, u = project(raw)
        for name in t:
            np.testing.assert_array_equal(t[name], u[name])
        np.testing.assert_array_equal(a['train'], b['train'])
        np.testing.assert_allclose(t['components'] @ t['components'].T, np.eye(28), atol=1e-12)
        self.assertEqual(cross_duplicates(a), 0)
        a['validation'][0] = a['train'][5]
        self.assertEqual(cross_duplicates(a), 1)

    def test_positive_f1_and_invalid_predictions(self):
        args = ([0, 0, 0, 1, 1], ['0', '0', '0', '1', 'invalid'], ['0', '1'])
        self.assertEqual(task_metrics('tep', *args), task_metrics('psm-old', *args))
        self.assertAlmostEqual(task_metrics('tep', *args)['f1'], 2 / 3)

    @unittest.skipUnless((BUNDLE / 'tep/summary.json').is_file(), 'prepared TEP is not installed')
    def test_real_index_and_manifest(self):
        cfg, _ = parse_config(['--tasks', 'tep', '--data-root', str(BUNDLE), '--device', 'cpu',
                               '--output-mode', 'numeric_expectation'])
        data, manifest, classes, width = load_data(cfg)
        self.assertEqual((classes['tep'], width), (['0', '1'], 28))
        plans = window_plan()
        with (BUNDLE / 'tep/windows.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), sum(map(len, plans.values())))
        for s, expected in plans.items():
            ds = data[s]['tep']
            self.assertEqual(ds[0]['series'].shape, (30, 28))
            meta = [row for row in rows if row['split'] == s]
            np.testing.assert_array_equal(ds.indices, [int(row['index']) for row in meta])
            np.testing.assert_array_equal(expected, [[int(row[k]) for k in ('faultNumber', 'simulationRun', 'start')]
                                                      for row in meta])
            np.testing.assert_array_equal(ds.y[ds.indices], expected[:, 0] > 0)
        modified = copy.deepcopy(manifest)
        modified['tasks']['tep']['transform_sha256'] = 'stale'
        with self.assertRaisesRegex(ValueError, 'TEP'):
            validate_manifest(modified, manifest)
        with self.assertRaisesRegex(ValueError, 'TEP'):
            build_manifest(BUNDLE, ('tep',), 0.25, 7)
