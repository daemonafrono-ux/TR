"""CPU-only TEP validation check. Never load test arrays or select a checkpoint on test data."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, stdev

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
import torch
from torch import nn

from common import BUNDLE, ROOT, sha256, write_json

SEEDS = (42, 3407, 7, 2025)
EPOCHS = 38
DEFAULT = ROOT / 'save/012_tep_cpu_validation'


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.LSTM(28, 32, batch_first=True)
        self.c = nn.Linear(32, 1)

    def forward(self, x):
        return self.c(self.l(x)[0][:, -1, :])[:, 0]


def metrics(y, score, fault=None):
    pred = score >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = dict(f1=float(f1_score(y, pred, zero_division=0)),
                  precision=float(precision_score(y, pred, zero_division=0)),
                  recall=float(recall_score(y, pred)), fpr=float(fp/(fp+tn)),
                  auroc=float(roc_auc_score(y, score)), ap=float(average_precision_score(y, score)),
                  mcc=float(matthews_corrcoef(y, pred)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    if fault is not None:
        result['per_fault_recall'] = {str(i): float(pred[fault == i].mean()) for i in range(1, 21)}
    return result


def read_dev(folder):
    meta = json.loads((folder / 'summary.json').read_text())
    n = meta['train_windows']
    for file in ('x_train.npy', 'y_train.npy'):
        if sha256(folder / file) != meta['array_sha256'][file]:
            raise ValueError('Changed TEP development set')
    x = np.load(folder / 'x_train.npy')
    y = np.load(folder / 'y_train.npy')
    faults = np.zeros(len(y), dtype=int)
    with (folder / 'windows.csv').open() as f:
        for row in csv.DictReader(f):
            if row['split'] == 'test':
                break
            faults[int(row['index'])] = int(row['faultNumber'])
    if len(y) != n + meta['validation_windows'] or not np.array_equal(y, faults > 0):
        raise ValueError('Window metadata differs from labels')
    return x, y, n, faults


def run(args):
    method, seed, folder, dest = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y, n, faults = read_dev(folder)
    labels = y[:n] if method != 'shuffled' else np.random.default_rng(seed).permutation(y[:n])
    history = {}
    if method == 'always_fault':
        scores = np.ones(len(y))
    elif method == 'trees':
        features = np.column_stack([x.mean(1), x.std(1), x.min(1), x.max(1),
                                    x[:, -1] - x[:, 0], np.diff(x, axis=1).std(1)])
        clf = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2, n_jobs=1, random_state=seed)
        clf.fit(features[:n], labels)
        scores = clf.predict_proba(features)[:, 1]
    else:
        model = LSTM().cpu()
        X, Y = torch.from_numpy(x), torch.from_numpy(labels)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.BCEWithLogitsLoss()
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for ids in torch.randperm(n).split(64):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(X[ids]), Y[ids])
                loss.backward()
                optimizer.step()
            if epoch in (1, 5, 10, 20, EPOCHS):
                model.eval()
                with torch.no_grad():
                    scores = torch.cat([model(z).sigmoid() for z in X.split(128)]).numpy()
                history[epoch] = metrics(y[n:], scores[n:])
                print(method, seed, 'epoch', epoch, 'validation F1', history[epoch]['f1'], flush=True)
    result = dict(method=method, seed=seed, train=metrics(labels, scores[:n]),
                  validation=metrics(y[n:], scores[n:], faults[n:]), validation_history=history)
    write_json(dest / f'{method}_{seed}.json', result)
    np.save(dest / f'{method}_{seed}_validation_scores.npy', scores[n:])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=BUNDLE / 'tep')
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, dest / 'check_tep_cpu.py')
    shutil.copy2(Path(__file__).with_name('common.py'), dest / 'common.py')
    jobs = [('lstm', s) for s in SEEDS] + [('shuffled', 42), ('trees', 42), ('always_fault', 42)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, [(m, s, args.data, dest) for m, s in jobs]))
    lstm = [r['validation'] for r in results if r['method'] == 'lstm']
    def stats(x):
        return dict(mean=mean(x), sd=stdev(x))
    report = dict(device='cpu', test_evaluated=False, dataset_summary_sha256=sha256(args.data/'summary.json'),
                  epochs=EPOCHS, threshold=0.5, seeds=SEEDS, runs=results,
                  lstm_validation={k: stats([r[k] for r in lstm]) for k in
                                   ['f1', 'precision', 'recall', 'fpr', 'auroc', 'ap', 'mcc']},
                  lstm_per_fault={str(i): stats([r['per_fault_recall'][str(i)] for r in lstm])
                                  for i in range(1, 21)})
    write_json(dest / 'summary.json', report)
    print(json.dumps(report['lstm_validation'], indent=2))


if __name__ == '__main__':
    main()
