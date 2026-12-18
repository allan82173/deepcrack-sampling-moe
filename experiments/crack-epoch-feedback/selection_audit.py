"""Does the epoch-t selection predict epoch-(t+1) loss on a uniformly trained model?"""
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'


def audit():
    arms = json.loads((RUNS / 'confirmation-test.json').read_text())['arms']
    assets = Path(os.environ.get('CRACK_ASSETS', '/tmp/crack-sampling-assets'))
    with np.load(assets / 'train-meta.npz') as meta:
        area = meta['features'][:, 0]
        positives = np.flatnonzero(meta['counts'] > 0)
    with np.load(RUNS / 'confirmation-paired-counts.npz') as data:
        parents = np.setdiff1d(np.unique(positives // 16), data['parents'])
    rows = []
    for random, adaptive in arms:
        folder = RUNS / random['label']
        run = json.loads((folder / 'result.json').read_text())
        seed, epoch = run['seed'], run['warm'] + 1
        with np.load(folder / f'epoch-{epoch}.npz') as data:
            ids = data['batches'][:, :4].ravel()
            losses = data['positive_losses']
        assert len(ids) == len(np.unique(ids)) == len(losses)
        selection = json.loads((RUNS / adaptive['label'] / f'select-{epoch}.json').read_text())
        sampler_rng = np.random.default_rng([seed, epoch, 165])
        donors = sampler_rng.permutation(parents)[:len(parents) // 2]
        receiver = sampler_rng.permutation(np.flatnonzero(~np.isin(ids // 16, donors)))
        n = len(selection['added'])
        pool = receiver[n:]
        assert set(ids[receiver[:n]]) == set(selection['dropped'])
        picked = np.isin(ids[pool], selection['added'])
        assert picked.sum() == n
        # Use observed losses from the RANDOM arm so the preferential repeats cannot
        # themselves change which samples the audit calls difficult.
        hard = np.zeros(len(pool), dtype=bool)
        hard[np.argsort(-losses[pool], kind='stable')[:len(pool) // 4]] = True
        small = np.argsort(area[ids[pool]], kind='stable')[:n]
        rows.append(dict(seed=seed, eligible=len(pool), chosen=n,
                         selected=float(hard[picked].mean()),
                         uniform=float(hard.mean()), area_only=float(hard[small].mean())))
    values = np.array([[row[key] for key in ('selected', 'uniform', 'area_only')] for row in rows])
    diff = values[:, :1] - values[:, 1:]
    rng = np.random.default_rng(6314)
    boot = diff[rng.integers(len(rows), size=(5000, len(rows)))].mean(axis=1)
    out = dict(rows=rows, methods=['selected', 'uniform', 'area_only'],
               means=values.mean(0).tolist(), differences=diff.mean(0).tolist(),
               seed_ci=np.quantile(boot, [.025, .975], axis=0).tolist())
    (RUNS / 'selection-audit.json').write_text(json.dumps(out))
    return out


if __name__ == '__main__':
    print({k: v for k, v in audit().items() if k != 'rows'})
