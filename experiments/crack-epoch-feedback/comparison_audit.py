"""Verify matched exposure and quantify checkpoint choice from archived counts."""
import json
from pathlib import Path

import numpy as np

from epoch_audit import summarize


RUNS = Path(__file__).resolve().parent / 'runs'


def exposure(folder, epoch):
    path = folder / f'epoch-{epoch}.npz'
    with np.load(path) as data:
        ids = data['batches']
    _, counts = np.unique(ids, return_counts=True)
    return len(ids), np.bincount(counts)[1:].tolist()


def audit():
    main = json.loads((RUNS / 'confirmation-test.json').read_text())
    sham = json.loads((RUNS / 'secondary-score-vs-shuffle-test.json').read_text())
    same = []
    for pair in sham['arms']:
        folders = [RUNS / run['label'] for run in pair]
        first = json.loads((folders[0] / 'result.json').read_text())['warm'] + 1
        epoch = first
        while all((folder / f'epoch-{epoch}.npz').is_file() for folder in folders):
            (n, a), (m, b) = [exposure(folder, epoch) for folder in folders]
            if n == m == exposure(folders[0], first)[0]:
                assert a == b
                same.append(dict(arms=[p.name for p in folders], epoch=epoch, multiplicity=a, updates=n))
            epoch += 1
    assert same
    arms = []
    for j in range(2):
        records = [summarize(RUNS / pair[j]['label']) for pair in main['arms']]
        arms.append({k: float(np.mean([row[k] for row in records]))
                     for k in ('steps','seconds','head_update','encoder_update')})
    with np.load(RUNS / 'confirmation-paired-counts.npz') as last, np.load(RUNS / 'retained-paired-counts.npz') as best:
        assert np.array_equal(last['parents'], best['parents'])
        def rate(a):
            total = a.sum(1)
            return total[:, 4] / np.maximum(1, total[:, 5])
        pairs = [(last[k], best[k]) for k in ('random','candidate')]
        ns, ni = pairs[0][0].shape[:2]
        diff = [float((rate(b) - rate(a)).mean()) for a, b in pairs]
        rng = np.random.default_rng(2512)
        boots = []
        for _ in range(5000):
            s, p = rng.integers(ns, size=ns), rng.integers(ni, size=ni)
            if not pairs[0][0][0,p,5].sum():
                continue
            boots.append([(rate(b[s][:,p]) - rate(a[s][:,p])).mean() for a, b in pairs])
    out = dict(common_complete_epochs=same, training=arms, checkpoint_effect=diff,
               checkpoint_ci=np.quantile(boots, [.025,.975], axis=0).tolist())
    (RUNS / 'comparison-audit.json').write_text(json.dumps(out))
    print('Common complete epoch pairs:', len(same), 'first histogram:', same[0]['multiplicity'])
    print('Training conditions and checkpoint contrasts:', arms, diff, out['checkpoint_ci'])


if __name__ == '__main__':
    audit()
