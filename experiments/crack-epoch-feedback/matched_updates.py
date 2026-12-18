"""Matched one-tile update diagnostics at each locked seed's common warm model."""
import json
from pathlib import Path

import numpy as np

from mechanism import intervention


RUNS = Path(__file__).resolve().parent / 'runs'


def run():
    lock = json.loads((RUNS / 'lock.json').read_text())
    repeat = []
    for seed in lock['seeds']:
        ready = json.loads((RUNS / f'readiness-{seed}.json').read_text())
        result = intervention(seed, ready['epoch'], lock['lr'])
        records = result['trials']
        gains = []
        for item in records:
            def separation(arm):
                scores = np.array(arm['after']) - np.array(arm['before'])
                return scores[0] - scores[1]
            base, candidate = item['arms']
            assert np.allclose(base['before'], candidate['before'], rtol=1e-5, atol=1e-6)
            gains.append(separation(candidate) - separation(base))
        repeat.append(dict(seed=seed, mean_gap=float(np.mean(gains)), **result['summary']))
        print(seed, repeat[-1]['mean_gap'], flush=True)
    rng = np.random.default_rng(8913)
    effect = np.array([item['mean_gap'] for item in repeat])
    boot = effect[rng.integers(len(effect), size=(5000, len(effect)))].mean(axis=1)
    out = dict(seeds=repeat, mean_gap=float(effect.mean()), seed_ci=np.quantile(boot,[.025,.975]).tolist(),
               pairs=sum(item['n'] for item in repeat), favorable=sum(item['favorable'] for item in repeat),
               median_of_seed_cosines=float(np.median([item['median_update_cosine'] for item in repeat])))
    (RUNS / 'matched-updates.json').write_text(json.dumps(out))
    print({k: v for k, v in out.items() if k != 'seeds'}, flush=True)


if __name__ == '__main__':
    run()
