"""Post-hoc sensitivity check. Keep the full test set as the primary comparison."""
import json
from pathlib import Path

import numpy as np

from common import R, E1, REFERENCE, recall, top

excluded = {'test_img/11231-3.jpg', 'test_img/11231-4.jpg'}
names = json.loads((R.parents[1] / 'deepcrack-bottleneck/manifest.json').read_text())['files']['test']
keep = np.array([name not in excluded for name in names])
assert len(names) == len(set(names)) == 237 and keep.sum() == 235
n = int(keep.sum())
draws = np.random.default_rng(20261201).multinomial(n, np.full(n, 1/n), 4000).astype(float)
paths = {'unet': REFERENCE['unet'] / 'hist.npz', 'e1': E1 / 'test.npz', 'C': R / '1201-six-C/test.npz'}
estimates, boot = {}, {}
for name, path in paths.items():
    with np.load(path) as data:
        h = data['test'][:, :4].astype(float)
    if name == 'unet':
        totals = h.sum(-1)
    assert np.array_equal(h.sum(-1), totals)
    reduced = h[keep].sum(0)
    estimates[name] = recall(reduced)
    # Also keep each model's original 237-photo operating point unchanged.
    bg = top(h[:, 0].sum(0))
    cut = int((bg > .006 * bg[0]).sum())
    frac = (.006 * bg[0] - bg[cut]) / (bg[cut-1] - bg[cut])
    reverse = top(reduced)
    fixed = reverse[:, cut] + frac * (reverse[:, cut-1] - reverse[:, cut])
    fp, tp, thin, centre = fixed
    b, y, t, c = reverse[:, 0]
    print(name, 'thin / thick / thin centreline (%)')
    print('237 photos at 0.6% FPR', recall(h.sum(0)))
    print('235 photos at 0.6% FPR', estimates[name])
    print('235 photos, fixed original cutoff', 100*np.array([thin/t, (tp-thin)/(y-t), centre/c]), 'FPR (%)', 100*fp/b)
    counts = h[keep].reshape(n, -1)
    boot[name] = np.concatenate([recall((w @ counts).reshape(-1, 4, 2048)) for w in np.array_split(draws, 20)])

for a, b in [('e1','unet'), ('C','unet'), ('C','e1')]:
    ci = np.quantile(boot[a]-boot[b], [.025, .975], axis=0).T
    print(a, 'minus', b, 'at 0.6% FPR, difference (pp) / lower / upper')
    print(np.column_stack([estimates[a]-estimates[b], ci]))
