"""Paired photo-level development and final comparisons on the presentation's fixed FPR axis."""
import argparse
import json
import sys

import numpy as np

from analyze_moe_v2 import BASE_RUNS, V2_RUNS, at_fpr, top, val_f1_thr
from followup_train import ARMS, ROOT, profile
from train_moe_v2 import HighResMoEUNet
sys.path.insert(0, str(BASE_RUNS.parent))
from train import UNet

REFERENCE = {
    'unet': BASE_RUNS / '1201-uniform',
    'unet4': BASE_RUNS / '1201-thinw',
    'm4u': V2_RUNS / '1201-v2-moe-uniform',
    'm4s': V2_RUNS / '1201-v2-moe-thinsamp4x',
    'm6s': V2_RUNS / '1201-v2-moe-w6-thinsamp4x',
}
METRICS = ('thin', 'thick', 'centre')


def recall(counts):
    bg, fg, th, cl = np.moveaxis(counts[..., :4, :], -2, 0)
    return np.stack([at_fpr(bg, pos, .006) for pos in (th, fg - th, cl)], axis=-1)


def measures(part):
    folders = dict(REFERENCE)
    for arm in ARMS:
        folder = ROOT / ('1201-' + arm)
        if (folder / 'done.json').is_file():
            folders[arm.split('-')[0]] = folder
    n = 30 if part == 'val' else 237
    draws = np.random.default_rng(20261201).multinomial(n, np.full(n, 1/n), 4000).astype(float)
    rows, dist, totals = {}, {}, None
    def paired_dist(h):
        assert h.shape == (n, 5, 2048) and np.array_equal(h.sum(-1), totals)
        return np.concatenate([recall((w @ h.reshape(n, -1)).reshape(-1, 5, 2048))
                               for w in np.array_split(draws, 20)])

    for tag, path in folders.items():
        logs = [json.loads(f.read_text()) for f in sorted(path.glob('log-*.json'))]
        assert [x['epoch'] for x in logs] == list(range(1, 61))
        cls = (UNet if tag.startswith('unet') else HighResMoEUNet) if tag in REFERENCE else ARMS[path.name[5:]][0]
        params, macs = profile(cls)
        with np.load(path / 'hist.npz') as saved:
            vt = val_f1_thr(saved['val'])
            if part == 'test' and tag not in REFERENCE:
                h = dict(np.load(path / 'test.npz'))
            else:
                h = {k: saved[k] for k in saved.files if k.startswith(part)}
        counts = h[part].astype(float)
        if totals is None:
            totals = counts.sum(-1)
        agg = counts.sum(0)
        bg, fg = agg[:2]
        vals = recall(agg)
        row = dict(zip(METRICS, vals.tolist()))
        row.update(iou=100*top(fg)[vt]/(fg.sum()+top(bg)[vt]), params=params, macs=macs,
                   minutes=sum(x['seconds'] for x in logs)/60, unique=np.mean([x['unique'] for x in logs]))
        for suffix in ('_expA', '_expB', '_ema'):
            if part + suffix in h:
                row[suffix[1:]] = recall(h[part+suffix].sum(0)).tolist()
        rows[tag] = row
        dist[tag] = paired_dist(counts)
        if (path / 'matched.pt').exists() and (path / (part + '.npz')).exists():
            with np.load(path / (part + '.npz')) as matched:
                step = int(matched['step'])
                assert step == 8100 * rows['m6s']['macs'] // macs
                row['step'] = step
                for mode in ('matched', 'half', 'matched_half'):
                    if mode not in matched.files:
                        continue
                    hist = matched[mode].astype(float)
                    values = recall(hist.sum(0)).tolist()
                    row[mode] = values
                    dist[tag+'_'+mode] = paired_dist(hist)
        print(f"{tag:8} {vals[0]:8.3f} {vals[1]:8.3f} {vals[2]:8.3f} | iou {row['iou']:6.3f}  {params:,}  {macs/1e9:.4f} G  {row['minutes']:.2f} min")
    contrasts = {}
    def difference(key, a, b, c=None, d=None):
        boot = dist[a] - dist[b]
        delta = points[a] - points[b]
        if c:
            boot -= dist[c] - dist[d]
            delta -= points[c] - points[d]
        low, high = np.quantile(boot, [.025, .975], axis=0)
        contrasts[key] = {k:[v,lo,hi] for k,v,lo,hi in zip(METRICS,delta,low,high)}

    points = {key:np.array([row[m] for m in METRICS]) for key, row in rows.items()}
    for key in dist.keys() - rows.keys():
        tag, mode = key.split('_', 1)
        points[key] = np.array(rows[tag][mode])
    for a in dist:
        for b in rows:
            if a != b:
                difference(f'{a}-{b}', a, b)
    if 'e1' in rows:
        difference('sampling-by-weight', 'm6s', 'e1', 'm4s', 'm4u')
    if 'e4' in rows:
        difference('sampling-by-encoder', 'e3', 'e4', 'm6s', 'e1')
        difference('sampling-by-encoder-matched', 'e3_matched', 'e4_matched', 'm6s', 'e1')
        difference('sampling-by-encoder-half', 'e3_half', 'e4_half', 'm6s', 'e1')
    output = dict(part=part, n=n, seed=1201, fpr=.006, rows=rows, delta_and_ci95=contrasts)
    file = ROOT / (part + '-metrics.json')
    file.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=('val','test'))
    measures(parser.parse_args().split)
