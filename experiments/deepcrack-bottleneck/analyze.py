"""Paired comparison of every arm with `uniform`, using the per-photograph histograms saved by train.py.
Works on whatever runs are finished; a seed counts for an arm only if its uniform run is done too."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
SEEDS = (1201, 3407, 5701)
ARMS = ('uniform', 'hard4x', 'hard16x', 'hard4x-u7', 'static4x', 'rho4x', 'thinw', 'aug', 'wide')
BG, CRACK, THIN, CENTRE, NEAR = range(5)
DRAWS = 4000


def top(h):                                    # counts at or above each threshold bin
    return h[..., ::-1].cumsum(-1)[..., ::-1]


def at_fpr(bg, pos, target):
    """Recall of `pos` at the threshold where `bg` false-positive rate equals target (linear in between bins).
    bg, pos: (..., bins) summed over photographs."""
    fp, tp = top(bg), top(pos)
    want = target * bg.sum(-1, keepdims=True)
    t = (fp > want).sum(-1, keepdims=True).clip(1, bg.shape[-1] - 1)   # first bin with fp <= want
    g = lambda a, i: np.take_along_axis(a, i, -1)
    a = (want - g(fp, t)) / np.maximum(g(fp, t - 1) - g(fp, t), 1e-9)
    return 100 * ((g(tp, t) + a * (g(tp, t - 1) - g(tp, t))) / pos.sum(-1, keepdims=True))[..., 0]


def measures(s, vt):
    """s: (..., 5, bins) summed test histograms; vt: validation-F1 threshold bin. Returns named values in %."""
    fp, tp, thin = top(s[..., BG, :])[..., vt], top(s[..., CRACK, :])[..., vt], top(s[..., THIN, :])[..., vt]
    n = lambda k: s[..., k, :].sum(-1)
    return {
        'thin@0.6%fpr': at_fpr(s[..., BG, :], s[..., THIN, :], .006),
        'centre@0.6%fpr': at_fpr(s[..., BG, :], s[..., CENTRE, :], .006),
        'all@0.6%fpr': at_fpr(s[..., BG, :], s[..., CRACK, :], .006),
        'thin@0.2%far-fpr': at_fpr(s[..., BG, :] - s[..., NEAR, :], s[..., THIN, :], .002),
        'val-thr thin': 100 * thin / n(THIN), 'val-thr iou': 100 * tp / (n(CRACK) + fp), 'val-thr fpr': 100 * fp / n(BG),
        'val-thr centre': 100 * top(s[..., CENTRE, :])[..., vt] / n(CENTRE),
    }


def val_threshold(v):
    bg, fg = v[:, BG].sum(0), v[:, CRACK].sum(0); fp, tp = top(bg), top(fg)
    return int(np.argmax(2 * tp / np.maximum(1, fg.sum() + tp + fp)))


def main():
    done = {(s, a) for s in SEEDS for a in ARMS if (RUNS / f'{s}-{a}' / 'done.json').exists()}
    hist = {k: np.load(RUNS / f'{k[0]}-{k[1]}' / 'hist.npz') for k in done}
    w = np.random.default_rng(20261201).multinomial(237, np.full(237, 1 / 237), DRAWS).astype(np.float64)
    out = {'seeds': {}, 'arms': {}}
    for tag in ('', '_ema'):
        point, boot = {}, {}
        for k, h in hist.items():
            t, vt = h['test' + tag].astype(np.float64), val_threshold(h['val' + tag])
            point[k] = measures(t.sum(0), vt)
            b = [measures(np.einsum('dp,pkb->dkb', w[i:i + 250], t), vt) for i in range(0, DRAWS, 250)]
            boot[k] = {m: np.concatenate([x[m] for x in b]) for m in b[0]}
        for a in ARMS:
            seeds = [s for s in SEEDS if (s, a) in done and (s, 'uniform') in done]
            if not seeds: continue
            row = {'seeds': seeds}
            for m in point[(seeds[0], a)]:
                vals = [float(point[(s, a)][m]) for s in seeds]
                d = [float(point[(s, a)][m] - point[(s, 'uniform')][m]) for s in seeds]
                bd = np.mean([boot[(s, a)][m] - boot[(s, 'uniform')][m] for s in seeds], 0)
                row[m] = dict(mean=float(np.mean(vals)), by_seed=vals, delta=float(np.mean(d)), delta_by_seed=d,
                              ci95=[float(x) for x in np.quantile(bd, [.025, .975])])
            out['arms'].setdefault(a, {})['final' + tag] = row
    for (s, a) in sorted(done):                                       # what the sampler actually did
        logs = [json.loads((RUNS / f'{s}-{a}' / f'log-{e:02d}.json').read_text()) for e in range(1, 61)]
        mid = logs[1:53]
        out['arms'][a].setdefault('training', {})[str(s)] = dict(
            unique_tiles=float(np.mean([l['unique'] for l in mid])), max_repeat=int(max(l['max_repeat'] for l in mid)),
            thin_frac_drawn=float(np.mean([l['thin_frac_drawn'] for l in mid])),
            crack_area_drawn=float(np.mean([l['crack_area_drawn'] for l in mid])),
            final_train_loss=logs[-1]['loss'], minutes=sum(l['seconds'] for l in logs) / 60,
            val_iou={l['epoch']: l['validation']['iou'] for l in logs if 'validation' in l})
    (ROOT / 'results.json').write_text(json.dumps(out, indent=1))
    for tag in ('final', 'final_ema'):
        print(f'\n== {tag}: mean over seeds | delta vs uniform [95% photo-bootstrap CI] | per-seed delta')
        for m in ('thin@0.6%fpr', 'centre@0.6%fpr', 'thin@0.2%far-fpr', 'val-thr thin', 'val-thr iou', 'val-thr fpr'):
            print(f'-- {m}')
            for a in ARMS:
                r = out['arms'].get(a, {}).get(tag)
                if not r: continue
                x = r[m]
                print(f"  {a:10s} n={len(r['seeds'])} {x['mean']:7.3f} | {x['delta']:+6.3f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] | "
                      + ' '.join(f'{d:+.2f}' for d in x['delta_by_seed']))
    print('\n== training')
    for a in ARMS:
        for s, t in out['arms'].get(a, {}).get('training', {}).items():
            print(f"  {a:10s} {s} unique {t['unique_tiles']:.0f} maxrep {t['max_repeat']} thin_frac {t['thin_frac_drawn']:.3f} "
                  f"loss {t['final_train_loss']:.4f} min {t['minutes']:.1f} valIoU60 {t['val_iou'][60]:.4f}")


if __name__ == '__main__':
    main()
