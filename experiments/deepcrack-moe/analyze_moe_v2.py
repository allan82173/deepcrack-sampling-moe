"""Apples-to-apples paired comparison of v2 HighResMoEUNet arms against v1 MoE and saved
deepcrack-bottleneck baselines (seed 1201, 4,000-draw paired photo-bootstrap 95% CIs)."""
import json
from pathlib import Path
import numpy as np

MOE_ROOT = Path(__file__).resolve().parent
V2_RUNS = MOE_ROOT / 'runs_v2'
V1_RUNS = MOE_ROOT / 'runs'
BASE_RUNS = MOE_ROOT.parent / 'deepcrack-bottleneck' / 'runs'

BG, CRACK, THIN, CENTRE, NEAR = range(5)
DRAWS = 4000


def top(h):
    return h[..., ::-1].cumsum(-1)[..., ::-1]


def at_fpr(bg, pos, target):
    fp, tp = top(bg), top(pos)
    want = target * bg.sum(-1, keepdims=True)
    t = (fp > want).sum(-1, keepdims=True).clip(1, bg.shape[-1] - 1)
    g = lambda a, i: np.take_along_axis(a, i, -1)
    a = (want - g(fp, t)) / np.maximum(g(fp, t - 1) - g(fp, t), 1e-9)
    return 100.0 * ((g(tp, t) + a * (g(tp, t - 1) - g(tp, t))) / pos.sum(-1, keepdims=True))[..., 0]


def val_f1_thr(v):
    bg, fg = v[:, BG].sum(0), v[:, CRACK].sum(0)
    fp, tp = top(bg), top(fg)
    return int(np.argmax(2 * tp / np.maximum(1, fg.sum() + tp + fp)))


def val_fpr_thr(v, target_fpr):
    bg = v[:, BG].sum(0)
    fp = top(bg)
    want = target_fpr * bg.sum()
    return int(np.clip((fp > want).sum(), 1, len(bg) - 1))


def compute_measures(s, vt_f1, vt_matched):
    bg, cr, th, cl, near = s[..., BG, :], s[..., CRACK, :], s[..., THIN, :], s[..., CENTRE, :], s[..., NEAR, :]
    tk = cr - th
    fp_m = top(bg)[..., vt_matched]
    th_m = top(th)[..., vt_matched]
    tk_m = top(tk)[..., vt_matched]
    fp_v = top(bg)[..., vt_f1]
    tp_v = top(cr)[..., vt_f1]
    return {
        'thin@0.6%fpr': at_fpr(bg, th, 0.006),
        'thick@0.6%fpr': at_fpr(bg, tk, 0.006),
        'all@0.6%fpr': at_fpr(bg, cr, 0.006),
        'centre@0.6%fpr': at_fpr(bg, cl, 0.006),
        'thin@0.2%far-fpr': at_fpr(bg - near, th, 0.002),
        'valFPR-thin': 100.0 * th_m / th.sum(-1),
        'valFPR-thick': 100.0 * tk_m / tk.sum(-1),
        'valF1-iou': 100.0 * tp_v / (cr.sum(-1) + fp_v),
    }


def main(seed=1201):
    entries = []
    for arm in ('uniform', 'hard4x', 'static4x', 'thinw'):
        d = BASE_RUNS / f'{seed}-{arm}'
        if (d / 'hist.npz').exists():
            entries.append((arm, d, 'base'))
    for arm in ('moe-spec-hard4x',):
        d = V1_RUNS / f'{seed}-{arm}'
        if (d / 'hist.npz').exists():
            entries.append(('v1-' + arm, d, 'v1'))
    for arm in ('v2-moe-uniform', 'v2-moe-thinsamp4x', 'v2-moe-w6-thinsamp4x'):
        d = V2_RUNS / f'{seed}-{arm}'
        if (d / 'hist.npz').exists():
            entries.append((arm, d, 'v2'))

    w = np.random.default_rng(20261201).multinomial(237, np.full(237, 1 / 237), DRAWS).astype(np.float64)
    base_h = np.load(BASE_RUNS / f'{seed}-uniform' / 'hist.npz')
    out_summary = {}

    for tag in ('', '_ema'):
        ref_v = base_h['val' + tag].astype(np.float64)
        ref_vt = val_f1_thr(ref_v)
        ref_val_fpr = float(top(ref_v[:, BG].sum(0))[ref_vt] / ref_v[:, BG].sum())

        point, boot = {}, {}
        for arm, d, _ in entries:
            h = np.load(d / 'hist.npz')
            t = h['test' + tag].astype(np.float64)
            v = h['val' + tag].astype(np.float64)
            vt_f1 = val_f1_thr(v)
            vt_m = val_fpr_thr(v, ref_val_fpr)
            point[arm] = compute_measures(t.sum(0), vt_f1, vt_m)
            b = [compute_measures(np.einsum('dp,pkb->dkb', w[i:i + 250], t), vt_f1, vt_m) for i in range(0, DRAWS, 250)]
            boot[arm] = {m: np.concatenate([x[m] for x in b]) for m in b[0]}

        key = 'final' + tag
        out_summary[key] = {}
        print(f'\n================ {key} (seed={seed}) ================')
        hdr = f"{'arm':22s} | {'thin@0.6':>16s} | {'thick@0.6':>16s} | {'thin@0.2far':>16s} | {'centre@0.6':>15s} | {'vF1-IoU':>7s}"
        print(hdr)
        print('-' * len(hdr))
        for arm, d, kind in entries:
            row = {}
            for m in point[arm]:
                val = float(point[arm][m])
                du = float(val - point['uniform'][m])
                dt = float(val - point['thinw'][m])
                ci_u = [float(x) for x in np.quantile(boot[arm][m] - boot['uniform'][m], [0.025, 0.975])]
                ci_t = [float(x) for x in np.quantile(boot[arm][m] - boot['thinw'][m], [0.025, 0.975])]
                row[m] = dict(val=val, delta_uni=du, ci95_uni=ci_u, delta_thinw=dt, ci95_thinw=ci_t)
            out_summary[key][arm] = row
            th, tk, tf, cl, iou = row['thin@0.6%fpr'], row['thick@0.6%fpr'], row['thin@0.2%far-fpr'], row['centre@0.6%fpr'], row['valF1-iou']
            mark = '*' if (th['ci95_uni'][0] > 0 or th['ci95_uni'][1] < 0) else ' '
            print(
                f"{arm:22s} | {th['val']:5.2f} ({th['delta_uni']:+5.2f}){mark} "
                f"| {tk['val']:5.2f} ({tk['delta_uni']:+5.2f})  "
                f"| {tf['val']:5.2f} ({tf['delta_uni']:+5.2f})  "
                f"| {cl['val']:5.2f} ({cl['delta_uni']:+5.2f}) "
                f"| {iou['val']:6.2f}"
            )
            if kind == 'v2':
                print(
                    f"  vs uniform: thin [{th['ci95_uni'][0]:+.2f},{th['ci95_uni'][1]:+.2f}] thick [{tk['ci95_uni'][0]:+.2f},{tk['ci95_uni'][1]:+.2f}] "
                    f"| vs thinw: thin {th['delta_thinw']:+.2f} [{th['ci95_thinw'][0]:+.2f},{th['ci95_thinw'][1]:+.2f}] "
                    f"thick {tk['delta_thinw']:+.2f} [{tk['ci95_thinw'][0]:+.2f},{tk['ci95_thinw'][1]:+.2f}]"
                )

    print('\n================ v2 Expert, Router & Near-FP Diagnostics (test set, final) ================')
    moe_diag = {}
    for arm, d, kind in entries:
        h = np.load(d / 'hist.npz')
        t = h['test'].astype(np.float64).sum(0)
        bg = t[BG]
        thr = int(np.clip((top(bg) > 0.006 * bg.sum()).sum(), 1, len(bg) - 1))
        near_share = 100.0 * top(t[NEAR])[thr] / max(1, top(bg)[thr])
        if kind == 'v2':
            done = json.loads((d / 'done.json').read_text())
            tr = done['test_router']
            parts = []
            ed = {}
            for ek, hk in (('Fused', 'test'), ('ExpA', 'test_expA'), ('ExpB', 'test_expB')):
                tt = h[hk].astype(np.float64).sum(0)
                rth = float(at_fpr(tt[BG], tt[THIN], 0.006))
                rtk = float(at_fpr(tt[BG], tt[CRACK] - tt[THIN], 0.006))
                ed[ek] = dict(thin=rth, thick=rtk)
                parts.append(f"{ek}(thin={rth:.2f}, thick={rtk:.2f})")
            moe_diag[arm] = dict(router=tr, near_fp_pct=float(near_share), experts=ed)
            print(f"{arm:22s} | near-2px FP={near_share:4.1f}% | gB(bg/tk/th)=({tr['p_expertB_bg']:.3f}/{tr['p_expertB_thick']:.3f}/{tr['p_expertB_thin']:.3f})")
            print(f"                       | {' | '.join(parts)}")
        else:
            print(f"{arm:22s} | near-2px FP={near_share:4.1f}%")

    out_summary['moe_v2_diagnostics'] = moe_diag
    (MOE_ROOT / 'results_moe_v2.json').write_text(json.dumps(out_summary, indent=2))
    print(f"\nSaved {MOE_ROOT / 'results_moe_v2.json'}")


if __name__ == '__main__':
    main()
