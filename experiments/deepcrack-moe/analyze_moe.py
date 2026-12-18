"""Apples-to-apples paired comparison of MoE arms against saved deepcrack-bottleneck baselines
on seed 1201 (4,000-draw photo-bootstrap 95% CI, test @ 0.6% FPR + val-FPR matched + thick/thin
breakdown + Expert A/B vs Fused + spatial router diagnostics)."""
import json
from pathlib import Path
import numpy as np

MOE_ROOT = Path(__file__).resolve().parent
MOE_RUNS = MOE_ROOT / 'runs'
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
    bg = s[..., BG, :]
    cr = s[..., CRACK, :]
    th = s[..., THIN, :]
    tk = cr - th
    cl = s[..., CENTRE, :]
    near = s[..., NEAR, :]

    # Val-matched threshold recall (matching Part 3 protocol)
    fp_m = top(bg)[..., vt_matched]
    tp_m = top(cr)[..., vt_matched]
    th_m = top(th)[..., vt_matched]
    tk_m = top(tk)[..., vt_matched]

    # Val-F1 threshold IoU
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
        'valFPR-testFPR': 100.0 * fp_m / bg.sum(-1),
        'valF1-iou': 100.0 * tp_v / (cr.sum(-1) + fp_v),
    }


def main(seed=1201):
    # Collect finished runs from both bottleneck baselines and MoE runs
    entries = []
    for arm in ('uniform', 'hard4x', 'hard16x', 'rho4x', 'static4x', 'thinw'):
        d = BASE_RUNS / f'{seed}-{arm}'
        if (d / 'hist.npz').exists():
            entries.append((arm, d, False))
    for arm in ('moe-uniform', 'moe-hard4x', 'moe-spec-hard4x'):
        d = MOE_RUNS / f'{seed}-{arm}'
        if (d / 'hist.npz').exists():
            entries.append((arm, d, True))

    w = np.random.default_rng(20261201).multinomial(237, np.full(237, 1 / 237), DRAWS).astype(np.float64)

    # Reference baseline validation FPR (uniform val F1 threshold)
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
        print(f'\n================ {key} (seed={seed}, ref_val_fpr={ref_val_fpr*100:.3f}%) ================')
        hdr = f"{'arm':18s} | {'thin@0.6':>16s} | {'thick@0.6':>16s} | {'all@0.6':>15s} | {'valFPR thin/thick':>19s} | {'vF1-IoU':>7s}"
        print(hdr)
        print('-' * len(hdr))
        for arm, d, is_moe in entries:
            row = {}
            for m in point[arm]:
                val = float(point[arm][m])
                delta = float(val - point['uniform'][m])
                bd = boot[arm][m] - boot['uniform'][m]
                ci = [float(x) for x in np.quantile(bd, [0.025, 0.975])]
                row[m] = dict(val=val, delta=delta, ci95=ci)
            out_summary[key][arm] = row
            th = row['thin@0.6%fpr']
            tk = row['thick@0.6%fpr']
            al = row['all@0.6%fpr']
            vt = row['valFPR-thin']
            vk = row['valFPR-thick']
            iou = row['valF1-iou']
            mark = '*' if (th['ci95'][0] > 0 or th['ci95'][1] < 0) else ' '
            print(
                f"{arm:18s} | {th['val']:5.2f} ({th['delta']:+5.2f}){mark} "
                f"| {tk['val']:5.2f} ({tk['delta']:+5.2f})  "
                f"| {al['val']:5.2f} ({al['delta']:+5.2f}) "
                f"| {vt['val']:5.2f}({vt['delta']:+5.2f})/{vk['val']:5.2f}({vk['delta']:+5.2f}) "
                f"| {iou['val']:6.2f}"
            )
            if is_moe:
                print(
                    f"  -> 95% CI vs uniform: thin@0.6 [{th['ci95'][0]:+.2f}, {th['ci95'][1]:+.2f}]  "
                    f"thick@0.6 [{tk['ci95'][0]:+.2f}, {tk['ci95'][1]:+.2f}]  "
                    f"all@0.6 [{al['ci95'][0]:+.2f}, {al['ci95'][1]:+.2f}]"
                )

    # Expert A vs Expert B vs Fused + Router specialization diagnostics for MoE arms
    print('\n================ MoE Expert & Router Diagnostics (test set, final) ================')
    moe_diag = {}
    for arm, d, is_moe in entries:
        if not is_moe:
            continue
        done = json.loads((d / 'done.json').read_text())
        h = np.load(d / 'hist.npz')
        tr = done['test_router']
        diag = {'router': tr, 'experts': {}}
        parts = []
        for ek, hkey in (('Fused', 'test'), ('ExpertA', 'test_expA'), ('ExpertB', 'test_expB')):
            t = h[hkey].astype(np.float64).sum(0)
            th_r = float(at_fpr(t[BG], t[THIN], 0.006))
            tk_r = float(at_fpr(t[BG], t[CRACK] - t[THIN], 0.006))
            al_r = float(at_fpr(t[BG], t[CRACK], 0.006))
            diag['experts'][ek] = dict(thin=th_r, thick=tk_r, all=al_r)
            parts.append(f"{ek}(thin={th_r:.2f}, thick={tk_r:.2f})")
        moe_diag[arm] = diag
        print(f"{arm:18s} | gB(bg/thick/thin)=({tr['p_expertB_bg']:.3f}/{tr['p_expertB_thick']:.3f}/{tr['p_expertB_thin']:.3f})")
        print(f"                   | {' | '.join(parts)}")

    out_summary['moe_diagnostics'] = moe_diag
    (MOE_ROOT / 'results_moe.json').write_text(json.dumps(out_summary, indent=2))
    print(f"\nSaved {MOE_ROOT / 'results_moe.json'}")


if __name__ == '__main__':
    main()
