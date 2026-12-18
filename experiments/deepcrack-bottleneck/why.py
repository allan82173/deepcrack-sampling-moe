"""Why does drawing high-loss tiles more often not help? Four measurements on finished models."""
import json, re
from collections import Counter
import numpy as np, torch
from scipy import ndimage as nd
from scipy.stats import spearmanr
from train import UNet, RUNS, ROOT, N, CACHE, load
BG, CRACK, THIN, CENTRE, NEAR = range(5)
def model(name):
    m = UNet().to('mps'); m.load_state_dict(torch.load(RUNS / name / 'final.pt', map_location='mps')); return m.eval()
@torch.inference_mode()
def predict(m, x, bs=16):
    return np.concatenate([m(torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to('mps').permute(0, 3, 1, 2).float() / 255).sigmoid().cpu().numpy() for i in range(0, len(x), bs)])
def tile_loss(p, y):
    p = p.clip(1e-6, 1 - 1e-6); bce = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean((1, 2))
    dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
    return bce, dice
def anatomy(p, y, thr=.5):
    """Split errors at one threshold: misses next to a detection / misses with nothing nearby / false alarms
    touching a labelled crack / false alarms elsewhere. 'Next to' = within 2 px."""
    pred = p >= thr; out = Counter()
    for a, b in zip(pred, y):
        fn, fp = b & ~a, a & ~b
        near_pred, near_crack = nd.binary_dilation(a, iterations=2), nd.binary_dilation(b, iterations=2)
        out['miss_width'] += (fn & near_pred).sum(); out['miss_segment'] += (fn & ~near_pred).sum()
        out['alarm_width'] += (fp & near_crack).sum(); out['alarm_far'] += (fp & ~near_crack).sum(); out['crack'] += b.sum()
    return {k: int(v) for k, v in out.items()}
R = {}
X, Y, T = (np.asarray(a) for a in load('train')); Yb, Tb = Y.astype(bool), T.astype(bool); ft = np.load(CACHE / 'features.npy')
photo = np.arange(N) // 8

# 1. Same model, tiles it trained on vs tiles from photographs it never saw.
seen_l, unseen_l, seen_p, unseen_p = np.zeros(N), np.zeros(N), None, np.zeros((N, 256, 256), np.float32)
seen_thin, unseen_thin = np.zeros(N), np.zeros(N)
for fold in (0, 1):
    half = np.random.default_rng(20261201).permutation(N // 8)[fold::2]; inside = np.isin(photo, half)
    p = predict(model(f'777-uniform-fold{fold}'), X); b, d = tile_loss(p, Y)
    seen_l[inside] = (b + d)[inside]; unseen_l[~inside] = (b + d)[~inside]; unseen_p[~inside] = p[~inside]
    hit = ((p >= .5) & Tb).sum((1, 2)); seen_thin[inside] = hit[inside]; unseen_thin[~inside] = hit[~inside]
q = np.searchsorted(np.quantile(unseen_l, [.25, .5, .75]), unseen_l); nthin = Tb.sum((1, 2))
R['seen_vs_unseen'] = [dict(quartile=int(k), tiles=int((q == k).sum()), loss_unseen=float(unseen_l[q == k].mean()), loss_seen=float(seen_l[q == k].mean()),
                            thin_recall_unseen=float(unseen_thin[q == k].sum() / nthin[q == k].sum()), thin_recall_seen=float(seen_thin[q == k].sum() / nthin[q == k].sum()),
                            thin_frac=float(ft[q == k, 1].mean()), crack_area=float(ft[q == k, 0].mean())) for k in range(4)]
R['rank_corr_seen_unseen'] = float(spearmanr(seen_l, unseen_l)[0])
R['train_total'] = dict(loss_seen=float(seen_l.mean()), loss_unseen=float(unseen_l.mean()))

# 2. What the errors on never-seen tiles consist of, hardest quarter vs the rest.
R['anatomy_unseen_hardest_quarter'] = anatomy(unseen_p[q == 3], Yb[q == 3]); R['anatomy_unseen_rest'] = anatomy(unseen_p[q < 3], Yb[q < 3])

# 3. Did the extra draws lower the loss of the hard training tiles, and did that carry over?
bank = np.load(RUNS / '1201-uniform' / 'bank.npy'); hq = np.searchsorted(np.quantile(bank, [.25, .5, .75]), bank)
pu = None; R['train_fit_by_arm'] = {}
for arm in ('uniform', 'hard4x', 'hard16x'):
    p = predict(model(f'1201-{arm}'), X); b, d = tile_loss(p, Y)
    R['train_fit_by_arm'][arm] = dict(loss_by_uniform_loss_quartile=[float((b + d)[hq == k].mean()) for k in range(4)],
                                      thin_recall_at_half=float(((p >= .5) & Tb).sum() / Tb.sum()), mean_pred_bg=float(p[~Yb].mean()))
def at_fpr(h, k, target=.006):
    bg, pos = h[:, BG].sum(0)[::-1].cumsum(), h[:, k].sum(0)[::-1].cumsum()
    return float(100 * np.interp(target * bg[-1], bg, pos) / pos[-1])
R['held_out_by_arm'] = {}
for arm in ('uniform', 'hard4x', 'hard16x'):
    h = np.load(RUNS / f'1201-{arm}' / 'hist.npz')
    R['held_out_by_arm'][arm] = dict(val_thin=at_fpr(h['val'], THIN), test_thin=at_fpr(h['test'], THIN), val_all=at_fpr(h['val'], CRACK), test_all=at_fpr(h['test'], CRACK))

# 4. Where the test misses are: by photograph and by photo source (filename family).
h = np.load(RUNS / '1201-uniform' / 'hist.npz')['test']; bg = h[:, BG].sum(0)[::-1].cumsum()
t = 2048 - int(np.searchsorted(bg, .006 * bg[-1]))             # global threshold bin at 0.6 % false alarms
hit, tot, fa, nbg = h[:, THIN, t:].sum(1), h[:, THIN].sum(1), h[:, BG, t:].sum(1), h[:, BG].sum(1)
man = json.loads((ROOT / 'manifest.json').read_text())['files']
fam = lambda n: re.match(r'[A-Za-z]*\d{0,3}', n.split('/')[-1]).group(0)[:5] if not n.split('/')[-1][0].isdigit() else n.split('/')[-1][:3]
tr, te = Counter(map(fam, man['train'])), np.array(list(map(fam, man['test'])))
R['test_by_family'] = [dict(family=f, test_photos=int((te == f).sum()), train_photos=tr.get(f, 0), thin_recall=float(100 * hit[te == f].sum() / max(tot[te == f].sum(), 1)),
                            share_of_thin_misses=float(100 * (tot - hit)[te == f].sum() / (tot - hit).sum()), share_of_false_alarms=float(100 * fa[te == f].sum() / fa.sum())) for f in sorted(set(te), key=lambda f: -(te == f).sum())]
rec = hit / np.maximum(tot, 1); has = tot > 200; miss = tot - hit; order = np.argsort(-miss)
R['test_concentration'] = dict(photos=int(has.sum()), recall_quantiles=[float(x) for x in np.quantile(rec[has], [.1, .25, .5, .75, .9])],
                               share_of_misses_from_worst_10pct_photos=float(miss[order[:24]].sum() / miss.sum()),
                               share_of_false_alarms_from_worst_10pct=float(np.sort(fa)[::-1][:24].sum() / fa.sum()))
Xt, Yt, _ = (np.asarray(a) for a in load('test')); R['anatomy_test'] = anatomy(predict(model('1201-uniform'), Xt, 4), Yt.astype(bool), (t + .5) / 2047)
(ROOT / 'why.json').write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
