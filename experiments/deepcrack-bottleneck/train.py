"""One 60-epoch DeepCrack run for one arm. Shared recipe = team standard (width-16 U-Net,
BCE+Dice per tile, AdamW 1e-3, 100-step warmup + cosine, batch 16, 135 updates/epoch).
Each arm changes exactly one thing relative to `uniform` (see ARMS)."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
CACHE = Path.home() / '.cache/deepcrack-study/cache'
RUNS = ROOT / 'runs'
N, BS, EPOCHS, LOSS_SCALE, BINS = 2160, 16, 60, 128, 2048
COORDS = [(y, x) for y in (0, 128) for x in (0, 96, 192, 288)]

# sampler: None = one pass over every tile per epoch.
# ('loss'|'thin'|'rho', F) = after epoch 1, expected draws per tile proportional to F**rank,
# rank in [0,1] by the named score; systematic resampling, so F=1 is exactly a permutation.
ARMS = {
    'uniform':   dict(),
    'hard4x':    dict(sampler=('loss', 4)),
    'hard16x':   dict(sampler=('loss', 16)),
    'hard4x-u7': dict(sampler=('loss', 4), uniform_last=7),
    'static4x':  dict(sampler=('thin', 4)),
    'rho4x':     dict(sampler=('rho', 4)),
    'thinw':     dict(thin_weight=4.0),
    'aug':       dict(aug=True),
    'wide':      dict(width=32),
}


class Block(nn.Sequential):
    def __init__(self, inc, ch):
        super().__init__(nn.Conv2d(inc, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
                         nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        c = [w, 2 * w, 4 * w, 8 * w, 16 * w]
        self.enc = nn.ModuleList(Block(a, b) for a, b in zip([3] + c[:-1], c))
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, a // 2, 2, stride=2) for a in c[:0:-1])
        self.dec = nn.ModuleList(Block(a, a // 2) for a in c[:0:-1])
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc[:-1]:
            x = enc(x); skips.append(x); x = F.max_pool2d(x, 2)
        x = self.enc[-1](x)
        for t, block, skip in zip(self.up, self.dec, reversed(skips)):
            x = block(torch.cat([t(x), skip], 1))
        return self.out(x)[:, 0]


def dump(path, obj):
    tmp = path.with_suffix('.part'); tmp.write_text(json.dumps(obj)); os.replace(tmp, path)


def rng(seed, epoch, key):
    return np.random.default_rng([seed, epoch, key])


def load(part, keys=('x', 'y', 'thin')):
    return [np.load(CACHE / f'{part}-{k}.npy', mmap_mode='r') for k in keys]


def systematic(weights, n, rr):
    """n draws with expected count n*w/sum(w) and minimal variance (counts differ from it by <1)."""
    order = rr.permutation(len(weights))
    c = np.cumsum(weights[order]) * (n / weights.sum())
    picks = np.searchsorted(c, rr.random() + np.arange(n), side='right').clip(max=len(weights) - 1)
    return rr.permutation(order[picks])


def tile_scores(kind, bank, thin_frac, irreducible, rr):
    s = dict(loss=bank, thin=thin_frac, rho=None if irreducible is None else bank - irreducible)[kind]
    order = np.lexsort((rr.random(len(s)), s))            # random tie-break
    rank = np.empty(len(s)); rank[order] = np.linspace(0, 1, len(s))
    return rank


@torch.no_grad()
def augment_views(full_x, full_y, photos, rr):
    """Random similarity crops from the whole photograph: zoom 0.75-1.5, any rotation, any
    position, reflection padding; then gamma and per-channel gain. Replaces the 8 fixed tiles."""
    b = len(photos); H, W = full_x.shape[1:3]
    ang = rr.uniform(0, 2 * np.pi, b); zoom = np.exp(rr.uniform(np.log(.75), np.log(1.5), b))
    cx = rr.uniform(64, W - 64, b); cy = rr.uniform(64, H - 64, b)
    half = 128 / zoom                                     # source half-extent in pixels
    cos, sin = np.cos(ang) * half, np.sin(ang) * half
    theta = np.zeros((b, 2, 3), np.float32)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos / (W / 2), -sin / (W / 2), cx / (W / 2) - 1
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin / (H / 2), cos / (H / 2), cy / (H / 2) - 1
    grid = F.affine_grid(torch.from_numpy(theta).to('mps'), (b, 4, 256, 256), align_corners=False)
    src = torch.cat([full_x[photos].permute(0, 3, 1, 2).float() / 255, full_y[photos][:, None].float()], 1)
    out = F.grid_sample(src, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
    x, y = out[:, :3], (out[:, 3] > .5).float()
    gamma = torch.tensor(np.exp(rr.uniform(np.log(.7), np.log(1.4), (b, 1, 1, 1))), dtype=torch.float32, device='mps')
    gain = torch.tensor(rr.uniform(.9, 1.1, (b, 3, 1, 1)), dtype=torch.float32, device='mps')
    return (x.clamp(1e-4, 1) ** gamma * gain).clamp(0, 1), y


def tile_loss(z, y, weight=None):
    p = z.sigmoid()
    bce = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    if weight is not None: bce = bce * weight
    return bce.mean((1, 2)) + 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)


@torch.inference_mode()
def histograms(m, part):
    """Per photograph: prediction histograms for background, crack, thin crack (pixel definition),
    thin centreline (team definition) and background within 2 px of a labelled crack."""
    x, y, thin, cl, near = load(part, ('x', 'y', 'thin', 'centre', 'near'))
    m.eval(); hist = np.zeros((len(x), 5, BINS), np.int64)
    for i in range(0, len(x), 4):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 4])).to('mps').permute(0, 3, 1, 2).float() / 255
        with torch.autocast('mps', dtype=torch.float16): z = m(xb)
        q = (z.float().sigmoid() * (BINS - 1)).round().int().cpu().numpy()
        for k in range(len(q)):
            j = i + k; yy = y[j].astype(bool)
            for l, a in enumerate([~yy, yy, thin[j].astype(bool), cl[j].astype(bool), near[j].astype(bool)]):
                hist[j, l] = np.bincount(q[k][a], minlength=BINS)
    m.train()
    return hist


def val_summary(hist):
    bg, fg, thin = hist[:, :3].sum(0)
    fp, tp, tt = (a[::-1].cumsum()[::-1] for a in (bg, fg, thin))
    t = int(np.argmax(2 * tp / np.maximum(1, fg.sum() + tp + fp)))
    return dict(threshold=t, iou=float(tp[t] / (fg.sum() + fp[t])), thin_recall=float(tt[t] / thin.sum()),
                fpr=float(fp[t] / bg.sum()))


def run(seed, arm, fold, epochs):
    cfg = ARMS[arm]; width = cfg.get('width', 16)
    name = f'{seed}-{arm}' + (f'-fold{fold}' if fold is not None else '')
    folder = RUNS / name; folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'done.json').exists(): return
    torch.manual_seed(seed)
    m = UNet(width).to('mps')
    if width == 16: assert sum(p.numel() for p in m.parameters()) == 1942577
    opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.0001)
    ema = {k: v.detach().clone() for k, v in m.state_dict().items() if v.dtype.is_floating_point}
    X, Y, T = (torch.from_numpy(np.ascontiguousarray(a)).to('mps') for a in load('train'))
    ft = np.load(CACHE / 'features.npy')
    ids_all = np.arange(N)
    if fold is not None:                                   # half the photographs, for cross-fitting
        half = np.random.default_rng(20261201).permutation(N // 8)[fold::2]
        ids_all = np.flatnonzero(np.isin(np.arange(N) // 8, half))
    n = len(ids_all); steps_per_epoch = n // BS; total = epochs * steps_per_epoch
    irreducible = np.load(ROOT / 'irreducible.npy') if cfg.get('sampler', ('', 0))[0] == 'rho' else None
    if cfg.get('aug'):
        full_x = torch.zeros((N // 8, 384, 544, 3), dtype=torch.uint8, device='mps')
        full_y = torch.zeros((N // 8, 384, 544), dtype=torch.uint8, device='mps')
        for k, (i, j) in enumerate(COORDS):
            full_x[:, i:i + 256, j:j + 256] = X[k::8]; full_y[:, i:i + 256, j:j + 256] = Y[k::8]
    bank = np.zeros(N); start = 1; state = folder / 'latest.pt'
    if state.exists():
        ck = torch.load(state, map_location='mps', weights_only=False)
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); ema = ck['ema']; bank = ck['bank']; start = ck['epoch'] + 1
    for ep in range(start, epochs + 1):
        begin = time.perf_counter(); rr = rng(seed, ep, 9); ids = ids_all[rr.permutation(n)]
        sampler = cfg.get('sampler')
        if sampler and ep > 1 and ep <= epochs - cfg.get('uniform_last', 0):
            rank = tile_scores(sampler[0], bank, ft[:, 1], irreducible, rr)
            ids = systematic(sampler[1] ** rank, N, rr)
        ra = rng(seed, ep, 77); torch.manual_seed(seed * 100 + ep); observed = []
        for k in range(steps_per_epoch):
            key = ids[k * BS:(k + 1) * BS]; kt = torch.from_numpy(key).to('mps')
            if cfg.get('aug'):
                x, y = augment_views(full_x, full_y, kt // 8, ra)
            else:
                x = X[kt].permute(0, 3, 1, 2).contiguous().float() / 255; y = Y[kt].float()
            t = T[kt].float() if cfg.get('thin_weight') else y
            if ra.random() < .5: x, y, t = x.flip([-1]), y.flip([-1]), t.flip([-1])
            if ra.random() < .5: x, y, t = x.flip([-2]), y.flip([-2]), t.flip([-2])
            noise = torch.tensor(ra.uniform(-1, 1, (BS, 1, 1, 1)).astype('float32') * .5, device='mps')
            x = (x * (1 + .2 * noise) + .08 * noise).clamp(0, 1)
            weight = None
            if cfg.get('thin_weight'):                    # thin crack pixels and everything within 3 px
                weight = 1 + (cfg['thin_weight'] - 1) * F.max_pool2d(t[:, None], 7, 1, 3)[:, 0]
            step = (ep - 1) * steps_per_epoch + k + 1
            opt.param_groups[0]['lr'] = .001 * min(1, step / 100) * (.5 + .5 * math.cos(math.pi * max(step - 100, 0) / (total - 100)))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('mps', dtype=torch.float16): z = m(x)
            val = tile_loss(z.float(), y, weight)
            (val.mean() * LOSS_SCALE).backward()
            torch._foreach_mul_([p.grad for p in m.parameters()], 1 / LOSS_SCALE)
            opt.step()
            if step % 5 == 0:                             # weight average, ~1000-update horizon
                with torch.no_grad():
                    for name_, v in m.state_dict().items():
                        if name_ in ema: ema[name_].lerp_(v, .005 if step > steps_per_epoch else 1.0)
            observed.append(val.detach())
        losses = torch.cat(observed).cpu().numpy()
        if not np.isfinite(losses).all(): raise FloatingPointError('training loss')
        used = ids[:steps_per_epoch * BS]
        seen, inv = np.unique(used, return_inverse=True)
        bank[seen] = np.bincount(inv, weights=losses) / np.bincount(inv)
        info = dict(epoch=ep, loss=float(losses.mean()), seconds=time.perf_counter() - begin, unique=int(len(seen)),
                    max_repeat=int(np.bincount(inv).max()), thin_frac_drawn=float(ft[used, 1].mean()),
                    crack_area_drawn=float(ft[used, 0].mean()))
        if ep == 1 or ep % 5 == 0: info['validation'] = val_summary(histograms(m, 'val'))
        dump(folder / f'log-{ep:02d}.json', info)
        ck = dict(model=m.state_dict(), opt=opt.state_dict(), ema=ema, bank=bank, epoch=ep)
        tmp = state.with_suffix('.part'); torch.save(ck, tmp); os.replace(tmp, state)
        if ep == 1 or ep % 5 == 0:
            print(name, ep, round(info['loss'], 4), {k: round(v, 4) for k, v in info['validation'].items()},
                  info['unique'], round(info['seconds'], 1), flush=True)
    torch.save(m.state_dict(), folder / 'final.pt'); np.save(folder / 'bank.npy', bank)
    if fold is None:
        out = dict(val=histograms(m, 'val'), test=histograms(m, 'test'))
        e = UNet(width).to('mps'); sd = m.state_dict(); sd.update(ema); e.load_state_dict(sd)
        out.update(val_ema=histograms(e, 'val'), test_ema=histograms(e, 'test'))
        np.savez_compressed(folder / 'hist.npz', **out)
        torch.save(sd, folder / 'final-ema.pt')
    state.unlink(); dump(folder / 'done.json', dict(arm=arm, seed=seed, epochs=epochs))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--arm', required=True, choices=list(ARMS))
    ap.add_argument('--fold', type=int); ap.add_argument('--epochs', type=int, default=EPOCHS)
    a = ap.parse_args()
    assert torch.backends.mps.is_available(); torch.set_num_threads(2)
    run(a.seed, a.arm, a.fold, a.epochs)
