"""First-principles redesigned MoE + Data Sampling (v2) addressing all 4 measured root causes:
  1. Remove collapsed 16x16 bottleneck MoE (-885K wasted params -> lean 1.98M, +2% vs UNet 1.94M)
     and place 2-Expert Spatial MoE at high-res dec2 (128x128) + dec3 (256x256) where 1-3px cracks live.
  2. Fix blurry 2px halo FP (66.3% near-FP in v1): weight the FULL 3px dilated ring around thin cracks
     (both y=1 thin pixels and y=0 border pixels) with unnormalized BCE scale matching thinw.
  3. Fix Expert B gradient starvation: use role-consistent 3px-ring weighting in L_fused + full Expert B
     specialist loss while keeping Expert A strictly unweighted on thick/bg.
  4. Fix outlier-biased hard4x sampling: score ONLY thin-crack-bearing tiles by their thin-ring loss
     (zero-crack text/shadow outlier tiles never oversampled) + importance-weight Expert A by 1/p_i
     so Expert A stays mathematically unbiased while Expert B gets focused hard thin-crack updates.
"""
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
RUNS = ROOT / 'runs_v2'
N, BS, EPOCHS, LOSS_SCALE, BINS = 2160, 16, 60, 128, 2048

ARMS = {
    'v2-moe-uniform':        dict(sampler=None,             thin_w=4.0, aux_w=0.30, gate_w=0.15),
    'v2-moe-thinsamp4x':     dict(sampler=('thin_loss', 4), thin_w=4.0, aux_w=0.30, gate_w=0.15),
    'v2-moe-w6-thinsamp4x':  dict(sampler=('thin_loss', 4), thin_w=6.0, aux_w=0.30, gate_w=0.15),
}


class Block(nn.Sequential):
    def __init__(self, inc, ch):
        super().__init__(
            nn.Conv2d(inc, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
        )


class HighResMoEUNet(nn.Module):
    """Lean High-Resolution Spatial MoE U-Net (~1.98M params, +2.0% over baseline UNet 1.94M).
    Shared: full encoder (enc0..4: 3->16->32->64->128->256) + dec0 (256->128) + dec1 (128->64).
    MoE Split at high-res localization stages (128x128 & 256x256, where 1-3px thin cracks live):
      - Expert A (Thick/General Anchor): dec2_A (64->32) -> up3_A -> dec3_A (32->16) -> out_A
      - Expert B (Thin-Crack Specialist): dec2_B (64->32) -> up3_B -> dec3_B (32->16) -> out_B
      - Spatial Router: operates on high-res skip0 + Expert A/B pre-logit features -> pixel gate (gA, gB)."""

    def __init__(self, w=16):
        super().__init__()
        c = [w, 2 * w, 4 * w, 8 * w, 16 * w]  # [16, 32, 64, 128, 256]
        # Exact baseline encoder (5 blocks)
        self.enc = nn.ModuleList(Block(a, b) for a, b in zip([3] + c[:-1], c))
        # Shared low/mid-res decoder: dec0 (32x32, 256->128) and dec1 (64x64, 128->64)
        self.up0 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)
        self.dec0 = Block(c[4], c[3])
        self.up1 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.dec1 = Block(c[3], c[2])

        # Shared upsample into 128x128 high-res entry
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)

        # Two parallel high-resolution experts (128x128 -> 256x256 -> 1)
        self.experts = nn.ModuleList([
            nn.ModuleDict(dict(
                dec2=Block(c[2], c[1]),                         # 64 -> 32 at 128x128
                up3=nn.ConvTranspose2d(c[1], c[0], 2, stride=2),
                dec3=Block(c[1], c[0]),                         # 32 -> 16 at 256x256
                out=nn.Conv2d(c[0], 1, 1),
            ))
            for _ in range(2)
        ])

        # High-resolution pixel-wise spatial router (sees fine edge skip0 + both experts' 256x256 features)
        self.router = nn.Sequential(
            nn.Conv2d(3 * c[0], c[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(c[0]),
            nn.ReLU(),
            nn.Conv2d(c[0], 2, 1),
        )

    def expert_inputs(self, x, skip):
        h128 = torch.cat([self.up2(x), skip], 1)
        return (h128, h128)

    def forward(self, x, return_aux=False):
        skips = []
        for enc in self.enc[:-1]:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.enc[-1](x)

        x = self.dec0(torch.cat([self.up0(x), skips[3]], 1))
        x = self.dec1(torch.cat([self.up1(x), skips[2]], 1))
        inputs = self.expert_inputs(x, skips[1])

        feats, logits = [], []
        for exp, h128 in zip(self.experts, inputs):
            h = exp['dec2'](h128)
            h = exp['dec3'](torch.cat([exp['up3'](h), skips[0]], 1))  # (B, 16, 256, 256)
            feats.append(h)
            logits.append(exp['out'](h)[:, 0])  # (B, 256, 256)

        gate_logits = self.router(torch.cat([skips[0], feats[0], feats[1]], 1))
        gates = F.softmax(gate_logits, dim=1)
        fused = gates[:, 0] * logits[0] + gates[:, 1] * logits[1]

        if return_aux:
            return fused, logits[0], logits[1], gates, gate_logits
        return fused


def dump(path, obj):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def rng(seed, epoch, key):
    return np.random.default_rng([seed, epoch, key])


def load(part, keys=('x', 'y', 'thin')):
    return [np.load(CACHE / f'{part}-{k}.npy', mmap_mode='r') for k in keys]


def systematic_with_probs(weights, n, rr):
    """Returns drawn tile indices AND normalized draw probabilities p_i (mean(p_i * N) = 1)."""
    probs = weights / weights.sum()
    order = rr.permutation(len(weights))
    c = np.cumsum(probs[order]) * n
    picks = np.searchsorted(c, rr.random() + np.arange(n), side='right').clip(max=len(weights) - 1)
    drawn = rr.permutation(order[picks])
    # Importance weight for unbiased expectation under uniform: 1 / (N * p_i)
    imp_w = 1.0 / np.maximum(n * probs, 1e-6)
    return drawn, imp_w.astype(np.float32)


def thin_ring_loss(z, y, ring_weight=None):
    """Exact match to deepcrack-bottleneck/train.py tile_loss: unnormalized weighted BCE mean + Dice."""
    p = z.sigmoid()
    bce = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    if ring_weight is not None:
        bce = bce * ring_weight
    dice = 1.0 - (2.0 * (p * y).sum((1, 2)) + 1.0) / (p.sum((1, 2)) + y.sum((1, 2)) + 1.0)
    return bce.mean((1, 2)) + dice


def dilate3(t):
    """3-pixel neighborhood around thin cracks (7x7 max pool) — exact match to thinw."""
    return F.max_pool2d(t[:, None], 7, 1, 3)[:, 0]


@torch.inference_mode()
def histograms_and_router(m, part):
    x, y, thin, cl, near = load(part, ('x', 'y', 'thin', 'centre', 'near'))
    m.eval()
    hist = np.zeros((len(x), 5, BINS), np.int64)
    hist_a = np.zeros((len(x), 5, BINS), np.int64)
    hist_b = np.zeros((len(x), 5, BINS), np.int64)
    g_sum = np.zeros(3, np.float64)
    g_cnt = np.zeros(3, np.int64)

    for i in range(0, len(x), 4):
        xb = torch.from_numpy(np.array(x[i:i + 4], copy=True)).to('mps').permute(0, 3, 1, 2).float() / 255
        with torch.autocast('mps', dtype=torch.float16):
            zf, za, zb, gates, _ = m(xb, return_aux=True)
        qf = (zf.float().sigmoid() * (BINS - 1)).round().int().cpu().numpy()
        qa = (za.float().sigmoid() * (BINS - 1)).round().int().cpu().numpy()
        qb = (zb.float().sigmoid() * (BINS - 1)).round().int().cpu().numpy()
        gb = gates[:, 1].float().cpu().numpy()
        for k in range(len(qf)):
            j = i + k
            yy = y[j].astype(bool)
            th = thin[j].astype(bool)
            tk = yy & (~th)
            masks = [~yy, yy, th, cl[j].astype(bool), near[j].astype(bool)]
            for l, a in enumerate(masks):
                hist[j, l] = np.bincount(qf[k][a], minlength=BINS)
                hist_a[j, l] = np.bincount(qa[k][a], minlength=BINS)
                hist_b[j, l] = np.bincount(qb[k][a], minlength=BINS)
            for idx, msk in enumerate((~yy, tk, th)):
                if msk.any():
                    g_sum[idx] += gb[k][msk].sum()
                    g_cnt[idx] += int(msk.sum())
    m.train()
    return hist, hist_a, hist_b, {
        'p_expertB_bg': float(g_sum[0] / max(1, g_cnt[0])),
        'p_expertB_thick': float(g_sum[1] / max(1, g_cnt[1])),
        'p_expertB_thin': float(g_sum[2] / max(1, g_cnt[2])),
    }


def val_summary(hist):
    bg, fg, thin = hist[:, :3].sum(0)
    fp, tp, tt = (a[::-1].cumsum()[::-1] for a in (bg, fg, thin))
    t = int(np.argmax(2 * tp / np.maximum(1, fg.sum() + tp + fp)))
    tk = fg - thin
    tk_tp = tp - tt
    return dict(
        threshold=t,
        iou=float(tp[t] / (fg.sum() + fp[t])),
        thin_recall=float(tt[t] / thin.sum()),
        thick_recall=float(tk_tp[t] / tk.sum()),
        fpr=float(fp[t] / bg.sum()),
    )


def run(seed, arm, epochs, *, model_cls=HighResMoEUNet, validation_only=False, budget_step=None):
    cfg = ARMS[arm]
    name = f'{seed}-{arm}'
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'done.json').exists():
        print(f'[skip] {name} already done', flush=True)
        return

    torch.manual_seed(seed)
    m = model_cls(16).to('mps')
    n_params = sum(p.numel() for p in m.parameters())
    print(f'[start] {name} | params={n_params:,} (+{(n_params/1942577 - 1)*100:.1f}% vs UNet) | epochs={epochs}', flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    ema = {k: v.detach().clone() for k, v in m.state_dict().items() if v.dtype.is_floating_point}
    X, Y, T = (torch.from_numpy(np.array(a, copy=True)).to('mps') for a in load('train'))
    ft = np.load(CACHE / 'features.npy')
    has_thin = (T.sum((1, 2)) > 0).cpu().numpy()  # mask: tiles that ACTUALLY contain thin cracks (exclude zero-crack outliers!)
    ids_all = np.arange(N)
    steps_per_epoch = N // BS
    total = epochs * steps_per_epoch

    # Thin-region loss bank for crack-aware sampling
    thin_bank = np.zeros(N, dtype=np.float64)
    start = 1
    state = folder / 'latest.pt'
    if state.exists():
        ck = torch.load(state, map_location='mps', weights_only=False)
        m.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        ema = ck['ema']
        thin_bank = ck['thin_bank']
        start = ck['epoch'] + 1
        print(f'[resume] {name} from epoch {start}', flush=True)

    for ep in range(start, epochs + 1):
        begin = time.perf_counter()
        rr = rng(seed, ep, 9)
        ids = ids_all[rr.permutation(N)]
        imp_w_all = np.ones(N, dtype=np.float32)

        sampler = cfg.get('sampler')
        if sampler and ep > 1:
            # Rank ONLY thin-crack-bearing tiles by their thin-ring loss;
            # zero-crack tiles (text/shadow/bag outliers) get rank=0 so they are NEVER oversampled!
            F_factor = sampler[1]
            rank = np.zeros(N, dtype=np.float64)
            thin_idx = np.flatnonzero(has_thin)
            scores = thin_bank[thin_idx]
            order = np.lexsort((rr.random(len(scores)), scores))
            r_sub = np.empty(len(scores), dtype=np.float64)
            r_sub[order] = np.linspace(0.0, 1.0, len(scores))
            rank[thin_idx] = r_sub
            weights = F_factor ** rank
            ids, imp_w_all = systematic_with_probs(weights, N, rr)

        ra = rng(seed, ep, 77)
        torch.manual_seed(seed * 100 + ep)
        observed_fused = []
        observed_thin = []

        for k in range(steps_per_epoch):
            key = ids[k * BS:(k + 1) * BS]
            kt = torch.from_numpy(key).to('mps')
            iw = torch.from_numpy(imp_w_all[key]).to('mps')  # (BS,) unbiased weight for Expert A!

            x = X[kt].permute(0, 3, 1, 2).contiguous().float() / 255
            y = Y[kt].float()
            t = T[kt].float()

            if ra.random() < 0.5:
                x, y, t = x.flip([-1]), y.flip([-1]), t.flip([-1])
            if ra.random() < 0.5:
                x, y, t = x.flip([-2]), y.flip([-2]), t.flip([-2])
            noise = torch.tensor(ra.uniform(-1, 1, (BS, 1, 1, 1)).astype('float32') * 0.5, device='mps')
            x = (x * (1 + 0.2 * noise) + 0.08 * noise).clamp(0, 1)

            # 3px dilated thin-crack ring: includes BOTH thin crack (y=1) AND sharp 3px border (y=0)
            ring = dilate3(t)  # (BS, 256, 256) in {0, 1}
            w_ring = 1.0 + (cfg['thin_w'] - 1.0) * ring

            step = (ep - 1) * steps_per_epoch + k + 1
            opt.param_groups[0]['lr'] = 0.001 * min(1, step / 100) * (
                0.5 + 0.5 * math.cos(math.pi * max(step - 100, 0) / max(1, total - 100))
            )
            opt.zero_grad(set_to_none=True)

            with torch.autocast('mps', dtype=torch.float16):
                zf, za, zb, gates, gate_logits = m(x, return_aux=True)

            zf, za, zb = zf.float(), za.float(), zb.float()
            gate_logits = gate_logits.float()

            # 1) Primary fused loss: full sharp 3px-ring weighting (NO starvation, NO blurry halo!)
            val_fused = thin_ring_loss(zf, y, ring_weight=w_ring)
            loss = val_fused.mean()

            # 2) Role-isolated auxiliary losses:
            #    - Expert A: strictly UNWEIGHTED BCE+Dice, importance-weighted by 1/(N*p_i) so sampling
            #      keeps Expert A mathematically unbiased for thick cracks & clean background!
            val_a = thin_ring_loss(za, y, ring_weight=None)
            loss_a = (val_a * iw).sum() / iw.sum().clamp_min(1e-6)
            #    - Expert B: FULL sharp 3px-ring weighted BCE+Dice, receiving full oversampled focus!
            val_b = thin_ring_loss(zb, y, ring_weight=w_ring)
            loss_b = val_b.mean()
            loss = loss + cfg['aux_w'] * (0.5 * loss_a + 0.5 * loss_b)

            # 3) Calibrated spatial router supervision:
            #    Route thin crack + 3px sharp border (ring=1) -> Expert B (1)
            #    Route thick crack interior & far background (ring=0) -> Expert A (0)
            target_exp = (ring > 0.5).long()
            ce = F.cross_entropy(gate_logits, target_exp, reduction='none')
            thick_only = (y > 0.5) & (ring <= 0.5)
            w_gate = torch.full_like(y, 0.25)
            w_gate = torch.where(thick_only, torch.tensor(2.5, device='mps'), w_gate)
            w_gate = torch.where(ring > 0.5, torch.tensor(4.0, device='mps'), w_gate)
            gate_sup = (ce * w_gate).sum() / w_gate.sum().clamp_min(1.0)
            loss = loss + cfg['gate_w'] * gate_sup

            (loss * LOSS_SCALE).backward()
            torch._foreach_mul_([p.grad for p in m.parameters() if p.grad is not None], 1 / LOSS_SCALE)
            opt.step()
            if step == budget_step:
                torch.save(dict(step=step, model=m.state_dict()), folder / 'matched.pt')

            if step % 5 == 0:
                with torch.no_grad():
                    for name_, v in m.state_dict().items():
                        if name_ in ema:
                            ema[name_].lerp_(v, 0.005 if step > steps_per_epoch else 1.0)

            # Record thin-region BCE error per tile (for crack-aware sampling bank)
            with torch.no_grad():
                bce_map = F.binary_cross_entropy_with_logits(zf, y, reduction='none')
                thin_err = (bce_map * ring).sum((1, 2)) / ring.sum((1, 2)).clamp_min(1.0)
                observed_fused.append(val_fused.detach())
                observed_thin.append(thin_err.detach())

        losses = torch.cat(observed_fused).cpu().numpy()
        thin_errs = torch.cat(observed_thin).cpu().numpy()
        if not np.isfinite(losses).all():
            raise FloatingPointError('training loss NaN/Inf')

        used = ids[:steps_per_epoch * BS]
        seen, inv = np.unique(used, return_inverse=True)
        thin_bank[seen] = np.bincount(inv, weights=thin_errs) / np.bincount(inv)

        info = dict(
            epoch=ep,
            loss=float(losses.mean()),
            thin_ring_bce=float(thin_errs.mean()),
            seconds=time.perf_counter() - begin,
            unique=int(len(seen)),
            max_repeat=int(np.bincount(inv).max()),
            thin_frac_drawn=float(ft[used, 1].mean()),
            crack_area_drawn=float(ft[used, 0].mean()),
        )
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            vh, _, _, vrs = histograms_and_router(m, 'val')
            info['validation'] = val_summary(vh)
            info['val_router'] = vrs
            print(
                f"{name} ep={ep:02d}/{epochs} loss={info['loss']:.4f} "
                f"vIoU={info['validation']['iou']:.4f} vThin={info['validation']['thin_recall']:.4f} "
                f"vThick={info['validation']['thick_recall']:.4f} "
                f"gB(bg/tk/th)=({vrs['p_expertB_bg']:.2f}/{vrs['p_expertB_thick']:.2f}/{vrs['p_expertB_thin']:.2f}) "
                f"uniq={info['unique']} {info['seconds']:.1f}s",
                flush=True,
            )
        dump(folder / f'log-{ep:02d}.json', info)
        ck = dict(model=m.state_dict(), opt=opt.state_dict(), ema=ema, thin_bank=thin_bank, epoch=ep)
        tmp = state.with_suffix('.part')
        torch.save(ck, tmp)
        os.replace(tmp, state)

    torch.save(m.state_dict(), folder / 'final.pt')
    np.save(folder / 'thin_bank.npy', thin_bank)

    vh, vha, vhb, vrs = histograms_and_router(m, 'val')
    out = dict(val=vh, val_expA=vha, val_expB=vhb)
    if not validation_only:
        th, tha, thb, trs = histograms_and_router(m, 'test')
        out.update(test=th, test_expA=tha, test_expB=thb)

    e = model_cls(16).to('mps')
    sd = m.state_dict()
    sd.update(ema)
    e.load_state_dict(sd)
    vh_e, _, _, vrs_e = histograms_and_router(e, 'val')
    out.update(val_ema=vh_e)
    if not validation_only:
        th_e, _, _, trs_e = histograms_and_router(e, 'test')
        out.update(test_ema=th_e)

    np.savez_compressed(folder / 'hist.npz', **out)
    torch.save(sd, folder / 'final-ema.pt')
    if state.exists():
        state.unlink()
    if validation_only:
        dump(folder / 'done.json', dict(arm=arm, seed=seed, epochs=epochs, params=n_params,
                                        val_router=vrs, val_router_ema=vrs_e))
        print(f'[done] {name} | validation only', flush=True)
        return
    dump(folder / 'done.json', dict(
        arm=arm, seed=seed, epochs=epochs, params=n_params,
        val_router=vrs, test_router=trs, test_router_ema=trs_e,
    ))
    print(f'[done] {name} | test router gB(bg/tk/th)=({trs["p_expertB_bg"]:.3f}/{trs["p_expertB_thick"]:.3f}/{trs["p_expertB_thin"]:.3f})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1201)
    ap.add_argument('--arm', required=True, choices=list(ARMS))
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    a = ap.parse_args()
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    run(a.seed, a.arm, a.epochs)
