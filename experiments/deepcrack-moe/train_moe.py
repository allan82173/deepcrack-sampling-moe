"""MoE + Data Sampling experiments on DeepCrack, matching deepcrack-bottleneck's exact recipe
(width-16 U-Net backbone, BCE+Dice per tile, AdamW 1e-3, 100-step warmup + cosine, BS=16,
60 epochs, 135 updates/epoch, seed 1201, exact same data/augmentations/histogram eval).

Architecture (FastMoEUNet, ~2.91M params, ~21s/epoch on M4 Pro MPS):
  - Shared Encoder (enc 0..3: 3->16->32->64->128)
  - 2-Expert MoE Bottleneck (16x16: 128->256, spatially gated with load balancing)
  - Shared Mid-Decoder (dec 0..2: 256->128->64->32)
  - 2-Expert High-Res Localization Head (256x256: 32->16->1 for Expert A & Expert B)
    fused by a pixel-wise Spatial Router g(x) = softmax(Router(h)).

Three lean, factor-isolated MoE arms compared against existing 1201-{uniform, hard4x, thinw}:
  1. moe-uniform       : MoE U-Net + uniform sampling + unsupervised load-balance loss
  2. moe-hard4x        : MoE U-Net + Part 1 loss-rank 4x sampling + unsupervised load-balance loss
  3. moe-spec-hard4x   : MoE U-Net + explicit thick/bg(A) vs thin(B) expert specialization
                         + calibrated spatial router guidance + Part 1 loss-rank 4x sampling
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
RUNS = ROOT / 'runs'
N, BS, EPOCHS, LOSS_SCALE, BINS = 2160, 16, 60, 128, 2048

ARMS = {
    'moe-uniform':     dict(sampler=None,        specialize=False, bal_w=0.01),
    'moe-hard4x':      dict(sampler=('loss', 4), specialize=False, bal_w=0.01),
    'moe-spec-hard4x': dict(sampler=('loss', 4), specialize=True,  bal_w=0.01, thin_w=5.0, aux_w=0.35, gate_w=0.20),
}


class Block(nn.Sequential):
    def __init__(self, inc, ch):
        super().__init__(
            nn.Conv2d(inc, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
        )


class FastMoEUNet(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        c = [w, 2 * w, 4 * w, 8 * w, 16 * w]  # [16, 32, 64, 128, 256]
        self.enc = nn.ModuleList(Block(a, b) for a, b in zip([3] + c[:-2], c[:-1]))  # enc 0..3

        # 2-Expert MoE Bottleneck at 16x16 (high semantic capacity, minimal FLOPs)
        self.bn_experts = nn.ModuleList([Block(c[3], c[4]), Block(c[3], c[4])])
        self.bn_gate = nn.Sequential(
            nn.Conv2d(c[3], c[3] // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c[3] // 2),
            nn.ReLU(),
            nn.Conv2d(c[3] // 2, 2, 1),
        )

        # Shared mid-decoder (256->128->64->32)
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, a // 2, 2, stride=2) for a in c[:0:-1])
        self.dec_shared = nn.ModuleList(Block(a, a // 2) for a in c[:1:-1])

        # 2-Expert high-res localization head at 256x256 (Expert A: general/thick, Expert B: thin)
        self.head_experts = nn.ModuleList([
            nn.Sequential(Block(c[1], c[0]), nn.Conv2d(c[0], 1, 1)),
            nn.Sequential(Block(c[1], c[0]), nn.Conv2d(c[0], 1, 1)),
        ])
        self.router = nn.Sequential(
            nn.Conv2d(c[1], c[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(c[0]),
            nn.ReLU(),
            nn.Conv2d(c[0], 2, 1),
        )

    def forward(self, x, return_aux=False):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)

        bn_gates = F.softmax(self.bn_gate(x), dim=1)
        x = bn_gates[:, 0:1] * self.bn_experts[0](x) + bn_gates[:, 1:2] * self.bn_experts[1](x)

        for t, block, skip in zip(self.up[:3], self.dec_shared, reversed(skips[1:])):
            x = block(torch.cat([t(x), skip], 1))

        h = torch.cat([self.up[3](x), skips[0]], 1)  # (B, 32, 256, 256)
        za = self.head_experts[0](h)[:, 0]
        zb = self.head_experts[1](h)[:, 0]
        gate_logits = self.router(h)
        gates = F.softmax(gate_logits, dim=1)
        fused = gates[:, 0] * za + gates[:, 1] * zb

        if return_aux:
            return fused, za, zb, gates, gate_logits, bn_gates
        return fused


def dump(path, obj):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def rng(seed, epoch, key):
    return np.random.default_rng([seed, epoch, key])


def load(part, keys=('x', 'y', 'thin')):
    return [np.load(CACHE / f'{part}-{k}.npy', mmap_mode='r') for k in keys]


def systematic(weights, n, rr):
    order = rr.permutation(len(weights))
    c = np.cumsum(weights[order]) * (n / weights.sum())
    picks = np.searchsorted(c, rr.random() + np.arange(n), side='right').clip(max=len(weights) - 1)
    return rr.permutation(order[picks])


def tile_scores(kind, bank, thin_frac, rr):
    s = dict(loss=bank, thin=thin_frac)[kind]
    order = np.lexsort((rr.random(len(s)), s))
    rank = np.empty(len(s))
    rank[order] = np.linspace(0, 1, len(s))
    return rank


def tile_loss(z, y, weight=None):
    p = z.sigmoid()
    bce = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    if weight is not None:
        bce = (bce * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1.0)
    else:
        bce = bce.mean((1, 2))
    dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
    return bce + dice


def load_balance_loss(gates):
    mean_usage = gates.mean(dim=(0, 2, 3))
    return ((mean_usage - 0.5) ** 2).sum() * 4.0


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
            zf, za, zb, gates, _, _ = m(xb, return_aux=True)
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
    router_stats = {
        'p_expertB_bg': float(g_sum[0] / max(1, g_cnt[0])),
        'p_expertB_thick': float(g_sum[1] / max(1, g_cnt[1])),
        'p_expertB_thin': float(g_sum[2] / max(1, g_cnt[2])),
    }
    return hist, hist_a, hist_b, router_stats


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


def run(seed, arm, epochs):
    cfg = ARMS[arm]
    name = f'{seed}-{arm}'
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'done.json').exists():
        print(f'[skip] {name} already done', flush=True)
        return

    torch.manual_seed(seed)
    m = FastMoEUNet(16).to('mps')
    n_params = sum(p.numel() for p in m.parameters())
    print(f'[start] {name} | params={n_params:,} | epochs={epochs}', flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    ema = {k: v.detach().clone() for k, v in m.state_dict().items() if v.dtype.is_floating_point}
    X, Y, T = (torch.from_numpy(np.array(a, copy=True)).to('mps') for a in load('train'))
    ft = np.load(CACHE / 'features.npy')
    ids_all = np.arange(N)
    n = len(ids_all)
    steps_per_epoch = n // BS
    total = epochs * steps_per_epoch

    bank = np.zeros(N)
    start = 1
    state = folder / 'latest.pt'
    if state.exists():
        ck = torch.load(state, map_location='mps', weights_only=False)
        m.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        ema = ck['ema']
        bank = ck['bank']
        start = ck['epoch'] + 1
        print(f'[resume] {name} from epoch {start}', flush=True)

    for ep in range(start, epochs + 1):
        begin = time.perf_counter()
        rr = rng(seed, ep, 9)
        ids = ids_all[rr.permutation(n)]
        sampler = cfg.get('sampler')
        if sampler and ep > 1:
            rank = tile_scores(sampler[0], bank, ft[:, 1], rr)
            ids = systematic(sampler[1] ** rank, N, rr)

        ra = rng(seed, ep, 77)
        torch.manual_seed(seed * 100 + ep)
        observed = []
        g_b_means = []

        for k in range(steps_per_epoch):
            key = ids[k * BS:(k + 1) * BS]
            kt = torch.from_numpy(key).to('mps')
            x = X[kt].permute(0, 3, 1, 2).contiguous().float() / 255
            y = Y[kt].float()
            t = T[kt].float()

            if ra.random() < 0.5:
                x, y, t = x.flip([-1]), y.flip([-1]), t.flip([-1])
            if ra.random() < 0.5:
                x, y, t = x.flip([-2]), y.flip([-2]), t.flip([-2])
            noise = torch.tensor(ra.uniform(-1, 1, (BS, 1, 1, 1)).astype('float32') * 0.5, device='mps')
            x = (x * (1 + 0.2 * noise) + 0.08 * noise).clamp(0, 1)

            step = (ep - 1) * steps_per_epoch + k + 1
            opt.param_groups[0]['lr'] = 0.001 * min(1, step / 100) * (
                0.5 + 0.5 * math.cos(math.pi * max(step - 100, 0) / max(1, total - 100))
            )
            opt.zero_grad(set_to_none=True)

            with torch.autocast('mps', dtype=torch.float16):
                zf, za, zb, gates, gate_logits, bn_gates = m(x, return_aux=True)

            zf, za, zb = zf.float(), za.float(), zb.float()
            gates, gate_logits, bn_gates = gates.float(), gate_logits.float(), bn_gates.float()

            val_fused = tile_loss(zf, y)
            loss = val_fused.mean()

            # Always balance the 16x16 bottleneck MoE
            loss = loss + cfg['bal_w'] * load_balance_loss(bn_gates)

            if not cfg['specialize']:
                # Unsupervised MoE: also balance head router so neither expert collapses
                loss = loss + cfg['bal_w'] * load_balance_loss(gates)
            else:
                # Expert A: general / thick-crack preservation (unweighted BCE + Dice)
                loss_a = tile_loss(za, y).mean()
                # Expert B: thin-crack specialist (thin crack pixels weighted x5 in BCE)
                w_b = 1.0 + (cfg['thin_w'] - 1.0) * t
                loss_b = tile_loss(zb, y, weight=w_b).mean()
                loss = loss + cfg['aux_w'] * (0.5 * loss_a + 0.5 * loss_b)

                # Calibrated spatial router supervision:
                # Route background (0.2) & thick cracks (2.0) -> Expert A (0), thin cracks (20.0) -> Expert B (1)
                target_exp = (t > 0.5).long()
                ce = F.cross_entropy(gate_logits, target_exp, reduction='none')
                thick_mask = (y > 0.5) & (t <= 0.5)
                w_gate = torch.full_like(y, 0.2)
                w_gate = torch.where(thick_mask, torch.tensor(2.0, device='mps'), w_gate)
                w_gate = torch.where(t > 0.5, torch.tensor(20.0, device='mps'), w_gate)
                gate_sup = (ce * w_gate).sum() / w_gate.sum().clamp_min(1.0)
                loss = loss + cfg['gate_w'] * gate_sup

            (loss * LOSS_SCALE).backward()
            torch._foreach_mul_([p.grad for p in m.parameters() if p.grad is not None], 1 / LOSS_SCALE)
            opt.step()

            if step % 5 == 0:
                with torch.no_grad():
                    for name_, v in m.state_dict().items():
                        if name_ in ema:
                            ema[name_].lerp_(v, 0.005 if step > steps_per_epoch else 1.0)

            observed.append(val_fused.detach())
            g_b_means.append(float(gates[:, 1].detach().mean().cpu()))

        losses = torch.cat(observed).cpu().numpy()
        if not np.isfinite(losses).all():
            raise FloatingPointError('training loss NaN/Inf')

        used = ids[:steps_per_epoch * BS]
        seen, inv = np.unique(used, return_inverse=True)
        bank[seen] = np.bincount(inv, weights=losses) / np.bincount(inv)

        info = dict(
            epoch=ep,
            loss=float(losses.mean()),
            seconds=time.perf_counter() - begin,
            unique=int(len(seen)),
            max_repeat=int(np.bincount(inv).max()),
            thin_frac_drawn=float(ft[used, 1].mean()),
            crack_area_drawn=float(ft[used, 0].mean()),
            mean_gate_B=float(np.mean(g_b_means)),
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
        ck = dict(model=m.state_dict(), opt=opt.state_dict(), ema=ema, bank=bank, epoch=ep)
        tmp = state.with_suffix('.part')
        torch.save(ck, tmp)
        os.replace(tmp, state)

    torch.save(m.state_dict(), folder / 'final.pt')
    np.save(folder / 'bank.npy', bank)

    vh, vha, vhb, vrs = histograms_and_router(m, 'val')
    th, tha, thb, trs = histograms_and_router(m, 'test')
    out = dict(val=vh, test=th, val_expA=vha, test_expA=tha, val_expB=vhb, test_expB=thb)

    e = FastMoEUNet(16).to('mps')
    sd = m.state_dict()
    sd.update(ema)
    e.load_state_dict(sd)
    vh_e, _, _, vrs_e = histograms_and_router(e, 'val')
    th_e, _, _, trs_e = histograms_and_router(e, 'test')
    out.update(val_ema=vh_e, test_ema=th_e)

    np.savez_compressed(folder / 'hist.npz', **out)
    torch.save(sd, folder / 'final-ema.pt')
    if state.exists():
        state.unlink()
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
