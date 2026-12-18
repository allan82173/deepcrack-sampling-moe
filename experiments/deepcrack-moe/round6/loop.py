"""Training loop for B-local pair sampling, based on the matched E1 recipe."""
import math, time, os
import numpy as np
import torch
from torch.nn import functional as F
from common import R
from train_moe_v2 import (ARMS,BS,N,LOSS_SCALE,load,thin_ring_loss,dilate3,
                          rng, dump, val_summary, histograms_and_router, CACHE)
from pairs import local_rank
RUNS = R

def run(seed, arm, epochs, *, model_cls):
    cfg = dict(ARMS['v2-moe-w6-thinsamp4x'], sampler=None)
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

    b_only = tuple(m.experts[1].parameters()) + tuple(m.detail.parameters())
    for ep in range(start, epochs + 1):
        begin = time.perf_counter()
        rr = rng(seed, ep, 9)
        ids = ids_all[rr.permutation(N)]
        imp_w_all = np.ones(N, dtype=np.float32)

        pair_counts, pair_losses = [], []
        orient = rng(seed, ep, 211)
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
            if arm == 'six-C' and orient.random() < .5:
                x, y, t = [a.transpose(-1, -2).contiguous() for a in (x,y,t)]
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

            # E1 segmentation loss and router supervision.
            val_fused = thin_ring_loss(zf, y, ring_weight=w_ring)
            loss = val_fused.mean()

            # 2) Role-isolated auxiliary losses:
            # A uses the original all-ones importance weights.
            val_a = thin_ring_loss(za, y, ring_weight=None)
            loss_a = (val_a * iw).sum() / iw.sum().clamp_min(1e-6)
            # Original weighted auxiliary loss for B.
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

            pair, valid = local_rank(zb, y, t)
            (loss * LOSS_SCALE).backward(retain_graph=True)
            torch.autograd.backward(pair * LOSS_SCALE, inputs=b_only)
            pair_counts.append(valid.sum().detach())
            pair_losses.append(pair.detach())
            torch._foreach_mul_([p.grad for p in m.parameters() if p.grad is not None], 1 / LOSS_SCALE)
            opt.step()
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
            pair_count=int(torch.stack(pair_counts).sum()),
            pair_loss=float(torch.stack(pair_losses).mean()),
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
    e = model_cls(16).to('mps')
    sd = m.state_dict()
    sd.update(ema)
    e.load_state_dict(sd)
    out['val_ema'] = histograms_and_router(e, 'val')[0]
    np.savez_compressed(folder / 'hist.npz', **out)
    torch.save(sd, folder / 'final-ema.pt')
    dump(folder / 'done.json', dict(arm=arm, seed=seed, epochs=epochs, params=n_params, val_router=vrs))
