"""One E1-matched run with an extra hard-tile gradient only for Expert B."""
import json
import math
import os
import time
import numpy as np
import torch
from torch.nn import functional as F
from train_moe_v2 import (N, BS, EPOCHS, LOSS_SCALE, ROOT, CACHE, rng, dump, load,
                          HighResMoEUNet, thin_ring_loss, dilate3, histograms_and_router, val_summary)
from followup_train import ARMS

folder = ROOT / 'expert_b'
seed, epochs, name = 1201, EPOCHS, 'e5-b-only'
cfg = ARMS['e1-w6-uniform'][1]


def run():
    if (folder / 'done.json').exists():
        print('E5 is already complete.')
        return
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    m = HighResMoEUNet(16).to('mps')
    n_params = sum(p.numel() for p in m.parameters())
    print(f'[start] {name} | params={n_params:,} (+{(n_params/1942577 - 1)*100:.1f}% vs UNet) | epochs={epochs}', flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    ema = {k: v.detach().clone() for k, v in m.state_dict().items() if v.dtype.is_floating_point}
    X, Y, T = (torch.from_numpy(np.array(a, copy=True)).to('mps') for a in load('train'))
    ft = np.load(CACHE / 'features.npy')
    has_thin = (T.sum((1, 2)) > 0).cpu().numpy()
    ids_all = np.arange(N)
    steps_per_epoch = N // BS
    total = epochs * steps_per_epoch

    # Previous-epoch Expert B error on thin cracks and their three-pixel border.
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

    b_params = tuple(m.experts[1].parameters())
    for ep in range(start, epochs + 1):
        begin = time.perf_counter()
        rr = rng(seed, ep, 9)
        ids = ids_all[rr.permutation(N)]
        imp_w_all = np.ones(N, dtype=np.float32)

        bonus = np.zeros(N, dtype=np.float32)
        if ep > 1:
            eligible = np.flatnonzero(has_thin)
            order = np.lexsort((rr.random(len(eligible)), thin_bank[eligible]))
            weight = np.ones(N, dtype=np.float64)
            weight[eligible[order]] = 4.0 ** np.linspace(0, 1, len(order))
            bonus = np.maximum(weight / weight.mean() - 1., 0.).astype(np.float32)
            assert not bonus[~has_thin].any() and bonus.max() > 0
        np.savez_compressed(folder / f'policy-{ep:02d}.npz',
                            previous_b_error=thin_bank, bonus=bonus, ids=ids)
        n_extra = 0
        extra_losses = []

        ra = rng(seed, ep, 77)
        torch.manual_seed(seed * 100 + ep)
        observed_fused = []
        observed_thin = []
        observed_b = []

        for k in range(steps_per_epoch):
            key = ids[k * BS:(k + 1) * BS]
            kt = torch.from_numpy(key).to('mps')
            iw = torch.from_numpy(imp_w_all[key]).to('mps')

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

            # E1 fused segmentation and auxiliary objectives.
            val_fused = thin_ring_loss(zf, y, ring_weight=w_ring)
            loss = val_fused.mean()

            # Keep E1 reduction order for A. All importance weights are 1.
            val_a = thin_ring_loss(za, y, ring_weight=None)
            loss_a = (val_a * iw).sum() / iw.sum().clamp_min(1e-6)
            #    - Expert B: weighted BCE + Dice.
            val_b = thin_ring_loss(zb, y, ring_weight=w_ring)
            loss_b = val_b.mean()
            loss = loss + cfg['aux_w'] * (0.5 * loss_a + 0.5 * loss_b)

            # Original supervised router loss.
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

            active = ep > 1 and bonus[key].any()
            (loss * LOSS_SCALE).backward(retain_graph=bool(active))
            if active:
                extra = 0.5 * cfg['aux_w'] * (torch.from_numpy(bonus[key]).to('mps') * val_b).mean()
                check = ep == 2 and n_extra == 0
                if check:
                    before = {n: p.grad.detach().clone() for n, p in m.named_parameters()}
                    buffers = {n: v.clone() for n, v in m.named_buffers()}
                # Accumulate the increment only at B leaves. The base gradients still reach the trunk.
                torch.autograd.backward(extra * LOSS_SCALE, inputs=b_params)
                if check:
                    assert all(torch.equal(v, buffers[n]) for n, v in m.named_buffers())
                    diff = {n: float((p.grad - before[n]).abs().max() / LOSS_SCALE)
                            for n, p in m.named_parameters()}
                    other = max(v for n,v in diff.items() if not n.startswith('experts.1.'))
                    changed = sum(v > 0 for n,v in diff.items() if n.startswith('experts.1.'))
                    assert other == 0 and changed > 0 and np.isfinite(list(diff.values())).all()
                    dump(folder / 'isolation.json', dict(step=step, non_b_max=other,
                         b_changed=changed, buffers_unchanged=True, max_abs_by_param=diff))
                    print(f'[check] step {step} extra backward: B tensors changed={changed}, other max={other}, BN unchanged')
                    del before, buffers
                extra_losses.append(extra.detach())
                n_extra += 1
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
                bce_b = F.binary_cross_entropy_with_logits(zb, y, reduction='none')
                observed_b.append((bce_b * ring).sum((1, 2)) / ring.sum((1, 2)).clamp_min(1.0))

        losses = torch.cat(observed_fused).cpu().numpy()
        thin_errs = torch.cat(observed_thin).cpu().numpy()
        if not np.isfinite(losses).all():
            raise FloatingPointError('training loss NaN/Inf')

        used = ids[:steps_per_epoch * BS]
        seen, inv = np.unique(used, return_inverse=True)
        assert len(seen) == N and len(used) == N
        thin_bank[used] = torch.cat(observed_b).cpu().numpy()
        assert np.isfinite(thin_bank).all()

        info = dict(
            epoch=ep,
            b_ring_bce=float(thin_bank[has_thin].mean()),
            extra_tiles=int(np.count_nonzero(bonus)), extra_backwards=n_extra,
            bonus_sum=float(bonus.sum()), bonus_max=float(bonus.max()),
            extra_loss=float(torch.stack(extra_losses).sum() / steps_per_epoch) if extra_losses else 0.0,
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
        if ep == 1:
            ref = json.loads((ROOT / 'followup/1201-e1-w6-uniform/log-01.json').read_text())
            keys = [k for k in ref if k != 'seconds']
            assert all(ref[k] == info[k] for k in keys), (ref, info)
            print('[check] first epoch matched E1 exactly, excluding elapsed time')
        dump(folder / f'log-{ep:02d}.json', info)
        ck = dict(model=m.state_dict(), opt=opt.state_dict(), ema=ema, thin_bank=thin_bank, epoch=ep)
        tmp = state.with_suffix('.part')
        torch.save(ck, tmp)
        os.replace(tmp, state)

    torch.save(m.state_dict(), folder / 'final.pt')
    np.save(folder / 'thin_bank.npy', thin_bank)

    vh, vha, vhb, vrs = histograms_and_router(m, 'val')
    out = dict(val=vh, val_expA=vha, val_expB=vhb)
    np.savez_compressed(folder / 'hist.npz', **out)
    dump(folder / 'done.json', dict(name=name, seed=seed, epochs=epochs,
                                    params=n_params, val_router=vrs, updates=total))


if __name__ == '__main__':
    run()
