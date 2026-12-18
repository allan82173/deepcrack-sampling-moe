"""Exhaustive root-cause audit of MoE vs uniform vs thinw across ALL 237 test photos,
all 60 training epochs, all model layers (weights, activations, gradients), and oracle routing."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

MOE_ROOT = Path(__file__).resolve().parent
BASE_ROOT = MOE_ROOT.parent / 'deepcrack-bottleneck'
CACHE = Path.home() / '.cache/deepcrack-study/cache'

sys.path.insert(0, str(BASE_ROOT))
from train import UNet, tile_loss as base_tile_loss
sys.path.insert(0, str(MOE_ROOT))
from train_moe import FastMoEUNet, tile_loss as moe_tile_loss

BG, CRACK, THIN, CENTRE, NEAR = range(5)


def top(h):
    return h[..., ::-1].cumsum(-1)[..., ::-1]


def at_fpr(bg, pos, target=0.006):
    fp, tp = top(bg), top(pos)
    want = target * bg.sum()
    t = int(np.clip((fp > want).sum(), 1, len(bg) - 1))
    a = (want - fp[t]) / max(fp[t - 1] - fp[t], 1e-9)
    return 100.0 * (tp[t] + a * (tp[t - 1] - tp[t])) / max(1, pos.sum())


def load_models():
    models = {}
    for arm in ('uniform', 'hard4x', 'thinw'):
        m = UNet(16).to('mps')
        m.load_state_dict(torch.load(BASE_ROOT / 'runs' / f'1201-{arm}' / 'final.pt', map_location='mps', weights_only=True))
        m.eval()
        models[arm] = m
    for arm in ('moe-uniform', 'moe-hard4x', 'moe-spec-hard4x'):
        m = FastMoEUNet(16).to('mps')
        m.load_state_dict(torch.load(MOE_ROOT / 'runs' / f'1201-{arm}' / 'final.pt', map_location='mps', weights_only=True))
        m.eval()
        models[arm] = m
    return models


def audit_weights(models):
    print("\n================ 1. PARAMETER-LEVEL DIVERGENCE (Expert A vs Expert B) ================")
    for arm in ('moe-uniform', 'moe-hard4x', 'moe-spec-hard4x'):
        m = models[arm]
        # Bottleneck experts
        w_bn0 = torch.cat([p.detach().float().flatten() for p in m.bn_experts[0].parameters()])
        w_bn1 = torch.cat([p.detach().float().flatten() for p in m.bn_experts[1].parameters()])
        cos_bn = F.cosine_similarity(w_bn0[None], w_bn1[None]).item()
        rel_bn = (w_bn0 - w_bn1).norm().item() / (0.5 * (w_bn0.norm() + w_bn1.norm())).item()
        # Head experts
        w_h0 = torch.cat([p.detach().float().flatten() for p in m.head_experts[0].parameters()])
        w_h1 = torch.cat([p.detach().float().flatten() for p in m.head_experts[1].parameters()])
        cos_h = F.cosine_similarity(w_h0[None], w_h1[None]).item()
        rel_h = (w_h0 - w_h1).norm().item() / (0.5 * (w_h0.norm() + w_h1.norm())).item()
        # Final 1x1 conv bias & weight
        b0 = m.head_experts[0][-1].bias.item()
        b1 = m.head_experts[1][-1].bias.item()
        print(
            f"{arm:18s} | bn_experts: cos={cos_bn:+.3f} relL2={rel_bn:.3f} (||w0||={w_bn0.norm():.2f}, ||w1||={w_bn1.norm():.2f}) "
            f"| head_experts: cos={cos_h:+.3f} relL2={rel_h:.3f} (bA={b0:+.3f}, bB={b1:+.3f})"
        )


@torch.inference_mode()
def audit_all_test_pixels(models):
    print("\n================ 2. FULL 237-PHOTO (49.5M PIXEL) LOGIT, ROUTER & ORACLE AUDIT ================")
    x = np.load(CACHE / 'test-x.npy', mmap_mode='r')
    y = np.load(CACHE / 'test-y.npy', mmap_mode='r')
    thin = np.load(CACHE / 'test-thin.npy', mmap_mode='r')
    near = np.load(CACHE / 'test-near.npy', mmap_mode='r')
    manifest = json.loads((BASE_ROOT / 'manifest.json').read_text())
    test_names = manifest.get('test', [f'p{i}' for i in range(len(x))])

    BINS = 2048
    # Track per-arm: bn_gates, head_gates, za vs zb stats, and oracle-routed histograms
    for arm in ('moe-uniform', 'moe-hard4x', 'moe-spec-hard4x'):
        m = models[arm]
        bn_g_sum = np.zeros(3)
        bn_g_cnt = np.zeros(3)
        za_stats = np.zeros((3, 2))  # sum, sq_sum for [bg, thick, thin]
        zb_stats = np.zeros((3, 2))
        diff_abs = np.zeros(3)
        diff_signed = np.zeros(3)
        cnt = np.zeros(3)

        # Histograms for: (1) actual fused, (2) oracle routing (gt thin->B, else->A), (3) 50/50 avg, (4) max(A,B)
        h_fused = np.zeros((3, BINS), np.int64)
        h_oracle = np.zeros((3, BINS), np.int64)
        h_avg = np.zeros((3, BINS), np.int64)
        h_max = np.zeros((3, BINS), np.int64)
        # Also test calibrated oracle: match Expert A & B thresholds separately!
        h_expA = np.zeros((3, BINS), np.int64)
        h_expB = np.zeros((3, BINS), np.int64)

        for i in range(0, len(x), 4):
            xb = torch.from_numpy(np.array(x[i:i + 4], copy=True)).to('mps').permute(0, 3, 1, 2).float() / 255
            with torch.autocast('mps', dtype=torch.float16):
                zf, za, zb, gates, _, bn_gates = m(xb, return_aux=True)
            zf, za, zb = zf.float().cpu().numpy(), za.float().cpu().numpy(), zb.float().cpu().numpy()
            bn_up = F.interpolate(bn_gates[:, 1:2].float(), size=(384, 544), mode='nearest')[:, 0].cpu().numpy()

            for k in range(len(zf)):
                j = i + k
                yy = y[j].astype(bool)
                th = thin[j].astype(bool)
                tk = yy & (~th)
                bg = ~yy
                masks = (bg, tk, th)

                # Oracle uses Expert B on true thin pixels, Expert A on bg & thick
                z_or = np.where(th, zb[k], za[k])
                z_av = 0.5 * (za[k] + zb[k])
                z_mx = np.maximum(za[k], zb[k])

                def to_bin(z):
                    p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
                    return np.round(p * (BINS - 1)).astype(np.int32)

                bf, bor, bav, bmx, ba, bb = map(to_bin, (zf[k], z_or, z_av, z_mx, za[k], zb[k]))
                for c_idx, msk in enumerate(masks):
                    if not msk.any():
                        continue
                    n_m = int(msk.sum())
                    cnt[c_idx] += n_m
                    bn_g_sum[c_idx] += bn_up[k][msk].sum()
                    bn_g_cnt[c_idx] += n_m
                    a_v, b_v = za[k][msk], zb[k][msk]
                    za_stats[c_idx, 0] += a_v.sum()
                    zb_stats[c_idx, 0] += b_v.sum()
                    diff_abs[c_idx] += np.abs(b_v - a_v).sum()
                    diff_signed[c_idx] += (b_v - a_v).sum()

                    h_fused[c_idx] += np.bincount(bf[msk], minlength=BINS)
                    h_oracle[c_idx] += np.bincount(bor[msk], minlength=BINS)
                    h_avg[c_idx] += np.bincount(bav[msk], minlength=BINS)
                    h_max[c_idx] += np.bincount(bmx[msk], minlength=BINS)
                    h_expA[c_idx] += np.bincount(ba[msk], minlength=BINS)
                    h_expB[c_idx] += np.bincount(bb[msk], minlength=BINS)

        bn_p = bn_g_sum / np.maximum(1, bn_g_cnt)
        d_abs = diff_abs / np.maximum(1, cnt)
        d_sgn = diff_signed / np.maximum(1, cnt)
        za_m = za_stats[:, 0] / np.maximum(1, cnt)
        zb_m = zb_stats[:, 0] / np.maximum(1, cnt)
        print(f"\n--- {arm} ---")
        print(f"  Bottleneck gate P(bn1) [bg/thick/thin]: ({bn_p[0]:.3f} / {bn_p[1]:.3f} / {bn_p[2]:.3f})")
        print(f"  Mean logit zA          [bg/thick/thin]: ({za_m[0]:+.2f} / {za_m[1]:+.2f} / {za_m[2]:+.2f})")
        print(f"  Mean logit zB          [bg/thick/thin]: ({zb_m[0]:+.2f} / {zb_m[1]:+.2f} / {zb_m[2]:+.2f})")
        print(f"  Mean (zB - zA) signed  [bg/thick/thin]: ({d_sgn[0]:+.3f} / {d_sgn[1]:+.3f} / {d_sgn[2]:+.3f})")
        print(f"  Mean |zB - zA| abs     [bg/thick/thin]: ({d_abs[0]:.3f} / {d_abs[1]:.3f} / {d_abs[2]:.3f})")
        for label, hh in [('Actual Fused', h_fused), ('Oracle Route (th->B, else->A)', h_oracle),
                          ('50/50 Logit Avg', h_avg), ('Max(zA, zB)', h_max),
                          ('Expert A only', h_expA), ('Expert B only', h_expB)]:
            print(f"  {label:30s}: thin@0.6={at_fpr(hh[0], hh[2]):.2f}%  thick@0.6={at_fpr(hh[0], hh[1]):.2f}%")

    # Per-photo comparison: uniform vs thinw vs moe-spec-hard4x across ALL 237 test photos!
    print("\n================ 3. PER-PHOTO & CAMERA-GROUP AUTOPSY (ALL 237 TEST PHOTOS) ================")
    h_uni = np.load(BASE_ROOT / 'runs' / '1201-uniform' / 'hist.npz')['test'].astype(np.float64)
    h_thw = np.load(BASE_ROOT / 'runs' / '1201-thinw' / 'hist.npz')['test'].astype(np.float64)
    h_moe = np.load(MOE_ROOT / 'runs' / '1201-moe-spec-hard4x' / 'hist.npz')['test'].astype(np.float64)

    def get_thr(H, target=0.006):
        bg = H[:, BG].sum(0)
        fp = top(bg)
        return int(np.clip((fp > target * bg.sum()).sum(), 1, len(bg) - 1))

    t_uni, t_thw, t_moe = get_thr(h_uni), get_thr(h_thw), get_thr(h_moe)

    def photo_thin_rec(H, thr):
        th_tp = top(H[:, THIN])[:, thr]
        th_n = H[:, THIN].sum(1)
        return th_tp, th_n

    u_tp, th_n = photo_thin_rec(h_uni, t_uni)
    w_tp, _ = photo_thin_rec(h_thw, t_thw)
    m_tp, _ = photo_thin_rec(h_moe, t_moe)

    # Group by filename prefix (IMG_, 7K, 11, IMG+digit, etc.)
    def group_of(name):
        s = str(name).split('/')[-1]
        if s.startswith('IMG_'): return 'IMG_ (cam, 1 train)'
        if s.startswith('IMG'): return 'IMG+num'
        if s.startswith('7K'): return '7K'
        if s.startswith('11'): return '11xxx'
        return 'other'

    groups = {}
    for j, nm in enumerate(test_names):
        g = group_of(nm)
        groups.setdefault(g, []).append(j)

    print(f"{'Group':22s} | {'N':>3s} | {'thin_px':>8s} | {'uni%':>6s} | {'thinw%':>6s} (Δ)    | {'moe-spec%':>6s} (Δ)    | {'gap(moe-thw)':>12s}")
    for g, idxs in sorted(groups.items(), key=lambda kv: -th_n[kv[1]].sum()):
        n_px = th_n[idxs].sum()
        if n_px == 0: continue
        ur = 100 * u_tp[idxs].sum() / n_px
        wr = 100 * w_tp[idxs].sum() / n_px
        mr = 100 * m_tp[idxs].sum() / n_px
        print(f"{g:22s} | {len(idxs):3d} | {int(n_px):8d} | {ur:6.2f} | {wr:6.2f} ({wr-ur:+5.2f}) | {mr:6.2f} ({mr-ur:+5.2f}) | {mr-wr:+12.2f}")

    # Near-crack FP vs Far-background FP breakdown at 0.6% total FPR!
    print("\n--- False Positive Breakdown at 0.6% Total Test FPR ---")
    for name_, H, thr in [('uniform', h_uni, t_uni), ('thinw', h_thw, t_thw), ('moe-spec-hard4x', h_moe, t_moe)]:
        tot_fp = top(H[:, BG].sum(0))[thr]
        near_fp = top(H[:, NEAR].sum(0))[thr]
        far_fp = tot_fp - near_fp
        near_share = 100 * near_fp / tot_fp
        far_fpr = 100 * far_fp / (H[:, BG].sum() - H[:, NEAR].sum())
        thin_r = 100 * top(H[:, THIN].sum(0))[thr] / H[:, THIN].sum()
        thick_r = 100 * (top(H[:, CRACK].sum(0))[thr] - top(H[:, THIN].sum(0))[thr]) / (H[:, CRACK].sum() - H[:, THIN].sum())
        print(f"  {name_:18s} | thr={thr:4d} | thin={thin_r:5.2f}% thick={thick_r:5.2f}% | near-2px FP={near_share:5.1f}% | far-bg FPR={far_fpr:.4f}%")


def audit_gradients_and_loss_scale(models):
    print("\n================ 4. GRADIENT MAGNITUDE & COSINE CONFLICT AUDIT ================")
    X = torch.from_numpy(np.array(np.load(CACHE / 'train-x.npy', mmap_mode='r')[:64], copy=True)).to('mps').permute(0, 3, 1, 2).float() / 255
    Y = torch.from_numpy(np.array(np.load(CACHE / 'train-y.npy', mmap_mode='r')[:64], copy=True)).to('mps').float()
    T = torch.from_numpy(np.array(np.load(CACHE / 'train-thin.npy', mmap_mode='r')[:64], copy=True)).to('mps').float()
    THICK = ((Y > 0.5) & (T <= 0.5)).float()

    # Check exact gradient share of thin pixels vs thick pixels vs background in each loss!
    # 1) Standard uniform UNet loss vs thinw loss vs moe-spec-hard4x loss
    for tag, m, mode in [
        ('uniform (standard BCE+Dice)', models['uniform'], 'base'),
        ('thinw (3px-dilated UNNORMALIZED x4 BCE + Dice)', models['thinw'], 'thinw'),
        ('moe-spec-hard4x (current: unweighted fused + 0.175 norm x5 expB)', models['moe-spec-hard4x'], 'moe_curr'),
    ]:
        m.zero_grad(set_to_none=True)
        # Measure gradient from: (a) thin-only BCE, (b) thick-only BCE, (c) full training loss
        def grad_vec(loss_scalar, params):
            gs = torch.autograd.grad(loss_scalar, params, retain_graph=True, allow_unused=True)
            return torch.cat([g.detach().float().flatten() if g is not None else torch.zeros_like(p.detach().float().flatten()) for g, p in zip(gs, params)])

        if mode in ('base', 'thinw'):
            z = m(X)
            enc_p = list(m.enc.parameters())
            dec_p = list(m.dec.parameters()) + list(m.out.parameters())
            bce_map = F.binary_cross_entropy_with_logits(z, Y, reduction='none')
            g_thin_enc = grad_vec((bce_map * T).sum() / T.sum().clamp_min(1), enc_p)
            g_thick_enc = grad_vec((bce_map * THICK).sum() / THICK.sum().clamp_min(1), enc_p)
            g_thin_dec = grad_vec((bce_map * T).sum() / T.sum().clamp_min(1), dec_p)
            g_thick_dec = grad_vec((bce_map * THICK).sum() / THICK.sum().clamp_min(1), dec_p)

            if mode == 'base':
                L_tot = base_tile_loss(z, Y).mean()
            else:
                w = 1 + 3.0 * F.max_pool2d(T[:, None], 7, 1, 3)[:, 0]
                L_tot = base_tile_loss(z, Y, w).mean()
            g_tot_enc = grad_vec(L_tot, enc_p)
            g_tot_dec = grad_vec(L_tot, dec_p)
            print(f"\n[{tag}]")
            print(f"  cos(g_thin, g_thick)   : enc={F.cosine_similarity(g_thin_enc[None], g_thick_enc[None]).item():+.3f} | dec={F.cosine_similarity(g_thin_dec[None], g_thick_dec[None]).item():+.3f}")
            print(f"  cos(g_total, g_thin)   : enc={F.cosine_similarity(g_tot_enc[None], g_thin_enc[None]).item():+.3f} | dec={F.cosine_similarity(g_tot_dec[None], g_thin_dec[None]).item():+.3f}")
            print(f"  cos(g_total, g_thick)  : enc={F.cosine_similarity(g_tot_enc[None], g_thick_enc[None]).item():+.3f} | dec={F.cosine_similarity(g_tot_dec[None], g_thick_dec[None]).item():+.3f}")
            print(f"  ||g_total||            : enc={g_tot_enc.norm().item():.4f} | dec={g_tot_dec.norm().item():.4f}")
        else:
            zf, za, zb, gates, gate_logits, bn_gates = m(X, return_aux=True)
            enc_p = list(m.enc.parameters())
            hA_p = list(m.head_experts[0].parameters())
            hB_p = list(m.head_experts[1].parameters())
            bce_f = F.binary_cross_entropy_with_logits(zf, Y, reduction='none')
            g_thin_enc = grad_vec((bce_f * T).sum() / T.sum().clamp_min(1), enc_p)
            g_thick_enc = grad_vec((bce_f * THICK).sum() / THICK.sum().clamp_min(1), enc_p)

            L_fused = moe_tile_loss(zf, Y).mean()
            L_a = moe_tile_loss(za, Y).mean()
            w_b = 1.0 + 4.0 * T
            L_b = moe_tile_loss(zb, Y, weight=w_b).mean()
            L_tot = L_fused + 0.35 * (0.5 * L_a + 0.5 * L_b)

            g_tot_enc = grad_vec(L_tot, enc_p)
            g_tot_hA = grad_vec(L_tot, hA_p)
            g_tot_hB = grad_vec(L_tot, hB_p)
            g_thin_hB = grad_vec((F.binary_cross_entropy_with_logits(zb, Y, reduction='none') * T).sum() / T.sum().clamp_min(1), hB_p)
            g_thick_hA = grad_vec((F.binary_cross_entropy_with_logits(za, Y, reduction='none') * THICK).sum() / THICK.sum().clamp_min(1), hA_p)
            print(f"\n[{tag}]")
            print(f"  cos(g_thin, g_thick)   : enc={F.cosine_similarity(g_thin_enc[None], g_thick_enc[None]).item():+.3f}")
            print(f"  cos(g_total, g_thin)   : enc={F.cosine_similarity(g_tot_enc[None], g_thin_enc[None]).item():+.3f} | headB={F.cosine_similarity(g_tot_hB[None], g_thin_hB[None]).item():+.3f}")
            print(f"  cos(g_total, g_thick)  : enc={F.cosine_similarity(g_tot_enc[None], g_thick_enc[None]).item():+.3f} | headA={F.cosine_similarity(g_tot_hA[None], g_thick_hA[None]).item():+.3f}")
            print(f"  ||g_total||            : enc={g_tot_enc.norm().item():.4f} | headA={g_tot_hA.norm().item():.4f} | headB={g_tot_hB.norm().item():.4f}")

            # Check actual BCE fraction of thin pixels in normalized vs unnormalized vs dilated!
            bce_raw = F.binary_cross_entropy_with_logits(zb, Y, reduction='none').detach()
            base_share = (bce_raw * T).sum() / bce_raw.sum()
            norm_x5_share = (bce_raw * w_b * T).sum() / (bce_raw * w_b).sum()
            dil_w = 1.0 + 3.0 * F.max_pool2d(T[:, None], 7, 1, 3)[:, 0]
            dil_share = (bce_raw * dil_w * T).sum() / (bce_raw * dil_w).sum()
            # Also check ratio of BCE vs Dice in total loss!
            bce_m = bce_raw.mean().item()
            dice_m = (moe_tile_loss(zb, Y).mean() - bce_m).item()
            print(f"  Thin-pixel share of BCE: unweighted={base_share*100:.2f}% | norm_x5={norm_x5_share*100:.2f}% | dilated_x4={dil_share*100:.2f}%")
            print(f"  Loss decomposition (zb): BCE={bce_m:.4f} ({100*bce_m/(bce_m+dice_m):.1f}%) vs Dice={dice_m:.4f} ({100*dice_m/(bce_m+dice_m):.1f}%)")


def audit_overfitting_curves():
    print("\n================ 5. TRAINING vs VALIDATION vs TEST TRAJECTORY (60 EPOCHS) ================")
    for label, d in [
        ('uniform', BASE_ROOT / 'runs' / '1201-uniform'),
        ('hard4x', BASE_ROOT / 'runs' / '1201-hard4x'),
        ('thinw', BASE_ROOT / 'runs' / '1201-thinw'),
        ('moe-uniform', MOE_ROOT / 'runs' / '1201-moe-uniform'),
        ('moe-hard4x', MOE_ROOT / 'runs' / '1201-moe-hard4x'),
        ('moe-spec-hard4x', MOE_ROOT / 'runs' / '1201-moe-spec-hard4x'),
    ]:
        logs = [json.loads((d / f'log-{e:02d}.json').read_text()) for e in range(1, 61)]
        l10, l30, l60 = logs[9]['loss'], logs[29]['loss'], logs[59]['loss']
        v30 = logs[29]['validation']['iou']
        v60 = logs[59]['validation']['iou']
        print(f"  {label:18s} | train_loss ep10={l10:.4f} ep30={l30:.4f} ep60={l60:.4f} | val_IoU ep30={v30:.4f} ep60={v60:.4f}")


if __name__ == '__main__':
    models = load_models()
    audit_weights(models)
    audit_all_test_pixels(models)
    audit_gradients_and_loss_scale(models)
    audit_overfitting_curves()
