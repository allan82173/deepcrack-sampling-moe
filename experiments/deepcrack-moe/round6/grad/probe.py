"""Fixed-checkpoint Expert-B CPU gradient audit. No optimization and no test/validation data.

Usage: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ~/.cache/deepcrack-study/venv/bin/python -B round6/grad/probe.py
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
sys.path.insert(0, str(ROOT))
from train_moe_v2 import HighResMoEUNet, thin_ring_loss, load, rng, dilate3, BS, N

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(1201)
BATCHES = np.linspace(0, N//BS-1, 12).round().astype(int).tolist()
EPOCH = 60
paths = {'e5': ROOT/'expert_b/final.pt', 'e1': ROOT/'followup/1201-e1-w6-uniform/final.pt'}
names = ['thin','thick','ring_bg','other_bg']


def batches():
    h = np.load(ROOT/'expert_b'/f'policy-{EPOCH:02d}.npz')
    X,Y,T = load('train')
    ra = rng(1201,EPOCH,77)
    assert np.array_equal(h['ids'],rng(1201,EPOCH,9).permutation(N))
    for idx,key in enumerate(h['ids'].reshape(-1,BS)):
        a,b = ra.random(2)
        noise = torch.tensor(ra.uniform(-1,1,(BS,1,1,1)).astype('float32')*.5)
        if idx not in BATCHES: continue
        x = torch.from_numpy(X[key]).permute(0,3,1,2).contiguous().float()/255
        y,t = torch.from_numpy(Y[key]).float(),torch.from_numpy(T[key]).float()
        if a < .5: x,y,t = x.flip(-1), y.flip(-1), t.flip(-1)
        if b < .5: x,y,t = x.flip(-2), y.flip(-2), t.flip(-2)
        x = (x*(1+.2*noise)+.08*noise).clamp(0,1)
        yield idx,x.contiguous(memory_format=torch.channels_last),y,t,torch.from_numpy(h['bonus'][key])


def cos(a,b):
    return float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-20))


def probe(m, x,y,t,q):
    params = tuple(m.experts[1].parameters())
    zf,za,zb,gate,gate_logits = m(x,return_aux=True)
    r = dilate3(t)
    masks = [t.bool(),y.bool() & ~t.bool(), ~y.bool() & r.bool(), ~y.bool() & ~r.bool()]
    assert torch.all(sum(mask.int() for mask in masks)==1)
    weights = 1.+5*r
    bce = F.binary_cross_entropy_with_logits(zb,y,reduction='none')
    val_b = thin_ring_loss(zb,y,weights)
    val_bce = (bce*weights).mean((1,2))
    val_dice = val_b - val_bce
    fused = thin_ring_loss(zf,y,weights).mean()
    gate_w = .25+3.75*r+2.25*(y*(1-r))
    route = .15*(F.cross_entropy(gate_logits,r.long(),reduction='none')*gate_w).sum()/gate_w.sum()
    aux = .15*val_b.mean()
    bonus = .15*(q*val_b).mean()
    bonus_bce = .15*(q*val_bce).mean()
    bonus_dice = .15*(q*val_dice).mean()
    def grad(loss, dz=None):
        return torch.cat([v.reshape(-1) for v in torch.autograd.grad(loss,params,grad_outputs=dz,retain_graph=True,materialize_grads=loss is route)]).double()
    # A auxiliary loss is independent of B leaves; its derivative is zero.
    base = grad(fused+aux+route)
    extra = grad(bonus)
    gaux = grad(aux)
    # Router reads pre-logit features; its gradient at B.out is identically zero.
    groute = grad(route).detach()
    gfused = base-groute-gaux
    gdice = grad(bonus_dice)
    gbce = extra-gdice
    zbonus = torch.autograd.grad(bonus,zb,retain_graph=True)[0]
    zdice = torch.autograd.grad(bonus_dice,zb,retain_graph=True)[0]
    zbce = zbonus-zdice
    components = [grad(zb,zbonus*msk) for msk in masks]
    error = float((sum(components)-extra).norm()/extra.norm())
    assert error<1e-3
    scalar = {
        'eligible_in_batch':float((q>0).sum()),
        'bonus_loss_bce':float(bonus_bce.detach()),'bonus_loss_dice':float(bonus_dice.detach()),
        'bonus_bce_mass':float(zbce.abs().sum()),'bonus_dice_mass':float(zdice.abs().sum()),
        'base_l2':float(base.norm()), 'bonus_l2':float(extra.norm()),
        'bonus_vs_base_l2_ratio':float(extra.norm()/base.norm()),
        'bonus_base_cos':cos(extra,base), 'bonus_fused_cos':cos(extra,gfused),
        'bonus_uniform_b_aux_cos':cos(extra,gaux),
        'bonus_dice_bce_cos':cos(gdice,gbce),
        'route_fused_cos':cos(groute,gfused), 'route_vs_fused_l2_ratio':float(groute.norm()/gfused.norm()),
        'bonus_vs_base_angle_deg':float(np.arccos(np.clip(cos(base+extra,base),-1,1))*180/np.pi),
        'parameter_reconstruction_relative_error':error,
        'thin_vs_ring_bg_cos':cos(components[0],components[2]),
        'bonus_thin_cos':cos(extra,components[0]),'bonus_ring_bg_cos':cos(extra,components[2]),
        'changed_gradient_coordinate_frac':float(((base+extra)*base<0).double().mean()),
        'parameter_energy_flipped_frac':float((base.square()*((base+extra)*base<0)).sum()/base.square().sum()),
    }
    for key,g in list(zip(names,components))+[('dice',gdice),('bce',gbce)]:
        scalar[f'{key}_param_l2'] = float(g.norm())
        scalar[f'{key}_param_projection'] = float(torch.dot(g,extra)/extra.square().sum())
    for name,mask in zip(names,masks):
        scalar[name+'_z_l1'] = float((zbonus.abs()*mask).sum())
        scalar[name+'_z_bce_l1'] = float((zbce.abs()*mask).sum())
        scalar[name+'_z_dice_l1'] = float((zdice.abs()*mask).sum())
        scalar[name+'_z_signed'] = float((zbonus*mask).sum())
        scalar[name+'_bonus_pixel_weight'] = float((q[:,None,None]*mask).sum())
    start=0
    for nm,layer in m.experts[1].items():
        end=start+sum(p.numel() for p in layer.parameters())
        sl=slice(start,end)
        scalar[nm+'_extra_base_cos'] = cos(extra[sl],base[sl])
        scalar[nm+'_extra_base_l2_ratio'] = float(extra[sl].norm()/base[sl].norm())
        scalar[nm+'_extra_squared_fraction'] = float(extra[sl].square().sum()/extra.square().sum())
        scalar[nm+'_thin_near_bg_cos'] = cos(components[0][sl],components[2][sl])
        start=end
    assert start==base.numel()
    return scalar


def summary(rows):
    values={k:np.array([v[k] for v in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in values.values())
    def fraction(fields):
        sums={k:float(values[k].sum()) for k in fields}
        return {k:v/sum(sums.values()) for k,v in sums.items()}
    result = {'n_batches':len(rows), 'n_tiles':len(rows)*BS,'selected_tiles':int(values['eligible_in_batch'].sum()),
              'z_l1_fractions':fraction([n+'_z_l1' for n in names]),'z_l1_by_loss':fraction(['bonus_bce_mass','bonus_dice_mass']),
              'loss_fractions':fraction(['bonus_loss_bce','bonus_loss_dice']),
              'negative_counts':{k:int((v<0).sum()) for k,v in values.items() if k.endswith('cos')},
              'median':{k:float(np.median(v)) for k,v in values.items()},
              'mean':{k:float(v.mean()) for k,v in values.items()}}
    return result


def main():
    results={'protocol':{'scope':'train only, CPU float32, frozen checkpoint parameters, batch statistics without BN updates, no optimization, no mixed precision. The same E5 epoch-60 bonuses are applied counterfactually to E1.','epoch':EPOCH,'sampled_batches':BATCHES,'checkpoints':{k:str(p.relative_to(ROOT)) for k,p in paths.items()}}}
    for tag,path in paths.items():
        m=HighResMoEUNet()
        m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        m.train().requires_grad_(False)
        m.experts[1].requires_grad_(True)
        for layer in m.modules():
            if isinstance(layer,nn.BatchNorm2d): layer.track_running_stats=False
        m.to(memory_format=torch.channels_last)
        before={n:t.clone() for n,t in m.state_dict().items()}
        records=[]
        for i,x,y,t,q in batches():
            rec=probe(m,x,y,t,q)
            rec['batch_id']=i
            records.append(rec)
            sm=summary(records)
            print(tag,i,'z L1',*[round(v,3) for v in sm['z_l1_fractions'].values()], 'dice z', round(sm['z_l1_by_loss']['bonus_dice_mass'],3), 'cos thin/ring', round(sm['median']['thin_vs_ring_bg_cos'],3), 'ratio',round(sm['median']['bonus_vs_base_l2_ratio'],3), 'cos base', round(sm['median']['bonus_base_cos'],3),flush=True)
            results[tag] = {'summary':sm, 'batches':records}
            tmp=DIR/'probe.tmp'
            tmp.write_text(json.dumps(results,indent=2,allow_nan=False))
            os.replace(tmp,DIR/'metrics.json')
        assert all(torch.equal(t,before[n]) for n,t in m.state_dict().items())


if __name__=='__main__':
    main()
