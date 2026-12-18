"""Replay E5 tile weights on frozen E1/E5 B logits. CPU, train tiles only, no optimization.
These are not historical gradients: logged policy scalars are paired with final, unaugmented, eval-mode logits.
"""
import sys, time, csv, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from train_moe_v2 import HighResMoEUNet, dilate3, thin_ring_loss, load
torch.set_num_threads(2)
X,Y,T=load('train')
bonuses=np.stack([np.load(ROOT/f'expert_b/policy-{e:02d}.npz')['bonus'] for e in range(2,61)]).astype(np.float64)
weights={'plain_aux':np.ones(len(T)), 'bonus_e60':bonuses[-1], 'bonus_avg':bonuses.mean(0)}
ckpts={'e5':ROOT/'expert_b/final.pt','e1':ROOT/'followup/1201-e1-w6-uniform/final.pt'}
names=['thin','ring_thick','ring_bg','outside_thick','outside_bg']
summary={}
for tag,path in ckpts.items():
    start=time.time()
    m=HighResMoEUNet().to('cpu').eval().requires_grad_(False)
    m.load_state_dict(torch.load(path, map_location='cpu',weights_only=True))
    arrays=[]
    for i in range(0,len(T),8):
        x,y,t=(torch.from_numpy(a[i:i+8].copy()).to(torch.float32) for a in (X,Y,T))
        with torch.no_grad():
            z=m(x.permute(0,3,1,2)/255,return_aux=True)[2]
        assert z.device.type=='cpu' and not z.requires_grad
        ring=dilate3(t)
        w=1.0+5.0*ring
        p=z.sigmoid()
        den=p.sum((1,2),keepdim=True)+y.sum((1,2),keepdim=True)+1.
        num=2.*(p*y).sum((1,2),keepdim=True)+1.
        bce_grad=w*(p-y)/(y.shape[1]*y.shape[2])
        dice_grad=p*(1-p)*(num/den-2*y)/den
        if i==0:
            # Verify the closed form at logits only. No model is differentiated or updated.
            v=z.detach().requires_grad_(True)
            g=torch.autograd.grad(thin_ring_loss(v,y,w).sum(),v)[0]
            torch.testing.assert_close(g,bce_grad+dice_grad,rtol=2e-5,atol=1e-9)
        thin=t.bool()
        r=ring.bool()
        fg=y.bool()
        regions=[thin, r&fg&~thin,r&~fg, ~r&fg, ~r&~fg]
        arrays.append(np.stack([np.stack([(grad.abs()*mask).sum((1,2)).numpy() for mask in regions],1)
                             for grad in (bce_grad,dice_grad,bce_grad+dice_grad)],1))
    grad=np.concatenate(arrays).astype(float)
    assert grad.shape==(2160,3,5) and np.isfinite(grad).all()
    np.testing.assert_allclose(grad[:,0]+grad[:,1],grad[:,2],atol=1e-6,rtol=1e-5)
    np.save(OUT/f'{tag}_grad_by_tile.npy',grad)
    s={}
    for name,weight in weights.items():
        a=np.einsum('i,ijk->jk',weight,grad)
        d={}
        for row,type_ in zip(a,('bce','dice','both')):
            d[type_]={'pct':dict(zip(names,100*row/row.sum())),
                     'outside_pct':float(100*row[3:].sum()/row.sum()),
                     'abs_grad_including_B_aux_0_15_sum':float(.15*row.sum())}
        s[name]=d
    summary[tag]=s
    print(tag, 's',round(time.time()-start,2),flush=True)
    for k,v in s.items():print(k,'BCE outside',v['bce']['outside_pct'],'Dice outside',v['dice']['outside_pct'],'both',v['both'],flush=True)
    (OUT/'logit_audit.json').write_text(json.dumps(dict(
        method='Frozen eval-mode B, CPU, full train-only 2160 crops without augmentation. Epoch 60 or average E5 bonus. Partition sum of absolute BCE and Dice gradients at B logits before minibatch mean. Historical training gradients and gradients of model parameters are not inferred.',
        models=summary),indent=2,allow_nan=False)+'\n')
