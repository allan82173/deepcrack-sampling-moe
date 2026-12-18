"""CPU reconstruction of each AdamW step of the 17-coefficient classifier after warm-up."""
from pathlib import Path
import json
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
RUNS=OUT.parent/'runs'


def array(v):
    return v.detach().cpu().double().numpy().ravel()


def head(model):
    return np.concatenate([array(model[key]) for key in ('out.weight','out.bias')])


def cosine(x,y):
    den=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.sum(x*y,axis=-1)/np.maximum(den,1e-30)


def reconstruct(seed,policy):
    warm=torch.load(RUNS/f'{seed}-warm.pt',map_location='cpu',weights_only=False)
    theta=head(warm['model']); initial=theta.copy(); group=warm['opt']['param_groups'][0]
    states=[warm['opt']['state'][i] for i in group['params'][-2:]]
    m,v=[np.concatenate([array(s[name]) for s in states]) for name in ('exp_avg','exp_avg_sq')]
    beta1,beta2=group['betas']
    folder=RUNS/f'{seed}-{policy}'
    gradients=[]; updates=[];coverage=[]; validations={}
    for epoch in range(2,61):
        with np.load(folder/f'epoch-{epoch:02d}.npz') as f:
            g=f['head_grad'].reshape(135,16,17).astype(float).mean(1)
            ids=f['ids'].reshape(135,16)
        gradients.extend(g); coverage.extend(ids)
        for idx,g_t in enumerate(g):
            step=(epoch-1)*135+idx+1
            lr=.001*(.5+.5*np.cos(np.pi*(step-100)/(60*135-100)))
            m=beta1*m+(1-beta1)*g_t; v=beta2*v+(1-beta2)*g_t*g_t
            u=-lr*(m/(1-beta1**step)/(np.sqrt(v/(1-beta2**step))+group['eps'])+group['weight_decay']*theta)
            theta+=u; updates.append(u)
        if epoch in (5,15,30,60):
            truth=head(torch.load(folder/f'weights-{epoch}.pt',map_location='cpu',weights_only=True))
            validations[epoch]=dict(l2_parameter_error=np.linalg.norm(theta-truth),
                                    relative_to_displacement=np.linalg.norm(theta-truth)/np.linalg.norm(truth-initial),
                                    max_coord_error=np.max(np.abs(theta-truth)))
    return np.array(gradients),np.array(updates),np.array(coverage),validations


if __name__=='__main__':
    out={}
    for seed in (307,919):
        a,u,ids,va=reconstruct(seed,'random'); b,w,jds,vb=reconstruct(seed,'guided')
        np.savez_compressed(OUT / f'head-steps-{seed}.npz',
                            step=np.arange(136,8101),
                            random_gradient=a.astype('float32'), guided_gradient=b.astype('float32'),
                            random_update=u.astype('float32'), guided_update=w.astype('float32'),
                            exchanged_slots=(ids!=jds).sum(axis=1))
        result={'validation':{'random':va,'guided':vb},'windows':{}}
        for lo,hi in [(2,2),(3,5),(6,15),(16,30),(31,59)]:
            start=(lo-2)*135; stop=(hi-1)*135; sub=slice(start,stop)
            changed=(ids[sub]!=jds[sub]).any(1)
            row={}
            for name,mask in [('unchanged',~changed),('swapped',changed)]:
                raw=cosine(a[sub][mask],b[sub][mask]); updates=cosine(u[sub][mask],w[sub][mask])
                row[name]=dict(n=int(mask.sum()), raw_median=float(np.median(raw)),update_median=float(np.median(updates)),
                               raw_opposed=float(np.mean(raw<0)),update_opposed=float(np.mean(updates<0)))
            result['windows'][f'{lo}-{hi}']=row
        out[seed]=result;print(seed,result)
    (OUT/'head-replay.json').write_text(json.dumps(out,indent=1,allow_nan=False))
