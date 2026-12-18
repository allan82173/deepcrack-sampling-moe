"""Maximize distinct repeated photos under the actual hard-control slots and matching rules."""
from pathlib import Path
import sys
import shutil
import numpy as np
import torch
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
import study

def schedule(policy, seed, ep, bank, grads, last, ft, model, opt, train):
    base=study.rng(seed,ep,9).permutation(study.N)
    pos=np.argsort(base)
    with np.load(study.RUNS/f'{seed}-guided'/f'select-{ep:02}.npz') as z:
        c,sc=z['candidates'],z['scores']
    with np.load(study.RUNS/f'{seed}-hard'/f'select-{ep:02}.npz') as z:
        a,h=z['dropped'],z['added']
    hi=sc>=np.quantile(sc,.75); pool=c[hi];band=np.full(study.N,-1)
    band[pool]=np.searchsorted(np.quantile(sc[hi],[.25,.5,.75]),sc[hi])
    edge=[]
    for j,r in enumerate(a):
        ok=pool[(band[pool]==band[h[j]])&(pool//8!=r//8)&(pos[pool]//16!=pos[r]//16)&(abs(ft[pool,0]/ft[r,0]-1)<=.05)]
        edge.extend((j,t) for t in ok)
    j,t=np.asarray(edge).T; tiles,ti=np.unique(t,return_inverse=True)
    photos,pi=np.unique(t//8,return_inverse=True)
    n=len(j); k=len(a); m=len(tiles); p=len(photos)
    row=np.r_[j,k+ti,k+m+pi,k+m+np.arange(p)]
    col=np.r_[np.tile(np.arange(n),3),n+np.arange(p)]
    A=coo_matrix((np.r_[np.ones(2*n),-np.ones(n),np.ones(p)],(row,col)),shape=(k+m+p,n+p)).tocsr()
    cost=np.r_[(t!=h[j]).astype(float)+study.rng(seed,ep,455).uniform(0,0.1/n,n),-np.full(p,k+1.)]
    sol=milp(cost,integrality=np.ones(n+p),bounds=Bounds(0,1),constraints=LinearConstraint(A,np.r_[np.ones(k),np.zeros(m),np.full(p,-np.inf)],np.r_[np.ones(k+m),np.zeros(p)]),options={'mip_rel_gap':0})
    assert sol.success
    use=sol.x[:n]>.5
    b=np.empty(k,int);b[j[use]]=t[use]
    ids=base.copy();ids[pos[a]]=b
    assert len(set(b))==k and np.array_equal(np.where(np.bincount(ids,minlength=study.N)==2)[0],np.sort(b))
    assert len(set(b//8))>=len(set(h//8)) and np.array_equal(band[b],band[h])
    return ids,np.full(study.N,.5),dict(dropped=a,added=b,baseline_added=h)
if __name__=='__main__':
    assert torch.backends.mps.is_available()
    study.schedule=schedule
    for seed in study.SEEDS:
        for limit in (15,45,60):
            torch.manual_seed(seed)
            study.run(seed,'diverse',limit)
            if limit!=60:
                f=OUT/f'{seed}-state-{limit}.pt'
                if not f.exists():
                    ck=study.RUNS/f'{seed}-diverse'/'latest.pt'
                    assert torch.load(ck,map_location='cpu',weights_only=False)['epoch']==limit
                    shutil.copyfile(ck,f)
