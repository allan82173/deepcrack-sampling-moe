import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

from model import UNet

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'crack-loss-layer'))
from layer import Ranker

CACHE=Path('/tmp/deepcrack-feedback-v1')
RUNS=ROOT/'runs'
N=2160
BS=16
SEEDS=(307,919)
POLICIES=('random','hard','guided')
LOSS_SCALE=128
torch.set_num_threads(3)


def dump(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    os.replace(tmp,path)


def rng(seed,epoch,key):
    return np.random.default_rng([seed,epoch,key])


def data(part):
    return tuple(np.load(CACHE/f'{part}-{x}.npy',mmap_mode='r') for x in ('x','y','thin'))


def batch(ds,ids,thin=False):
    x=torch.from_numpy(ds[0][ids]).to('mps').permute(0,3,1,2).contiguous().float()/255
    y=torch.from_numpy(ds[1][ids]).to('mps').float()
    if thin:return x,y,torch.from_numpy(ds[2][ids]).to('mps').float()
    return x,y


def loss_terms(z,y):
    p=z.sigmoid()
    bce=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean((1,2))
    num=2*(p*y).sum((1,2))+1
    den=p.sum((1,2))+y.sum((1,2))+1
    return bce+1-num/den,p,num,den


@torch.no_grad()
def head_gradient(x,dz):
    return torch.cat((torch.bmm(x.detach().float().flatten(2),dz.flatten(1).unsqueeze(2)).squeeze(2),dz.sum((1,2))[:,None]),1)


@torch.no_grad()
def ref_vectors(m,opt,train,ft,parents,seed,ep):
    m.eval()
    vectors=[];rr=rng(seed,ep,81); parents=rr.permutation(parents); refs=[]
    for sub in np.array_split(parents,2):
        ids=np.flatnonzero(np.isin(np.arange(N)//8,sub) & (ft[:,1]>.05))
        panel=rr.choice(ids, min(16,len(ids)),replace=False);refs.append(panel.tolist())
        x,y,t=batch(train,panel,True)
        with torch.autocast('mps',dtype=torch.float16):z,h=m(x)
        p=z.float().sigmoid()
        ring=(F.max_pool2d(y[:,None],7,1,3)[:,0]-y).clamp_min(0)
        dz=.5*((p-1)*t/t.sum().clamp_min(1)+p*ring/ring.sum().clamp_min(1))
        vectors.append(head_gradient(h,dz).sum(0).cpu().numpy())
    v=np.concatenate([opt.state[p]['exp_avg_sq'].detach().cpu().numpy().ravel() for p in (m.out.weight,m.out.bias)])
    m.train()
    return np.asarray(vectors)/(np.sqrt(v)+1e-8),refs


def schedule(policy,seed,ep,lossbank,gcache,last,ft,m,opt,train):
    rr=rng(seed,ep,9); base=rr.permutation(N); rec={}
    if ep==1 or policy=='random':return base,np.full(N,.5),rec
    if policy=='hard':
        # Yoke the ablation to the guided run's pre-selection scores and removed IDs.
        # Start from a feasible assignment. Randomly redraw within the same high-score
        # band and area window, without seeing either reference-gradient estimate.
        s=np.load(RUNS/f'{seed}-guided'/f'select-{ep:02d}.npz')
        drop=s['dropped']; assigned=s['added'].copy(); c=s['candidates'];score=s['scores']
        keep=score>=np.quantile(score,.75); pool=c[keep]; sc=score[keep]
        band=np.full(N,-1);band[pool]=np.searchsorted(np.quantile(sc,[.25,.5,.75]),sc)
        pos=np.empty(N,int);pos[base]=np.arange(N)
        free=np.ones(N,bool);free[assigned]=False
        for sweep in range(2):
            for j in rr.permutation(len(drop)):
                a=drop[j];old=assigned[j];free[old]=True
                valid=pool[free[pool] & (band[pool]==band[old]) & (pool//8!=a//8)
                           & (pos[pool]//BS!=pos[a]//BS) & (np.abs(ft[pool,0]/ft[a,0]-1)<=.05)]
                assigned[j]=rr.choice(valid);free[assigned[j]]=False
        ids=base.copy();ids[pos[drop]]=assigned
        assert len(np.unique(assigned))==len(drop) and np.array_equal(band[assigned],band[s['added']])
        return ids,np.full(N,.5),dict(dropped=drop,added=assigned,changed=np.array((assigned!=s['added']).sum()))
    allp=rr.permutation(N//8); donor,receiver=np.array_split(allp,2)
    eligible=np.flatnonzero(np.isin(np.arange(N)//8,donor)&(last==ep-1)&(ft[:,0]>0))
    train_ids=rr.choice(eligible,min(384,len(eligible)),replace=False)
    fit=Ranker().fit(ft[train_ids],lossbank[train_ids],train_ids//8)
    candidates=np.flatnonzero(np.isin(np.arange(N)//8,receiver)&(ft[:,0]>0)&(last==ep-1))
    scores=fit.predict(ft[candidates]); hi=candidates[scores>=np.quantile(scores,.75)]
    refs,panels=ref_vectors(m,opt,train,ft,donor,seed,ep)
    utility=gcache@refs.T
    positions=np.empty(N,int); positions[base]=np.arange(N)
    remaining=np.ones(N,bool); dropped=[]; added=[]; objective=[]
    cap=round(.12*(ft[:,0]>0).sum())
    for a in rr.permutation(np.setdiff1d(candidates,hi)):
        valid=hi[remaining[hi] & (hi//8!=a//8) & (positions[hi]//BS!=positions[a]//BS)
                 & (np.abs(ft[hi,0]/ft[a,0]-1)<=.05)]
        if not len(valid):continue
        gain=utility[valid]-utility[a]; robust=gain.min(1); k=robust.argmax()
        if robust[k]<=0:continue
        b=valid[k];remaining[b]=False; dropped.append(a);added.append(b);objective.append(gain[k])
        if len(added)>=cap:break
    ids=base.copy();ids[positions[dropped]]=added
    rec=dict(dropped=np.asarray(dropped,int),added=np.asarray(added,int),candidates=candidates,scores=scores,
             donor=train_ids,reference=np.array(panels),gain=np.asarray(objective))
    return ids,np.full(N,.5),rec


def snapshot(m):
    return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}


def evaluate(m,ds,threshold=None):
    m.eval()
    bins=2048; hist=np.zeros((len(ds[0]),3,bins),np.int64)
    with torch.inference_mode():
        for i in range(0,len(hist),4):
            take=np.arange(i,min(len(hist),i+4));x,y,t=batch(ds,take,True)
            with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
            q=(z.float().sigmoid()*(bins-1)).round().int().cpu().numpy()
            for k,j in enumerate(take):
                mask=ds[1][j].astype(bool);small=ds[2][j].astype(bool)
                for l,a in enumerate([~mask,mask,small]):hist[j,l]=np.bincount(q[k][a],minlength=bins)
    if threshold is None:
        bg,fg,_=hist.sum(0); fp=bg[::-1].cumsum()[::-1];tp=fg[::-1].cumsum()[::-1]
        threshold=int(np.argmax(2*tp/np.maximum(1,fg.sum()+tp+fp)))
    selected=hist[:,:,threshold:].sum(2); size=hist.sum(2)
    counts=np.concatenate([selected,size],1)
    return threshold,counts


def metrics(count):
    fp,tp,thin,bg,pos,total=count.sum(0)
    return dict(recall=float(thin/total),iou=float(tp/(pos+fp)),fpr=float(fp/bg),f1=float(2*tp/(pos+tp+fp)))


def epoch(m,opt,ds,seed,ep,ids,strength,lossbank,gcache,last,folder):
    start=time.perf_counter();m.train();torch.manual_seed(seed*100+ep)
    rr=rng(seed,ep,77); observed=[]; gs=[]
    for k in range(0,N,BS):
        key=ids[k:k+BS]; x,y=batch(ds,key)
        if rr.random()<.5:x=x.flip([-1]);y=y.flip([-1])
        if rr.random()<.5:x=x.flip([-2]);y=y.flip([-2])
        noise=torch.tensor(rr.uniform(-1,1,(BS,1,1,1)).astype('float32')*strength[k:k+BS,None,None,None].astype('float32'),device='mps')
        x=(x*(1+.2*noise)+.08*noise).clamp(0,1)
        opt.zero_grad(set_to_none=True); step=(ep-1)*(N//BS)+k//BS+1
        opt.param_groups[0]['lr']=.001*min(1,step/100)*(.5+.5*np.cos(np.pi*max(step-100,0)/(60*(N//BS)-100)))
        with torch.autocast('mps',dtype=torch.float16): z,h=m(x)
        z.retain_grad()
        val,_,_,_=loss_terms(z.float(),y)
        (val.mean()*LOSS_SCALE).backward()
        torch._foreach_mul_([param.grad for param in m.parameters()],1/LOSS_SCALE)
        with torch.no_grad():
            dz=z.grad.float()*(len(key)/LOSS_SCALE)
            gh=head_gradient(h,dz)
            if k==0:
                if not torch.isfinite(m.out.weight.grad).all():raise ValueError('nonfinite gradient')
                predicted=gh.mean(0)[:-1]; real=m.out.weight.grad.flatten()
                err=float((real-predicted).norm()/real.norm().clamp_min(1e-8))
                if err>.05:raise ValueError(f'head gradient mismatch {err}')
                head=m.out.weight.detach().clone()
        opt.step()
        if k==0:
            actual_step=float((m.out.weight.detach()-head).norm())
        observed.append(val.detach().cpu().numpy());gs.append(gh.cpu().numpy())
    losses=np.concatenate(observed);grad=np.concatenate(gs)
    if not np.isfinite(losses).all():raise FloatingPointError('training loss')
    seen,inv=np.unique(ids,return_inverse=True);n=np.bincount(inv)
    lossbank[seen]=np.bincount(inv,weights=losses)/n
    cache=np.zeros((len(seen),grad.shape[1]),np.float32);np.add.at(cache,inv,grad)
    gcache[seen]=cache/n[:,None];last[seen]=ep
    np.savez_compressed(folder/f'epoch-{ep:02d}.npz',ids=ids,loss=losses,head_grad=grad)
    return dict(loss=float(losses.mean()),head_step=actual_step,head_grad_relative_error=err,train_seconds=time.perf_counter()-start)


def run(seed,policy,limit):
    folder=RUNS/f'{seed}-{policy}';folder.mkdir(parents=True,exist_ok=True)
    state=folder/'latest.pt'
    m=UNet().to('mps');opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    bank=np.zeros(N); gc=np.zeros((N,17),dtype=np.float32);last=np.zeros(N,int)
    train=data('train'); val=data('val'); ft=np.load(CACHE/'features.npy');start=1
    common=RUNS/f'{seed}-warm.pt'
    source=state if state.exists() else (common if common.exists() else None)
    if source:
        ck=torch.load(source,map_location='cpu',weights_only=False)
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);bank,gc,last=ck['bank'];start=ck['epoch']+1
    if start>limit:return
    for ep in range(start,limit+1):
        before={n:p.detach().cpu().clone() for n,p in m.named_parameters()}; begin=time.perf_counter()
        ids,strength,rec=schedule(policy,seed,ep,bank,gc,last,ft,m,opt,train)
        selection=time.perf_counter()-begin
        info=epoch(m,opt,train,seed,ep,ids,strength,bank,gc,last,folder)
        if rec:np.savez_compressed(folder/f'select-{ep:02d}.npz',**rec)
        info.update(epoch=ep,selection_seconds=selection,unique=len(np.unique(ids)),
                    priority=len(rec.get('added',[])),positive_pixel_fraction=float(ft[ids,0].mean()),
                    movement={n:float((p.detach().cpu()-before[n]).norm()) for n,p in m.named_parameters()})
        if ep==1 or ep%5==0:
            threshold,cnt=evaluate(m,val);info.update(validation=metrics(cnt),threshold=threshold)
        dump(folder/f'log-{ep:02d}.json',info)
        ck=dict(model=snapshot(m),opt=opt.state_dict(),bank=(bank,gc,last),epoch=ep)
        tmp=state.with_suffix('.part');torch.save(ck,tmp);os.replace(tmp,state)
        if ep==1 and not common.exists():
            torch.save(ck,common)
        if ep in (5,15,30,60):torch.save(ck['model'],folder/f'weights-{ep}.pt')
        if ep==1 or ep%5==0: print(seed,policy,ep,info.get('validation'),info['priority'],round(info['train_seconds'],1),flush=True)


if __name__=='__main__':
    assert torch.backends.mps.is_available()
    for s in SEEDS:
        order=('random','guided','hard') if s==SEEDS[0] else ('guided','hard','random')
        for lim in (1,5,15,30,60):
            for pol in order:
                torch.manual_seed(s)
                run(s,pol,lim)
