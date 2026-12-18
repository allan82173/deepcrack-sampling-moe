import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'crack-sampling'))
from experiment import Tiles, create, snapshot, ASSETS, DEV
from evaluate import validate, test

DEV_SEEDS=(17,29,43)
CONF_SEEDS=(61,73,89,101,113)
ARMS=('random','high','foreground','progress','relative','alignment')
CACHE=ASSETS/'matched-replay'
CACHE.mkdir(exist_ok=True)

def save(path, value):
    path.write_text(json.dumps(value,indent=1))

def split(data):
    image_positive=data.counts.reshape(-1,16).sum(1)>0
    rng=np.random.default_rng(20261126)
    held=np.sort(np.concatenate([rng.permutation(np.flatnonzero(image_positive==flag))[:round((image_positive==flag).sum()/4)] for flag in (True,False)]))
    keep=~np.isin(np.arange(len(data.counts))//16,held)
    pos=data.pos[keep[data.pos]]
    neg=data.neg[keep[data.neg]]
    cutoff=float(np.quantile(data.ft[pos,1],1/3))
    return held,pos,neg,cutoff

def exposure(seed,pos,neg,wide):
    rng=np.random.default_rng([seed,501])
    pool=rng.permutation(pos)
    probes=pool[:192].reshape(4,48)
    fresh=pool[192:384].reshape(4,48)
    initial=pool[384:432]
    bg=rng.choice(neg,768,replace=False).reshape(4,48,4)
    return probes,fresh,initial,bg

def scores(hist, data, cutoff):
    ids, first, last, fg, gradients, background = hist
    area=data.counts[ids]
    quartile=np.minimum(3,((rankdata(area,method='ordinal')-1)//12).astype(int))
    rel=np.zeros(48)
    for q in range(4):
        use=quartile==q
        rel[use]=rankdata(last[use]) / use.sum()
    thin=data.ft[ids,1]<=cutoff
    # Leave own entire parent patch out of the positive reference.
    ref=[]
    for i in range(48):
        use=thin & (ids//16!=ids[i]//16)
        if not use.any(): use=ids//16!=ids[i]//16
        ref.append((gradients[use].mean(0)+background)/2)
    alignment=np.einsum('ij,ij->i',gradients,ref)
    return dict(high=last,foreground=fg,progress=first-last,relative=rel,alignment=alignment)

def step(m,opt,d,ids,features):
    opt.zero_grad(set_to_none=True)
    y=torch.from_numpy(d.y[ids]).to(DEV).float()
    low=m(d.inputs(ids)).logits
    low.retain_grad()
    z=F.interpolate(low,size=y.shape[-2:],mode='bilinear',align_corners=False)[:,0]
    p=z.sigmoid()
    b=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean((1,2))
    loss=b+1-(2*(p*y).sum((1,2))+1)/(p.sum((1,2))+y.sum((1,2))+1)
    loss.mean().backward()
    with torch.no_grad():
        fg=(F.softplus(-z)*y).sum((1,2))/y.sum((1,2)).clamp_min(1)
        grad=low.grad.detach().flatten(2)*len(ids)
        feats=features[0].flatten(2)
        g=torch.cat([torch.bmm(feats,grad.transpose(1,2)).squeeze(2),grad.sum(2)],1)
        row=torch.cat([loss.detach()[:,None],fg[:,None],g],1)
    opt.step()
    torch.mps.synchronize()
    return row.cpu().numpy()

def block(m,opt,d,seed,b,arm,wide,hist,plan,cutoff,features):
    start=time.perf_counter()
    probes,fresh,initial,bg=plan
    rng=np.random.default_rng([seed,b,844])
    # Random tie-break and same permutation of selected identities across slots.
    shuffled=rng.permutation(48)
    if b:
        sc=scores(hist,d,cutoff)
        order=shuffled if arm=='random' else shuffled[np.argsort(-sc[arm][shuffled],kind='stable')]
        chosen=hist[0][np.sort(order[:16])]
        repeat=np.tile(rng.permutation(chosen),3)
    else:
        repeat=initial
    new=fresh[b] if (wide or b==0) else np.tile(fresh[b,:24],2)
    probes_at=np.concatenate((probes[b],probes[b])).reshape(48,2)
    # Each pair moves to exactly the same position 24 updates later.
    ids=np.column_stack((probes_at,new,repeat,bg[b]))
    torch.manual_seed(seed*100+b)
    seen=np.stack([step(m,opt,d,batch,features) for batch in ids])
    lo=seen[:24,:2,0].reshape(48)
    hi=seen[24:,:2].reshape(48,-1)
    hist=(probes[b],lo,hi[:,0],hi[:,1],hi[:,2:],seen[:,4:,2:].mean((0,1)))
    return hist,time.perf_counter()-start,ids

def fit(seed, arms, stage, train, pos, neg, cutoff):
    m,opt=create(seed)
    m.train()
    features=[None]
    def cache_features(module,args): features[0]=args[0].detach()
    hook=m.decode_head.classifier.register_forward_pre_hook(cache_features)
    plan=exposure(seed,pos,neg,True)
    history,warm_sec,warm_ids=block(m,opt,train,seed,0,'random',True,None,plan,cutoff,features)
    base=snapshot(m)
    opt_base=copy.deepcopy(opt.state_dict())
    order=np.random.default_rng(seed+55).permutation(len(arms))
    for idx in order:
        arm,wide=arms[idx]
        key=f'{stage}-{seed}-{arm}-{"wide" if wide else "narrow"}'
        m.load_state_dict(base)
        opt.load_state_dict(copy.deepcopy(opt_base))
        h=history
        path_ids=[warm_ids]
        secs=[]
        for b in (1,2,3):
            h,t,ids=block(m,opt,train,seed,b,arm,wide,h,plan,cutoff,features)
            path_ids.append(ids)
            secs.append(t)
        trace=np.concatenate(path_ids)
        assert trace.shape==(192,8)
        unique,freq=np.unique(trace[:,:4],return_counts=True)
        freqs,counts=np.unique(freq,return_counts=True)
        histogram=dict(zip(map(int,freqs),map(int,counts)))
        assert histogram==({1:240,2:144,5:48} if wide else {1:96,2:216,5:48}),histogram
        assert len(np.unique(trace[:,4:]))==768
        np.savez_compressed(ROOT/f'{key}-schedule.npz',ids=trace)
        torch.save(snapshot(m),CACHE/f'{key}.pt')
        save(ROOT/f'{key}-fit.json',dict(key=key,total_seconds=warm_sec+sum(secs),branch_seconds=sum(secs),histogram=histogram,unique=len(unique),updates=192))
        print('fit',key,round(sum(secs),1),flush=True)
    hook.remove()

def eval_keys(keys,val,cutoff,extras):
    for key in keys:
        seed=int(key.split('-')[1])
        m,_=create(seed)
        m.load_state_dict(torch.load(CACHE/f'{key}.pt',weights_only=True))
        th,valid=validate(m,val,cutoff)
        record=dict(val=valid,threshold=th)
        for name,d in extras.items():
            metrics,rows=test(m,d,cutoff,th)
            record[name]=dict(metrics=metrics,rows=rows)
        save(ROOT/f'{key}-score.json',record)
        print('evaluated',key,flush=True)

def main():
    train=Tiles('train')
    val=Tiles('val')
    held,pos,neg,cutoff=split(train)
    save(ROOT/'split.json',dict(holdout_indices=held.tolist(),width_cutoff=cutoff))
    args=sys.argv[1:]
    if args==['dev']:
        for seed in DEV_SEEDS:
            fit(seed,[(a,True) for a in ARMS],'dev',train,pos,neg,cutoff)
        keys=[f'dev-{s}-{a}-wide' for s in DEV_SEEDS for a in ARMS]
        eval_keys(keys,val,cutoff,{})
        means={}
        for a in ARMS:
            rows=[json.loads((ROOT/f'dev-{s}-{a}-wide-score.json').read_text())['val'] for s in DEV_SEEDS]
            means[a]={k:float(np.mean([v[k] for v in rows])) for k in rows[0]}
        winner=max(ARMS[1:],key=lambda a:(means[a]['thin_recall'],means[a]['iou']))
        save(ROOT/'selection.json',dict(winner=winner,means=means))
    elif args==['confirm']:
        win=json.loads((ROOT/'selection.json').read_text())['winner']
        arms=list(dict.fromkeys([('random',True),('high',True),(win,True),('random',False),('high',False)]))
        for seed in CONF_SEEDS:
            fit(seed,arms,'conf',train,pos,neg,cutoff)
        d=Tiles('train')
        ix=(held[:,None]*16+np.arange(16)).ravel()
        d.x,d.y,d.ft,d.counts=d.x[ix],d.y[ix],d.ft[ix],d.counts[ix]
        keys=[f'conf-{s}-{a}-{"wide" if w else "narrow"}' for s in CONF_SEEDS for a,w in arms]
        eval_keys(keys,val,cutoff,{'holdout':d,'official':Tiles('test')})
if __name__=='__main__':main()
