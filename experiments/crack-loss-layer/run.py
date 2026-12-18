import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from layer import Ranker

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'crack-sampling'))
from experiment import ASSETS, DEV, Tiles, create, logits, train_step, snapshot
from evaluate import validate,test

SEEDS=(127,139,151,163,179)
ARMS=('random','match','learned')
CACHE=ASSETS/'loss-layer'
CACHE.mkdir(exist_ok=True)

def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=1))

def partition(d):
    rng=np.random.default_rng(20261127)
    n=(d.counts.reshape(-1,16)>0).sum(1)
    strata=[np.flatnonzero((n>0)==f) for f in (False,True)]
    held=np.sort(np.concatenate([rng.permutation(a)[:round(len(a)/4)] for a in strata]))
    rest=rng.permutation(np.setdiff1d(np.arange(len(n)),held))
    sets=[[] for _ in range(5)]
    load=np.zeros(5)
    for i in rest[np.argsort(-n[rest],kind='stable')]:
        j=min(range(5),key=lambda j:(load[j],len(sets[j])))
        sets[j].append(int(i))
        load[j]+=n[i]
    assert len(set.union(*(set(g) for g in sets),set(held)))==len(n)
    cutoff=np.quantile(d.ft[d.pos[~np.isin(d.pos//16,held)],1],1/3)
    return held,sets,float(cutoff)

def panel(d,group,rng,pos=True):
    ids=d.pos if pos else d.neg
    return rng.choice(ids[np.isin(ids//16,group)],128 if pos else 192,replace=False)

def actual(m,d,ids):
    m.eval()
    values=[]
    with torch.inference_mode():
        for start in range(0,len(ids),16):
            sub=ids[start:start+16]
            y=torch.from_numpy(d.y[sub]).to(DEV).float()
            z=logits(m,d.inputs(sub))
            p=z.sigmoid()
            loss=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean((1,2))+1-(2*(p*y).sum((1,2))+1)/(p.sum((1,2))+y.sum((1,2))+1)
            values.extend(loss.cpu().tolist())
    assert np.isfinite(values).all()
    return np.asarray(values)

def choices(fit,x,seed,b):
    rng=np.random.default_rng([seed,b,541])
    shuffled=rng.permutation(len(x))
    score=fit.predict(x)
    return {'random':shuffled[:32], 'match':fit.matched(x,rng.permutation(32)),
            'learned':shuffled[np.argsort(-score[shuffled],kind='stable')[:32]]},score

def schedule(pos,neg,selected,seed,b):
    # Map sorted unique local IDs to equivalent repeat slots in every arm.
    bucket=np.repeat(np.sort(selected),2)
    all_pos=np.concatenate((pos,pos[bucket]))
    perm=np.random.default_rng([seed,b,289]).permutation(192)
    return np.column_stack((all_pos[perm].reshape(-1,4),neg.reshape(-1,4)))

def learn(m,opt,d,ids,seed,b):
    m.train()
    torch.manual_seed(seed*100+b)
    for batch in ids:train_step(m,opt,d,batch)

def setup(d,seed,groups):
    rng=np.random.default_rng(seed)
    donors=panel(d,groups[0],rng)
    panels=[(panel(d,g,rng),panel(d,g,rng,False)) for g in groups[1:]]
    return donors,panels

def warm(d,seed,groups):
    donors,panels=setup(d,seed,groups)
    pos,neg=panels[0]
    ids=schedule(pos,neg,np.random.default_rng(seed).permutation(128)[:32],seed,0)
    m,opt=create(seed)
    start=time.perf_counter()
    learn(m,opt,d,ids,seed,0)
    elapsed=time.perf_counter()-start
    torch.save({'m':snapshot(m),'o':opt.state_dict()},CACHE/f'warm-{seed}.pt')
    return m,elapsed

def phase1():
    d,v=Tiles('train'),Tiles('val')
    held,groups,cut=partition(d)
    save('partition.json',dict(holdout=held.tolist(),groups=groups,thin_cutoff=cut))
    for s in SEEDS:
        donors,_=setup(d,s,groups)
        m,sec=warm(d,s,groups)
        dl=actual(m,d,donors)
        ranker=Ranker().fit(d.ft[donors],dl,donors//16)
        score=ranker.predict(v.ft[v.pos])
        truth=actual(m,v,v.pos)
        np.savez(ROOT/f'predict-{s}.npz',ids=v.pos,scores=score,loss=truth,area=v.ft[v.pos,0],donors=donors,donor_loss=dl,beta=ranker.beta,warm_seconds=sec)
        print('prediction',s,len(score),flush=True)

def phase2(image_only=False):
    d=Tiles('train')
    held,groups,cut=partition(d)
    features=np.load(CACHE/"rgb-train.npy") if image_only else d.ft
    for si,s in enumerate(SEEDS):
        donors,panels=setup(d,s,groups)
        m,opt=create(s)
        initial=torch.load(CACHE/f'warm-{s}.pt',map_location='cpu',weights_only=True)
        for arm in (("rgb",) if image_only else np.roll(ARMS,si)):
            m.load_state_dict(initial['m'])
            opt.load_state_dict(copy.deepcopy(initial['o']))
            trace=[]; audit=[]; secs=[]; diagnostics=[]
            for b in (1,2,3):
                pos,neg=panels[b]
                start=time.perf_counter()
                losses=actual(m,d,donors)
                ranker=Ranker().fit(features[donors],losses,donors//16)
                options,score=choices(ranker,features[pos],s,b)
                if image_only:options["rgb"]=options["learned"]
                ids=schedule(pos,neg,options[arm],s,b)
                diagnostics.append(time.perf_counter()-start)
                # A prospective audit: measure outcome only after all three selections are locked.
                audit_start=time.perf_counter()
                receiver_loss=actual(m,d,pos)
                audit_secs=time.perf_counter()-audit_start
                learn(m,opt,d,ids,s,b)
                secs.append(time.perf_counter()-start-audit_secs)
                trace.append(ids)
                audit.append(dict(donors=donors.tolist(),observed_loss=losses.tolist(),receiver_audit_loss=receiver_loss.tolist(),audit_seconds=audit_secs,receiver=pos.tolist(),score=score.tolist(),beta=ranker.beta.tolist(),selected=pos[options[arm]].tolist()))
            warm_ids=schedule(*panels[0],np.random.default_rng(s).permutation(128)[:32],s,0)
            trace=np.concatenate([warm_ids,*trace])
            np.save(ROOT/f'{s}-{arm}-ids.npy',trace)
            save(f'{s}-{arm}-fit.json',dict(block_seconds=secs,diagnostic_seconds=diagnostics,audit=audit))
            torch.save(snapshot(m),CACHE/f'{s}-{arm}.pt')
            print('trained',s,arm,round(sum(secs),2),flush=True)

def evaluate(arms=ARMS):
    d,v,official=Tiles('train'),Tiles('val'),Tiles('test')
    held,_,cut=partition(d)
    ix=(16*held[:,None]+np.arange(16)).ravel()
    d.x,d.y,d.ft,d.counts=d.x[ix],d.y[ix],d.ft[ix],d.counts[ix]
    for s in SEEDS:
        for arm in arms:
            m,_=create(s)
            m.load_state_dict(torch.load(CACHE/f'{s}-{arm}.pt',map_location='cpu',weights_only=True))
            threshold,valid=validate(m,v,cut)
            out={'validation':valid,'threshold':threshold}
            for part,data in [('holdout',d),('official',official)]:
                metrics,rows=test(m,data,cut,threshold)
                out[part]=dict(metrics=metrics,rows=rows)
            save(f'{s}-{arm}-test.json',out)
            print('tested',s,arm,flush=True)
if __name__=='__main__':
    {'prediction':phase1,'train':phase2,'evaluate':evaluate}[sys.argv[1]]()
