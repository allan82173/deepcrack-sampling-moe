"""S2DS training observations, disjoint patch splits, and optimizer trace."""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'crack-sampling'))
from experiment import ASSETS, Tiles, create, logits, train_step, snapshot
from evaluate import validate, test

ART = ROOT/'runs'
ART.mkdir(exist_ok=True)
CACHE = ASSETS/'epoch-feedback-v1'
CACHE.mkdir(exist_ok=True)

def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False))
    os.replace(temp, path)

def stream(path, value):
    with path.open('a') as f:
        print(json.dumps(value), file=f)

def parts():
    data = Tiles('train')
    labels = data.counts.reshape(-1,16).sum(1)>0
    rng = np.random.default_rng(20261128)
    held = np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels==v))[:round(sum(labels==v)*.20)] for v in (False,True)]))
    remaining = np.flatnonzero(~np.isin(np.arange(len(labels)),held))
    # Exclude the final evaluation patches from all updates and sampler statistics.
    pos = data.pos[np.isin(data.pos//16,remaining)]
    neg = data.neg[np.isin(data.neg//16,remaining)]
    return data, pos, neg, held, float(np.quantile(data.ft[pos,1],1/3))

def rng_for(seed, epoch, key):
    return np.random.default_rng([seed,epoch,key])

def epoch_batches(pos, neg, seed, epoch):
    # One budget epoch is one positive-pool pass with four positives per batch.
    rng = rng_for(seed,epoch,14)
    n = len(pos)//4*4
    return np.column_stack([rng.permutation(pos)[:n].reshape(-1,4),rng.choice(neg,n,replace=False).reshape(-1,4)])

def probe_ids(val):
    thin = val.pos[np.argsort(val.ft[val.pos,1])[:40]]
    return np.r_[thin[::8],val.neg[:3]]

@torch.no_grad()
def probe(model, val, ids):
    model.eval()
    y = torch.from_numpy(val.y[ids]).to('mps').bool()
    score = logits(model,val.inputs(ids)).sigmoid()
    out = [float(score[y].mean()),float(score[~y].mean())]
    model.train()
    return out

def capture(model):
    p = dict(model.named_parameters())
    names = ['decode_head.classifier.weight','segformer.encoder.patch_embeddings.0.proj.weight']
    return {n:p[n].detach().clone() for n in names}

def delta(model, old):
    p=dict(model.named_parameters())
    return {n:float(torch.linalg.vector_norm(p[n].detach()-v)/torch.linalg.vector_norm(v).clamp_min(1e-10)) for n,v in old.items()}

def one_step(model,opt,data,val,idx,batch,audit):
    if audit:
        before = probe(model,val,idx)
        old = capture(model)
    loss = train_step(model,opt,data,batch)
    if not np.isfinite(loss).all():
        raise FloatingPointError('nonfinite training loss')
    if not audit: return loss,None
    after = probe(model,val,idx)
    return loss,dict(relative_update=delta(model,old),probe_before=before,probe_after=after)

def run_warm(seed, epochs, stable_after=None):
    data,pos,neg,held,cut=parts()
    val=Tiles('val')
    idx=probe_ids(val)
    m,opt=create(seed)
    assert torch.backends.mps.is_available() and next(m.parameters()).device.type=='mps'
    prefix=f'warm-{seed}'
    checkpoints=[CACHE/f'{prefix}-{ep}.pt' for ep in range(1,epochs+1)]
    records=[]
    path=ART/f'{prefix}.json'
    if path.exists(): records=json.loads(path.read_text())
    common_time=0.
    for ep,ck in enumerate(checkpoints,1):
        if ck.exists() and len(records)>=ep:
            if ep==epochs: return
            initial=torch.load(ck,map_location='cpu',weights_only=False)
            m.load_state_dict(initial['m']); opt.load_state_dict(initial['o'])
            common_time=records[ep-1]['time']
            continue
        if stable_after is not None and ep>stable_after:
            for group in opt.param_groups: group["lr"]=.000075
        m.train();torch.manual_seed(seed*1000+ep)
        begin=time.monotonic()
        batches=epoch_batches(pos,neg,seed,ep)
        losses=[];audits=[]
        for i,b in enumerate(batches):
            loss,a=one_step(m,opt,data,val,idx,b,i==0 or i==len(batches)-1)
            losses.extend(loss.tolist())
            if a: audits.append(dict(step=i,**a))
        common_time+=time.monotonic()-begin
        th,metrics=validate(m,val,cut)
        hist=(batches[:,:4].ravel(),np.array(losses))
        tmp=ck.with_suffix('.tmp')
        torch.save(dict(m=snapshot(m),o=opt.state_dict(),hist=hist),tmp)
        os.replace(tmp,ck)
        np.savez_compressed(ART/f'{prefix}-{ep}.npz',batches=batches,loss=losses)
        records.append(dict(epoch=ep,time=common_time,val=metrics,threshold=th,audits=audits))
        write(path,records)
        print(prefix,ep,metrics,'seconds',round(common_time,2),flush=True)

if __name__=='__main__':
    run_warm(int(sys.argv[1]),int(sys.argv[2]))
