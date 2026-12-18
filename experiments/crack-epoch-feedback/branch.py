"""Matched-clock training; never reads test images during search."""
import argparse
from core import *
from scipy.stats import rankdata
sys.path.insert(0,str(ROOT.parent/'crack-loss-layer'))
from layer import Ranker

FEATURE_COST=json.loads((ROOT.parent/'crack-sampling'/'data.json').read_text())['train']['feature_seconds']

def select(data, pos, base, history, seed, ep, strategy, rate, previous=None, model=None, opt=None):
    indices,loss=history
    if strategy=='random':
        return base,{}
    rng=rng_for(seed,ep,165)
    # Choose an epoch-specific donor side independently of observed losses.
    parents=rng.permutation(np.unique(pos//16))
    donor_parents=parents[:len(parents)//2]
    keep=np.isin(indices//16,donor_parents)
    ids,inv=np.unique(indices[keep],return_inverse=True)
    observed=np.bincount(inv,weights=loss[keep])/np.bincount(inv)
    x=data.ft[ids]
    if strategy in ('residual','moderate','progress'):
        # Remove loss explained by crack area; rank examples against similar coverage.
        splits=np.array_split(np.argsort(x[:,0],kind='stable'),8)
        target=np.empty(len(x))
        for group in splits: target[group]=rankdata(observed[group])/(len(group)+1)
        if strategy=='progress' and previous is not None:
            prev_ids,prev_loss=previous
            uid,ix=np.unique(prev_ids,return_inverse=True)
            avg=np.bincount(ix,weights=prev_loss)/np.bincount(ix)
            common,cur,prev=np.intersect1d(ids,uid,return_indices=True)
            gain=np.full(len(ids),.5)
            if len(common)>8:
                # Ordinal changes in difficulty suppress global loss/scale shifts.
                trend=rankdata(avg[prev])/(len(prev)+1)-rankdata(observed[cur])/(len(cur)+1)
                gain[cur]=rankdata(trend)/(len(trend)+1)
            target=np.sqrt(target*(.25+.75*gain))
    else: target=observed
    ranker=Ranker().fit(x,target,ids//16)
    flat=base[:,:4].copy().ravel()
    recv=np.flatnonzero(~np.isin(flat//16,donor_parents))
    shuffled=rng.permutation(recv)
    n=min(round(rate*len(flat)),len(recv)//2)
    remove=shuffled[:n]
    pool=shuffled[n:]
    score=ranker.predict(data.ft[flat[pool]])
    detail={}
    if strategy in ('gradient','gradient_shuffle'):
        from transfer_gradient import derivative_score
        ref=ids[ranker.hard]
        ref=ref[np.linspace(0,len(ref)-1,min(32,len(ref)),dtype=int)]
        # Only training parents on the donor side may supply background reference.
        bg=data.neg[np.isin(data.neg//16,donor_parents)]
        bg=rng.choice(bg,len(ref),replace=False)
        score,detail=derivative_score(model,opt,data,ref,bg,flat[pool])
    if strategy in ('shuffle','gradient_shuffle'): score=rng.permutation(score)
    if strategy=='moderate':
        score=-np.abs(rankdata(score)/len(score)-.78)
    chosen=pool[np.argsort(-score,kind='stable')[:n]].copy()
    # Place duplicates in a different batch; preserve original selected ID multiset.
    for j in range(n):
        if remove[j]//4==chosen[j]//4:
            swaps=np.flatnonzero((chosen//4!=remove[j]//4)&(remove//4!=chosen[j]//4))
            k=rng.choice(swaps)
            chosen[j],chosen[k]=chosen[k],chosen[j]
    trace=dict(donors=ids.tolist(),observed=observed.tolist(),hard=ids[ranker.hard].tolist(),
               coefficients=ranker.beta.tolist(),added=flat[chosen].tolist(),dropped=flat[remove].tolist(),derivative=detail)
    assert not np.intersect1d(flat[chosen]//16, ids//16).size
    flat[remove]=flat[chosen].copy()
    out=base.copy();out[:,:4]=flat.reshape(-1,4)
    return out,trace

def run(seed,warm,policy,rate,seconds,label,lr_factor=1.):
    folder=ART/label;folder.mkdir(parents=True,exist_ok=True)
    done=folder/'result.json'
    if done.exists():return json.loads(done.read_text())
    if (folder/'trace.jsonl').exists():
        partial=ART/'interrupted'
        partial.mkdir(exist_ok=True)
        folder.rename(partial/f'{label}-{time.time_ns()}')
        folder.mkdir()
    d,pos,neg,held,cut=parts(); val=Tiles('val'); idx=probe_ids(val)
    warmck=CACHE/f'warm-{seed}-{warm}.pt'
    if not warmck.exists():run_warm(seed,warm)
    init=torch.load(warmck,map_location='cpu',weights_only=False)
    m,opt=create(seed);m.load_state_dict(init['m']);opt.load_state_dict(init['o'])
    history=init['hist'];del init
    for group in opt.param_groups: group['lr']=.0003*lr_factor
    torch.mps.synchronize()
    warm_metrics=json.loads((ART/f'warm-{seed}.json').read_text())[warm-1]
    retain=label.startswith('s') and seed>=1009
    best=dict(time=0.,epoch=warm,validation=warm_metrics['val'],threshold=warm_metrics['threshold'])
    best_state=snapshot(m) if retain else None
    start=time.monotonic()
    paid=FEATURE_COST if policy!='random' else 0.
    ep=warm;steps=0;previous=None
    if warm>1 and policy=='progress':
        prior=np.load(ART/f'warm-{seed}-{warm-1}.npz')
        previous=(prior['batches'][:,:4].ravel(),prior['loss'])
    while time.monotonic()-start+paid<seconds:
        ep+=1;m.train();torch.manual_seed(seed*1000+ep)
        begin=time.monotonic()
        batchlist=epoch_batches(pos,neg,seed,ep)
        batchlist,trace=select(d,pos,batchlist,history,seed,ep,policy,rate,previous,m,opt)
        select_seconds=time.monotonic()-begin
        losses=[];audits=[];n=0
        for i,b in enumerate(batchlist):
            if time.monotonic()-start+paid>=seconds:break
            loss,a=one_step(m,opt,d,val,idx,b,i==0 or i==len(batchlist)-1)
            losses.extend(loss.tolist());n+=1
            if a:audits.append(dict(step=i,**a))
        if not n:break
        steps+=n
        previous=history
        history=batchlist[:n,:4].ravel(),np.array(losses)
        np.savez_compressed(folder/f'epoch-{ep}.npz',batches=batchlist[:n],positive_losses=history[1])
        write(folder/f'select-{ep}.json',trace)
        entry=dict(epoch=ep,steps=steps,updates=n,elapsed=time.monotonic()-start+paid,
                   select_seconds=select_seconds,loss=np.mean(losses),audits=audits)
        if n==len(batchlist) and time.monotonic()-start+paid+12<seconds:
            mid_threshold,entry['val']=validate(m,val,cut)
            entry['checked_at']=time.monotonic()-start+paid
            if retain and entry['val']['thin_recall']>best['validation']['thin_recall']:
                best=dict(time=entry['checked_at'],epoch=ep,validation=entry['val'],threshold=mid_threshold)
                best_state=snapshot(m)
        stream(folder/'trace.jsonl',entry)
    elapsed=time.monotonic()-start+paid
    threshold,vm=validate(m,val,cut)
    ck=CACHE/f'{label}.pt';torch.save(snapshot(m),ck)
    result=dict(seed=seed,warm=warm,policy=policy,rate=rate,lr_factor=lr_factor,budget=seconds,
        branch_seconds=elapsed,feature_charge_seconds=paid,steps=steps,validation=vm,threshold=threshold,
        final_epoch=ep,checkpoint=str(ck))
    if retain:
        if vm['thin_recall']>best['validation']['thin_recall']:
            best=dict(time=elapsed,epoch=ep,validation=vm,threshold=threshold)
            best_state=snapshot(m)
        bestck=CACHE/f'{label}-best.pt';torch.save(best_state,bestck)
        result['best_validation_checkpoint']=dict(**best,checkpoint=str(bestck))
    write(done,result);print(label,json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name,typ in [('seed',int),('warm',int),('policy',str),('rate',float),('seconds',float),('label',str)]:
        parser.add_argument(name,type=typ)
    a=parser.parse_args();run(**vars(a))
