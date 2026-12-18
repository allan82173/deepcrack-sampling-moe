"""One-update counterfactuals: identical Adam moments and other seven training examples."""
from branch import select
from core import *

def intervention(seed,warm,lr):
    dest=ART/f'one-step-{seed}-{warm}-{lr}.json'
    if dest.exists():return json.loads(dest.read_text())
    d,pos,neg,_,cut=parts()
    val=Tiles('val')
    # Probe panels are fixed within matched forks; never used for gradient descent.
    rng=np.random.default_rng(seed+789)
    thin=val.pos[val.ft[val.pos,1]<=cut]
    val_ids=[np.r_[rng.choice(thin,5,replace=False), rng.choice(val.neg,3,replace=False)] for _ in range(5)]
    ck=torch.load(CACHE/f'warm-{seed}-{warm}.pt',map_location='cpu',weights_only=False)
    m,opt=create(seed)
    ep=warm+1;base=epoch_batches(pos,neg,seed,ep)
    adapt,_=select(d,pos,base,ck['hist'],seed,ep,'hard',.12)
    # Isolate exactly one positive replacement, even if other slots in a row differ.
    slots=np.argwhere(base[:,:4]!=adapt[:,:4])
    rng.shuffle(slots);records=[]
    for j,(row,col) in enumerate(slots[:30]):
        b=base[row].copy();view=val_ids[j%len(val_ids)]
        updates=[];score=[]
        for k in range(2):
            m.load_state_dict(ck['m'])
            opt.load_state_dict(copy.deepcopy(ck['o']))
            for g in opt.param_groups:g['lr']=.0003*lr
            torch.manual_seed(seed*10000+j)
            if k:b[col]=adapt[row,col]
            before=probe(m,val,view);old=capture(m)
            losses=train_step(m,opt,d,b)
            after=probe(m,val,view)
            score.append(dict(id=int(b[col]),loss=float(losses[col]),before=before,after=after))
            updates.append(torch.cat([(dict(m.named_parameters())[n].detach()-w).flatten() for n,w in old.items()]))
        norm=[float(u.norm()) for u in updates]
        cosine=float(torch.nn.functional.cosine_similarity(*updates,dim=0))
        records.append(dict(example=j,probe_ids=view.tolist(),arms=score,update_norm=norm,cosine=cosine))
    gap=lambda x:(x['after'][0]-x['before'][0])-(x['after'][1]-x['before'][1])
    gains=[gap(r['arms'][1])-gap(r['arms'][0]) for r in records]
    summary=dict(n=len(gains),median_probe_advantage=float(np.median(gains)),
                 favorable=int((np.array(gains)>0).sum()),median_update_cosine=float(np.median([r['cosine'] for r in records])))
    out=dict(summary=summary,trials=records);write(dest,out);return out
